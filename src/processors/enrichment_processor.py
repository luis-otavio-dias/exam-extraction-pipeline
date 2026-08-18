"""Processor for enriching questions with LLM-classified metadata."""

import asyncio
import json
import logging
from asyncio import Semaphore

from aiolimiter import AsyncLimiter
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import JsonOutputParser
from pydantic import ValidationError

from config import CONFIG
from models.question import (
    Question,
    QuestionBatchEnrichment,
    QuestionEnrichment,
)
from prompts.loader import PromptLoader
from utils.llm import load_llm

logger = logging.getLogger(__name__)

_ANSWER_INFERENCE_INSTRUCTIONS = """3. "correct_option":
   - Analyze the statement, passage_text, and options to infer the most
     likely correct answer.
   - Return the label (A-E) or null if you cannot determine it with
     reasonable confidence."""


class EnrichmentProcessor:
    """Enriches extracted questions with LLM-classified metadata.

    Uses batched LLM calls to classify area, topic, and language for
    each question. Optionally infers correct_option when no answer key
    was provided.
    """

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        requests_per_minute: int | None = None,
        max_concurrent_requests: int | None = None,
    ) -> None:
        self.llm: BaseChatModel = llm or load_llm(
            model_name=CONFIG.llm.model_name,
            temperature=CONFIG.llm.temperature,
        )
        self.parser = JsonOutputParser(pydantic_object=QuestionBatchEnrichment)
        self.prompt = PromptLoader()
        self.batch_size = CONFIG.llm.enrichment_batch_size

        rpm = requests_per_minute or CONFIG.llm.requests_per_minute
        concurrency = max_concurrent_requests or min(
            CONFIG.llm.max_concurrent_requests, rpm
        )

        self.semaphore = Semaphore(concurrency)
        self.rate_limiter = AsyncLimiter(max_rate=rpm, time_period=60)
        self.max_retries = CONFIG.llm.max_retries
        self.retry_base_delay = CONFIG.llm.retry_base_delay

    async def enrich(
        self,
        questions: list[Question],
        has_answer_key: bool,
        prompt_path: str = "enrichment/v1.md",
    ) -> list[Question]:
        """Enrich questions with LLM-classified metadata in batches.

        Args:
            questions: List of Question objects to enrich.
            has_answer_key: Whether an answer key was provided.
                When False, the LLM will also attempt to infer
                correct_option.
            prompt_path: Relative path to the prompt template.

        Returns:
            The same list of Question objects with metadata populated
            for successfully enriched questions.
        """
        if not questions:
            return questions

        batches = [
            questions[i : i + self.batch_size]
            for i in range(0, len(questions), self.batch_size)
        ]

        logger.info(
            "Enriching %d questions in %d batches (batch_size=%d).",
            len(questions),
            len(batches),
            self.batch_size,
        )

        all_enrichments: list[QuestionEnrichment] = []

        for batch_idx, batch in enumerate(batches, start=1):
            result = await self._process_batch(
                batch, has_answer_key, prompt_path
            )
            if result is not None:
                all_enrichments.extend(result.questions)
                logger.info(
                    "Batch %d/%d: enriched %d questions.",
                    batch_idx,
                    len(batches),
                    len(result.questions),
                )
            else:
                logger.warning(
                    "Batch %d/%d: enrichment failed after %d retries. "
                    "%d questions will have no metadata.",
                    batch_idx,
                    len(batches),
                    self.max_retries,
                    len(batch),
                )

        self._apply_enrichment(questions, all_enrichments, has_answer_key)

        enriched_count = sum(1 for q in questions if q.metadata is not None)
        logger.info(
            "Enrichment complete: %d/%d questions enriched.",
            enriched_count,
            len(questions),
        )

        return questions

    async def _process_batch(
        self,
        batch: list[Question],
        has_answer_key: bool,
        prompt_path: str,
    ) -> QuestionBatchEnrichment | None:
        """Process a single batch with retry and backoff."""
        payload = [
            self._build_enrichment_input(q, has_answer_key) for q in batch
        ]
        questions_payload = json.dumps(payload, ensure_ascii=False)

        include_answer_inference = (
            "" if has_answer_key else _ANSWER_INFERENCE_INSTRUCTIONS
        )

        prompt = await self.prompt.async_load(
            prompt_path=prompt_path,
            questions_payload=questions_payload,
            include_answer_inference=include_answer_inference,
            format_instructions=self.parser.get_format_instructions(),
        )

        for attempt in range(1, self.max_retries + 1):
            async with self.rate_limiter, self.semaphore:
                content = None

                try:
                    response = await self.llm.ainvoke(prompt)
                    content = response.content

                    if isinstance(content, list):
                        text_parts = []
                        for block in content:
                            if isinstance(block, dict) and "text" in block:
                                text_parts.append(block["text"])
                            elif isinstance(block, str):
                                text_parts.append(block)
                        content = "".join(text_parts)
                    elif not isinstance(content, str):
                        content = str(content)

                    parsed = self.parser.invoke(content)

                    if isinstance(parsed, list):
                        parsed = {"questions": parsed}
                    elif (
                        isinstance(parsed, dict)
                        and "questions" not in parsed
                    ):
                        parsed = {"questions": [parsed]}

                    return QuestionBatchEnrichment.model_validate(parsed)

                except (ValidationError, Exception) as e:
                    is_validation_error = isinstance(e, ValidationError)
                    error_type = (
                        "ValidationError"
                        if is_validation_error
                        else "Exception"
                    )

                    if attempt < self.max_retries:
                        delay = self.retry_base_delay * (2 ** (attempt - 1))
                        logger.warning(
                            "[Batch attempt %d/%d] %s: %s. "
                            "Retrying in %.1fs...",
                            attempt,
                            self.max_retries,
                            error_type,
                            e,
                            delay,
                        )
                        await asyncio.sleep(delay)
                    else:
                        logger.exception(
                            "[Batch attempt %d/%d]: %s. Giving up.",
                            attempt,
                            self.max_retries,
                            error_type,
                        )
                        if content:
                            logger.debug(
                                "LLM Response Content: %s",
                                content[:500],
                            )
                        return None
        return None

    @staticmethod
    def _build_enrichment_input(
        question: Question,
        has_answer_key: bool,
    ) -> dict:
        """Build the minimal payload sent to the LLM for enrichment.

        Includes only fields relevant for metadata classification and,
        when applicable, correct option inference. Omits sources, images,
        and image which have no bearing on these tasks.
        """
        payload: dict = {
            "question_id": question.question_id,
            "statement": question.statement,
            "passage_text": question.passage_text,
        }

        if not has_answer_key:
            payload["options"] = [
                f"{opt.label}) {opt.text}" for opt in question.options
            ]

        return payload

    @staticmethod
    def _apply_enrichment(
        questions: list[Question],
        enrichments: list[QuestionEnrichment],
        has_answer_key: bool,
    ) -> None:
        """Merge enrichment results back into the original questions."""
        enrichment_map = {e.question_id: e for e in enrichments}

        for question in questions:
            enrichment = enrichment_map.get(question.question_id)
            if enrichment is None:
                continue

            question.metadata = enrichment.metadata

            if (
                not has_answer_key
                and enrichment.correct_option
                and not question.correct_option
            ):
                question.correct_option = enrichment.correct_option
                question.correct_option_source = "llm_inference"
