"""Processor for enriching questions with LLM-classified metadata."""

import asyncio
import json
import logging
from collections import Counter
from typing import NotRequired, TypedDict

from aiolimiter import AsyncLimiter
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, OnErrorOmit, TypeAdapter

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


class EnrichmentInput(TypedDict):
    question_id: str
    statement: str
    passage_text: str
    options: NotRequired[list[str]]


class _EnrichmentReference(BaseModel):
    question_id: str


class _EnrichmentReferences(BaseModel):
    questions: list[OnErrorOmit[_EnrichmentReference]]


class _EnrichmentResponse(BaseModel):
    questions: list[OnErrorOmit[QuestionEnrichment]]


_REFERENCES = TypeAdapter(
    _EnrichmentReferences
    | list[OnErrorOmit[_EnrichmentReference]]
    | _EnrichmentReference
)
_RESPONSE = TypeAdapter(
    _EnrichmentResponse
    | list[OnErrorOmit[QuestionEnrichment]]
    | QuestionEnrichment
)


class EnrichmentProcessor:
    """Enrich questions concurrently, recovering only unresolved items."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        requests_per_minute: int | None = None,
        max_concurrent_requests: int | None = None,
    ) -> None:
        self.llm = llm or load_llm(
            model_name=CONFIG.llm.model_name,
            temperature=CONFIG.llm.temperature,
            max_retries=0,
        )
        self.parser = JsonOutputParser(pydantic_object=QuestionBatchEnrichment)
        self.prompt = PromptLoader()
        self.batch_size = CONFIG.llm.enrichment_batch_size
        rpm = (
            CONFIG.llm.requests_per_minute
            if requests_per_minute is None
            else requests_per_minute
        )
        concurrency = (
            min(CONFIG.llm.max_concurrent_requests, rpm)
            if max_concurrent_requests is None
            else max_concurrent_requests
        )
        if rpm <= 0 or concurrency <= 0:
            msg = "Request rate and concurrency must be positive"
            raise ValueError(msg)
        self.semaphore = asyncio.Semaphore(concurrency)
        self.rate_limiter = AsyncLimiter(max_rate=rpm, time_period=60)
        self.max_retries = CONFIG.llm.max_retries
        self.retry_base_delay = CONFIG.llm.retry_base_delay
        self.request_timeout = CONFIG.llm.request_timeout_seconds
        self.enrichment_timeout = CONFIG.llm.enrichment_timeout_seconds

    async def enrich(
        self,
        questions: list[Question],
        *,
        has_answer_key: bool,
        prompt_path: str = "enrichment/v1.md",
    ) -> list[Question]:
        """Apply accepted items immediately; await recovery at completion."""
        if not questions:
            return questions

        batches = [
            questions[i : i + self.batch_size]
            for i in range(0, len(questions), self.batch_size)
        ]
        tasks: set[asyncio.Task[None]] = set()
        logger.info(
            "Enriching %d questions in %d batches (batch_size=%d).",
            len(questions),
            len(batches),
            self.batch_size,
        )
        try:
            async with asyncio.timeout(self.enrichment_timeout):
                for batch in batches:
                    tasks.add(
                        asyncio.create_task(
                            self._process_batch(
                                batch,
                                tasks,
                                has_answer_key=has_answer_key,
                                prompt_path=prompt_path,
                            )
                        )
                    )
                while tasks:
                    completed, _ = await asyncio.wait(
                        tasks, return_when=asyncio.FIRST_COMPLETED
                    )
                    tasks.difference_update(completed)
                    for task in completed:
                        task.result()
        except TimeoutError:
            logger.warning(
                "Enrichment deadline exceeded; preserving accepted results."
            )
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        logger.info("Enrichment complete for %d questions.", len(questions))
        return questions

    async def _process_batch(
        self,
        batch: list[Question],
        tasks: set[asyncio.Task[None]],
        *,
        has_answer_key: bool,
        prompt_path: str,
    ) -> None:
        valid = await self._request_enrichment(
            batch,
            has_answer_key=has_answer_key,
            prompt_path=prompt_path,
            attempt=1,
        )
        self._apply_enrichment(batch, valid, has_answer_key=has_answer_key)
        accepted = {item.question_id for item in valid}
        for question in batch:
            if question.question_id in accepted:
                continue
            if not question.question_id or self.max_retries == 1:
                logger.warning(
                    "Enrichment unresolved for question_id=%r "
                    "after 1 attempt.",
                    question.question_id,
                )
                continue
            tasks.add(
                asyncio.create_task(
                    self._recover_question(
                        question,
                        has_answer_key=has_answer_key,
                        prompt_path=prompt_path,
                    )
                )
            )

    async def _recover_question(
        self,
        question: Question,
        *,
        has_answer_key: bool,
        prompt_path: str,
    ) -> None:
        for attempt in range(2, self.max_retries + 1):
            await asyncio.sleep(self.retry_base_delay * (2 ** (attempt - 2)))
            valid = await self._request_enrichment(
                [question],
                has_answer_key=has_answer_key,
                prompt_path=prompt_path,
                attempt=attempt,
            )
            if valid:
                self._apply_enrichment(
                    [question], valid, has_answer_key=has_answer_key
                )
                return
        logger.warning(
            "Enrichment unresolved for question_id=%s after %d attempts.",
            question.question_id,
            self.max_retries,
        )

    async def _request_enrichment(
        self,
        batch: list[Question],
        *,
        has_answer_key: bool,
        prompt_path: str,
        attempt: int,
    ) -> list[QuestionEnrichment]:
        expected = {question.question_id for question in batch}
        try:
            prompt = await self._render_prompt(
                batch, has_answer_key=has_answer_key, prompt_path=prompt_path
            )
            content = await self._ainvoke_llm(prompt)
            valid = self._parse_enrichments(content, expected)
        except Exception as error:
            logger.warning(
                "Enrichment attempt %d/%d failed for question_ids=%s: %s",
                attempt,
                self.max_retries,
                sorted(expected),
                type(error).__name__,
            )
            return []
        missing = expected - {item.question_id for item in valid}
        if missing:
            logger.warning(
                "Enrichment attempt %d/%d returned invalid or missing "
                "items for question_ids=%s.",
                attempt,
                self.max_retries,
                sorted(missing),
            )
        return valid

    @staticmethod
    def _parse_enrichments(
        content: str, expected: set[str]
    ) -> list[QuestionEnrichment]:
        content = content.strip()
        if content.startswith("```") and content.endswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0]
        references = _REFERENCES.validate_json(content)
        if isinstance(references, _EnrichmentReferences):
            raw_references = references.questions
        elif isinstance(references, _EnrichmentReference):
            raw_references = [references]
        else:
            raw_references = references
        counts = Counter(item.question_id for item in raw_references)
        response = _RESPONSE.validate_json(content)
        if isinstance(response, _EnrichmentResponse):
            items = response.questions
        elif isinstance(response, QuestionEnrichment):
            items = [response]
        else:
            items = response
        return [
            item
            for item in items
            if item.question_id in expected and counts[item.question_id] == 1
        ]

    async def _render_prompt(
        self,
        batch: list[Question],
        *,
        has_answer_key: bool,
        prompt_path: str,
    ) -> str:
        payload = [
            self._build_enrichment_input(
                question, has_answer_key=has_answer_key
            )
            for question in batch
        ]
        include_answer_inference = (
            "" if has_answer_key else _ANSWER_INFERENCE_INSTRUCTIONS
        )
        return await self.prompt.async_load(
            prompt_path=prompt_path,
            questions_payload=json.dumps(payload, ensure_ascii=False),
            include_answer_inference=include_answer_inference,
            format_instructions=self.parser.get_format_instructions(),
        )

    async def _ainvoke_llm(self, prompt: str) -> str:
        async with self.semaphore, self.rate_limiter:
            async with asyncio.timeout(self.request_timeout):
                response = await self.llm.ainvoke(prompt)
            content = response.content
            if isinstance(content, str):
                return content
            text_parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    text_parts.append(block)
                elif isinstance(block.get("text"), str):
                    text_parts.append(block["text"])
            return "".join(text_parts)

    @staticmethod
    def _build_enrichment_input(
        question: Question, *, has_answer_key: bool
    ) -> EnrichmentInput:
        payload: EnrichmentInput = {
            "question_id": question.question_id,
            "statement": question.statement,
            "passage_text": question.passage_text,
        }
        if not has_answer_key:
            payload["options"] = [
                f"{option.label}) {option.text}" for option in question.options
            ]
        return payload

    @staticmethod
    def _apply_enrichment(
        questions: list[Question],
        enrichments: list[QuestionEnrichment],
        *,
        has_answer_key: bool,
    ) -> None:
        enrichment_map = {item.question_id: item for item in enrichments}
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
