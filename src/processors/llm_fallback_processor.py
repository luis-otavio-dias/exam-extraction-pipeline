"""LLM fallback processor for questions that fail deterministic validation.

This processor is called by the spatial extractor's validation layer
when a question fails Pydantic validation after deterministic parsing.
It uses the existing prompt/LLM infrastructure to attempt structural
recovery on the specific failed chunk.
"""

import asyncio
import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import JsonOutputParser
from pydantic import ValidationError

from config import CONFIG
from models.question import Question
from prompts.loader import PromptLoader
from utils.llm import load_llm

logger = logging.getLogger(__name__)


class LLMFallbackProcessor:
    """Uses existing prompt/LLM infrastructure as surgical fallback.

    This processor is designed to be passed as a callback to
    `validate_or_fallback_llm`. It processes a single raw text
    chunk that failed deterministic extraction, using the same
    prompt templates and LLM providers as the main pipeline.
    """

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        prompt_path: str = "structure_questions/v4.md",
    ) -> None:
        self.llm = llm or load_llm(
            model_name=CONFIG.llm.model_name,
            temperature=CONFIG.llm.temperature,
        )
        self.parser = JsonOutputParser(pydantic_object=Question)
        self.prompt_loader = PromptLoader()
        self.prompt_path = prompt_path
        self.max_retries = CONFIG.llm.max_retries
        self.retry_base_delay = CONFIG.llm.retry_base_delay

    def process_single_chunk(self, raw_chunk: str) -> Question:
        """Process a single failed chunk using the LLM.

        This method is called synchronously by validate_or_fallback_llm.
        It internally runs an async LLM call using asyncio.

        Args:
            raw_chunk: The raw text of the question that failed
                       deterministic parsing.

        Returns:
            A validated Question object.

        Raises:
            ValidationError: If the LLM output also fails validation.
            RuntimeError: If all retry attempts fail.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(
                    asyncio.run, self._async_process(raw_chunk)
                )
                return future.result()
        else:
            return asyncio.run(self._async_process(raw_chunk))

    async def _async_process(self, raw_chunk: str) -> Question:
        """Async implementation of the LLM fallback processing."""
        prompt = await self.prompt_loader.async_load(
            prompt_path=self.prompt_path,
            chunk=raw_chunk,
            answer_key_text="No answer key available.",
            format_instructions=self.parser.get_format_instructions(),
        )

        for attempt in range(1, self.max_retries + 1):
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
                return Question.model_validate(parsed)

            except (ValidationError, Exception) as e:
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "[LLM Fallback Attempt %d/%d] %s: %s. "
                        "Retrying in %.1fs...",
                        attempt,
                        self.max_retries,
                        type(e).__name__,
                        e,
                        delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.exception(
                        "[LLM Fallback Attempt %d/%d] Giving up.",
                        attempt,
                        self.max_retries,
                    )
                    raise

        msg = "All LLM fallback attempts exhausted."
        raise RuntimeError(msg)
