"""Tests for EnrichmentProcessor."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from typing import ClassVar

import pytest
from aiolimiter import AsyncLimiter
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from config import CONFIG
from models.question import Areas, Languages, Question, QuestionOption
from processors.enrichment_processor import EnrichmentProcessor

EXPECTED_RECOVERY_CALLS = 2
EXPECTED_TOTAL_ATTEMPTS = 3
EXPECTED_RATE_LIMITED_REQUESTS = 2
MIN_RATE_LIMIT_INTERVAL_SECONDS = 0.035


@pytest.fixture(autouse=True)
def configure_llm_for_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CONFIG.llm, "max_retries", 3)
    monkeypatch.setattr(CONFIG.llm, "retry_base_delay", 0)
    monkeypatch.setattr(CONFIG.llm, "enrichment_batch_size", 5)
    monkeypatch.setattr(CONFIG.llm, "requests_per_minute", 1000)
    monkeypatch.setattr(CONFIG.llm, "max_concurrent_requests", 5)
    monkeypatch.setattr(CONFIG.llm, "request_timeout_seconds", 1)
    monkeypatch.setattr(CONFIG.llm, "enrichment_timeout_seconds", 5)


class FakeLLM(BaseChatModel):
    """Fake LLM that returns pre-configured responses."""

    responses: list[str] = Field(default_factory=list)
    call_count: int = 0
    prompts_received: list[str] = Field(default_factory=list)

    def __init__(
        self,
        responses: list[str],
        **kwargs: str | float | bool | None,
    ) -> None:
        super().__init__(responses=responses, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: str | float | bool | None,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        if messages and hasattr(messages[0], "content"):
            self.prompts_received.append(str(messages[0].content))
        response = self.responses[self.call_count % len(self.responses)]
        self.call_count += 1
        generation = ChatGeneration(message=AIMessage(content=response))
        return ChatResult(generations=[generation])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: str | float | bool | None,
    ) -> ChatResult:
        del run_manager
        return self._generate(messages, stop, **kwargs)


class PromptDrivenLLM(FakeLLM):
    """Fake that selects a response from the rendered question payload."""

    respond: ClassVar[Callable[[str], Awaitable[str]]]

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: str | float | bool | None,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        prompt = str(messages[0].content)
        self.prompts_received.append(prompt)
        response = await type(self).respond(prompt)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=response))]
        )


def make_question(
    qid: str,
    statement: str = "What is the answer?",
    passage: str = "",
    *,
    has_options: bool = True,
) -> Question:
    """Create a minimal Question for testing."""
    opts = (
        [
            QuestionOption(label="A", text="Option A"),
            QuestionOption(label="B", text="Option B"),
            QuestionOption(label="C", text="Option C"),
            QuestionOption(label="D", text="Option D"),
            QuestionOption(label="E", text="Option E"),
        ]
        if has_options
        else []
    )
    return Question(
        question_id=qid,
        question=f"QUESTÃO {qid[-1] if qid else 'X'}",
        statement=statement,
        passage_text=passage,
        options=opts,
    )


async def run_enrich(
    processor: EnrichmentProcessor,
    questions: list[Question],
    *,
    has_answer_key: bool = True,
) -> list[Question]:
    """Helper to run enrichment."""
    return await processor.enrich(questions, has_answer_key=has_answer_key)


@pytest.mark.asyncio
async def test_enrich_flat_dict_output() -> None:
    """Test that flat dict output (single item) is normalized and applied."""
    resp = (
        '{"question_id": "q1", "metadata": {"area": "Linguagens", '
        '"topic": "Interpretacao", "language": "Lingua Portuguesa"}, '
        '"correct_option": null}'
    )
    fake = FakeLLM(responses=[resp])
    processor = EnrichmentProcessor(llm=fake)
    questions = [make_question("q1")]

    result = await run_enrich(processor, questions)

    assert result[0].metadata is not None
    assert result[0].metadata.area == Areas.LINGUAGENS
    assert result[0].metadata.topic == "Interpretacao"
    assert result[0].metadata.language == Languages.LINGUA_PORTUGUESA


@pytest.mark.asyncio
async def test_enrich_bare_list_output() -> None:
    """Test that bare list output is wrapped and applied."""
    resp = (
        '[{"question_id": "q1", "metadata": {"area": "Matematica", '
        '"topic": "Algebra", "language": "Lingua Portuguesa"}, '
        '"correct_option": null}]'
    )
    fake = FakeLLM(responses=[resp])
    processor = EnrichmentProcessor(llm=fake)
    questions = [make_question("q1")]

    result = await run_enrich(processor, questions)

    assert result[0].metadata is not None
    assert result[0].metadata.area == Areas.MATEMATICA
    assert result[0].metadata.topic == "Algebra"


@pytest.mark.asyncio
async def test_enrich_wrapper_output() -> None:
    """Test that proper wrapper output works."""
    resp = (
        '{"questions": [{"question_id": "q1", "metadata": {"area": '
        '"Ciencias da Natureza", "topic": "Ecologia", "language": '
        '"Lingua Portuguesa"}, "correct_option": null}]}'
    )
    fake = FakeLLM(responses=[resp])
    processor = EnrichmentProcessor(llm=fake)
    questions = [make_question("q1")]

    result = await run_enrich(processor, questions)

    assert result[0].metadata is not None
    assert result[0].metadata.area == Areas.CIENCIAS_NATUREZA
    assert result[0].metadata.topic == "Ecologia"


@pytest.mark.asyncio
async def test_enrich_multiple_questions() -> None:
    """Test batch enrichment of multiple questions."""
    resp = (
        '{"questions": ['
        '{"question_id": "q1", "metadata": {"area": "Linguagens", '
        '"topic": "Interpretacao", "language": "Lingua Portuguesa"}, '
        '"correct_option": null},'
        '{"question_id": "q2", "metadata": {"area": "Matematica", '
        '"topic": "Geometria", "language": "Lingua Portuguesa"}, '
        '"correct_option": null}'
        "]}"
    )
    fake = FakeLLM(responses=[resp])
    processor = EnrichmentProcessor(llm=fake)
    questions = [make_question("q1"), make_question("q2")]

    result = await run_enrich(processor, questions)

    assert result[0].metadata is not None
    assert result[0].metadata.area == Areas.LINGUAGENS
    assert result[1].metadata is not None
    assert result[1].metadata.area == Areas.MATEMATICA


@pytest.mark.asyncio
async def test_enrich_empty_question_id_validation_failure() -> None:
    """Test that enrichment with question_id="" fails min_length validation."""
    resp = (
        '{"questions": ['
        '{"question_id": "", "metadata": {"area": "Linguagens", '
        '"topic": "Interpretacao", "language": "Lingua Portuguesa"}, '
        '"correct_option": null}'
        "]}"
    )
    fake = FakeLLM(responses=[resp])
    processor = EnrichmentProcessor(
        llm=fake,
        max_concurrent_requests=10,
        requests_per_minute=1000,
    )
    questions = [make_question("enem_2024_d1_azul_q07_abc")]

    result = await run_enrich(processor, questions)

    assert result[0].question_id == "enem_2024_d1_azul_q07_abc"
    assert result[0].metadata is None


@pytest.mark.asyncio
async def test_enrich_unrecognized_question_id_not_applied() -> None:
    """Test that enrichment with unknown id is not applied to any question."""
    resp = (
        '{"questions": ['
        '{"question_id": "unknown_id_999", "metadata": {"area": '
        '"Matematica", "topic": "Algebra", "language": "Lingua Portuguesa"'
        '}, "correct_option": null}'
        "]}"
    )
    fake = FakeLLM(responses=[resp])
    processor = EnrichmentProcessor(llm=fake)
    questions = [make_question("q1")]

    result = await run_enrich(processor, questions)

    assert result[0].metadata is None


@pytest.mark.asyncio
async def test_enrich_mixed_valid_invalid_recovers_with_real_content() -> None:
    """Test that invalid item is retried individually with real question."""
    resp1 = (
        '{"questions": ['
        '{"question_id": "q1", "metadata": {"area": "Linguagens", '
        '"topic": "Interpretacao", "language": "Lingua Portuguesa"}, '
        '"correct_option": null},'
        '{"question_id": "q2", "question": "QUESTAO 2...", '
        '"statement": "text..."}'
        "]}"
    )
    resp2 = (
        '{"questions": ['
        '{"question_id": "q2", "metadata": {"area": "Matematica", '
        '"topic": "Algebra", "language": "Lingua Portuguesa"}, '
        '"correct_option": null}'
        "]}"
    )
    fake = FakeLLM(responses=[resp1, resp2])
    processor = EnrichmentProcessor(
        llm=fake,
        max_concurrent_requests=10,
        requests_per_minute=1000,
    )
    q1 = make_question("q1", statement="Qual a funcao da linguagem?")
    q2 = make_question("q2", statement="Calcule a integral de x.")
    questions = [q1, q2]

    result = await run_enrich(processor, questions)

    assert result[0].metadata is not None
    assert result[0].metadata.area == Areas.LINGUAGENS
    assert result[1].metadata is not None
    assert result[1].metadata.area == Areas.MATEMATICA

    expected_min_prompts = 2
    assert len(fake.prompts_received) >= expected_min_prompts
    recovery_prompts = [
        prompt
        for prompt in fake.prompts_received
        if "Calcule a integral de x." in prompt
    ]
    assert recovery_prompts


@pytest.mark.asyncio
async def test_enrich_without_answer_key_infers_correct_option() -> None:
    """Test that correct_option is inferred when has_answer_key=False."""
    resp = (
        '{"questions": ['
        '{"question_id": "q1", "metadata": {"area": "Linguagens", '
        '"topic": "Interpretacao", "language": "Lingua Portuguesa"}, '
        '"correct_option": "C"}'
        "]}"
    )
    fake = FakeLLM(responses=[resp])
    processor = EnrichmentProcessor(llm=fake)
    questions = [make_question("q1", has_options=True)]

    result = await run_enrich(processor, questions, has_answer_key=False)

    assert result[0].correct_option == "C"
    assert result[0].correct_option_source == "llm_inference"


@pytest.mark.asyncio
async def test_enrich_no_answer_key_preserves_existing_option() -> None:
    """Test that existing correct_option from answer key is preserved."""
    resp = (
        '{"questions": ['
        '{"question_id": "q1", "metadata": {"area": "Linguagens", '
        '"topic": "Interpretacao", "language": "Lingua Portuguesa"}, '
        '"correct_option": "C"}'
        "]}"
    )
    fake = FakeLLM(responses=[resp])
    processor = EnrichmentProcessor(llm=fake)
    q = make_question("q1", has_options=True)
    q.correct_option = "A"
    q.correct_option_source = "answer_key"
    questions = [q]

    result = await run_enrich(processor, questions, has_answer_key=True)

    assert result[0].correct_option == "A"
    assert result[0].correct_option_source == "answer_key"


@pytest.mark.asyncio
async def test_enrich_parsed_none_null_json_retries_and_returns_none() -> None:
    """Test that when LLM returns null JSON, it retries and yields None."""
    fake = FakeLLM(
        responses=[
            "null",
            "null",
            "null",
        ]
    )
    processor = EnrichmentProcessor(
        llm=fake,
        max_concurrent_requests=10,
        requests_per_minute=1000,
    )
    questions = [make_question("q1")]

    result = await run_enrich(processor, questions)

    expected_retries = 3
    assert result[0].metadata is None
    assert fake.call_count == expected_retries


@pytest.mark.asyncio
async def test_enrich_concurrency_execution() -> None:
    """Test concurrent enrichment stays within the configured limit."""

    class ConcurrencyTrackingLLM(FakeLLM):
        current_concurrent: int = 0
        max_observed_concurrent: int = 0

        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: str | float | bool | None,
        ) -> ChatResult:
            del stop, run_manager, kwargs
            prompt = str(messages[0].content)
            self.current_concurrent += 1
            self.max_observed_concurrent = max(
                self.max_observed_concurrent, self.current_concurrent
            )
            await asyncio.sleep(0.05)
            try:
                payload = json.loads(
                    prompt.split("Questions to classify:", 1)[1]
                )
                response = json.dumps(
                    {
                        "questions": [
                            json.loads(
                                _item(item["question_id"], item["question_id"])
                            )
                            for item in payload
                        ]
                    }
                )
                return ChatResult(
                    generations=[
                        ChatGeneration(message=AIMessage(content=response))
                    ]
                )
            finally:
                self.current_concurrent -= 1

    responses = [
        f'{{"questions": [{{"question_id": "q{i}", "metadata": {{"area": '
        f'"Linguagens", "topic": "T{i}", "language": "Lingua Portuguesa"}}, '
        f'"correct_option": null}}]}}'
        for i in range(1, 11)
    ]
    tracking_llm = ConcurrencyTrackingLLM(responses=responses)
    processor = EnrichmentProcessor(
        llm=tracking_llm,
        max_concurrent_requests=5,
        requests_per_minute=1000,
    )
    processor.batch_size = 1

    questions = [make_question(f"q{i}") for i in range(1, 11)]

    result = await run_enrich(processor, questions)

    expected_count = 10
    max_concurrency_limit = 5
    assert len(result) == expected_count
    assert all(q.metadata is not None for q in result)
    assert tracking_llm.max_observed_concurrent > 1
    assert tracking_llm.max_observed_concurrent <= max_concurrency_limit


@pytest.mark.asyncio
async def test_enrich_preserves_question_order() -> None:
    """Test that enrichment preserves input order."""
    resp = (
        '{"questions": ['
        '{"question_id": "q3", "metadata": {"area": "Ciencias Humanas", '
        '"topic": "T3", "language": "Lingua Portuguesa"}, '
        '"correct_option": null},'
        '{"question_id": "q1", "metadata": {"area": "Linguagens", '
        '"topic": "T1", "language": "Lingua Portuguesa"}, '
        '"correct_option": null},'
        '{"question_id": "q2", "metadata": {"area": "Matematica", '
        '"topic": "T2", "language": "Lingua Portuguesa"}, '
        '"correct_option": null}'
        "]}"
    )
    fake = FakeLLM(responses=[resp])
    processor = EnrichmentProcessor(llm=fake)
    questions = [make_question("q1"), make_question("q2"), make_question("q3")]

    result = await run_enrich(processor, questions)

    assert result[0].metadata.topic == "T1"
    assert result[1].metadata.topic == "T2"
    assert result[2].metadata.topic == "T3"


def _item(qid: str, topic: str, area: str = "Linguagens") -> str:
    return json.dumps(
        {
            "question_id": qid,
            "metadata": {
                "area": area,
                "topic": topic,
                "language": "Língua Portuguesa",
            },
            "correct_option": None,
        }
    )


@pytest.mark.asyncio
async def test_enrich_recovers_missing_and_rejects_duplicate_unknown() -> None:
    recovered: set[str] = set()

    async def respond(prompt: str) -> str:
        payload = json.loads(prompt.split("Questions to classify:", 1)[1])
        qids = [question["question_id"] for question in payload]
        if qids == ["q1", "q2"]:
            return json.dumps(
                {
                    "questions": [
                        json.loads(_item("q1", "first")),
                        json.loads(_item("q1", "duplicate")),
                        json.loads(_item("stranger", "unknown")),
                    ]
                }
            )
        recovered.update(qids)
        qid = qids[0]
        area = "Matemática" if qid == "q2" else "Linguagens"
        return _item(qid, f"recovered-{qid}", area)

    PromptDrivenLLM.respond = respond
    fake = PromptDrivenLLM(responses=[""])
    processor = EnrichmentProcessor(llm=fake, requests_per_minute=1000)
    processor.batch_size = 2
    processor.retry_base_delay = 0
    questions = [make_question("q1"), make_question("q2")]

    result = await run_enrich(processor, questions)

    assert result[0].metadata is not None
    assert result[0].metadata.topic == "recovered-q1"
    assert result[1].metadata is not None
    assert result[1].metadata.topic == "recovered-q2"
    assert recovered == {"q1", "q2"}


@pytest.mark.asyncio
async def test_enrich_malformed_item_uses_three_total_attempts() -> None:
    invalid_item = {
        "question_id": "q1",
        "metadata": {"area": "not-an-area", "topic": "bad", "language": None},
        "correct_option": None,
    }
    fake = FakeLLM(
        responses=[
            json.dumps({"questions": [invalid_item]}),
            "not json",
            _item("q1", "recovered"),
        ]
    )
    processor = EnrichmentProcessor(llm=fake, requests_per_minute=1000)
    processor.max_retries = 3
    processor.retry_base_delay = 0
    questions = [make_question("q1")]

    result = await run_enrich(processor, questions)

    assert result[0].metadata is not None
    assert result[0].metadata.topic == "recovered"
    assert fake.call_count == EXPECTED_TOTAL_ATTEMPTS


@pytest.mark.asyncio
async def test_enrich_recovery_rejects_wrong_question_id() -> None:
    fake = FakeLLM(responses=['{"questions": []}', _item("other", "wrong")])
    processor = EnrichmentProcessor(llm=fake, requests_per_minute=1000)
    processor.max_retries = 2
    processor.retry_base_delay = 0
    questions = [make_question("q1")]

    result = await run_enrich(processor, questions)

    assert result[0].metadata is None
    assert fake.call_count == EXPECTED_RECOVERY_CALLS


@pytest.mark.asyncio
async def test_successes_apply_before_recovery_and_next_batch_starts() -> None:
    recovery_started = asyncio.Event()
    release_recovery = asyncio.Event()
    next_batch_started = asyncio.Event()
    calls: dict[str, int] = {}

    async def respond(prompt: str) -> str:
        payload = json.loads(prompt.split("Questions to classify:", 1)[1])
        qids = [question["question_id"] for question in payload]
        if qids == ["q16"]:
            await recovery_started.wait()
            next_batch_started.set()
            return json.dumps(
                {"questions": [json.loads(_item("q16", "next-topic"))]}
            )
        items = [json.loads(_item(qid, f"topic-{qid}")) for qid in qids]
        if "q15" not in qids:
            return json.dumps({"questions": items})
        calls["q15"] = calls.get("q15", 0) + 1
        if calls["q15"] == 1:
            return json.dumps({"questions": items[:-1]})
        recovery_started.set()
        await release_recovery.wait()
        return json.dumps(
            {"questions": [json.loads(_item("q15", "topic-q15"))]}
        )

    PromptDrivenLLM.respond = respond
    fake = PromptDrivenLLM(responses=[""])
    processor = EnrichmentProcessor(llm=fake, requests_per_minute=1000)
    processor.batch_size = 15
    processor.max_retries = 3
    processor.retry_base_delay = 0
    questions = [make_question(f"q{i}") for i in range(1, 17)]

    enrichment_task = asyncio.create_task(run_enrich(processor, questions))
    await asyncio.wait_for(recovery_started.wait(), timeout=1)
    assert all(question.metadata is not None for question in questions[:14])
    assert questions[14].metadata is None

    await asyncio.wait_for(next_batch_started.wait(), timeout=1)
    assert not enrichment_task.done()

    release_recovery.set()
    await enrichment_task
    assert questions[14].metadata is not None
    assert questions[15].metadata is not None


@pytest.mark.asyncio
async def test_deadline_preserves_completed_results_and_drains_requests() -> (
    None
):
    blocked = asyncio.Event()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def respond(prompt: str) -> str:
        payload = json.loads(prompt.split("Questions to classify:", 1)[1])
        qid = payload[0]["question_id"]
        if qid == "q2":
            started.set()
            try:
                await blocked.wait()
            finally:
                cancelled.set()
        return json.dumps(
            {"questions": [json.loads(_item(qid, f"topic-{qid}"))]}
        )

    PromptDrivenLLM.respond = respond
    processor = EnrichmentProcessor(
        llm=PromptDrivenLLM(responses=[""]),
        max_concurrent_requests=2,
        requests_per_minute=1000,
    )
    processor.batch_size = 1
    processor.enrichment_timeout = 0.05
    questions = [make_question("q1"), make_question("q2")]

    result = await run_enrich(processor, questions)

    assert started.is_set()
    assert cancelled.is_set()
    assert result[0].metadata is not None
    assert result[1].metadata is None


@pytest.mark.asyncio
async def test_external_cancellation_drains_request_tasks() -> None:
    started = asyncio.Event()
    active = 0
    drained = asyncio.Event()

    async def respond(prompt: str) -> str:
        del prompt
        nonlocal active
        active += 1
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            active -= 1
            if active == 0:
                drained.set()
        return "{}"

    PromptDrivenLLM.respond = respond
    processor = EnrichmentProcessor(
        llm=PromptDrivenLLM(responses=[""]),
        max_concurrent_requests=4,
        requests_per_minute=1000,
    )
    processor.batch_size = 1
    task = asyncio.create_task(
        run_enrich(processor, [make_question("q1"), make_question("q2")])
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(drained.wait(), timeout=1)
    assert active == 0


@pytest.mark.asyncio
async def test_request_timeout_releases_concurrency_for_recovery() -> None:
    calls = 0
    active = 0
    maximum_active = 0

    async def respond(prompt: str) -> str:
        nonlocal calls, active, maximum_active
        calls += 1
        active += 1
        maximum_active = max(maximum_active, active)
        try:
            if calls == 1:
                await asyncio.Event().wait()
            payload = json.loads(prompt.split("Questions to classify:", 1)[1])
            qid = payload[0]["question_id"]
            return json.dumps(
                {"questions": [json.loads(_item(qid, "recovered"))]}
            )
        finally:
            active -= 1

    PromptDrivenLLM.respond = respond
    processor = EnrichmentProcessor(
        llm=PromptDrivenLLM(responses=[""]),
        max_concurrent_requests=1,
        requests_per_minute=1000,
    )
    processor.max_retries = 3
    processor.retry_base_delay = 0
    processor.request_timeout = 0.02
    questions = [make_question("q1")]

    result = await run_enrich(processor, questions)

    assert result[0].metadata is not None
    assert result[0].metadata.topic == "recovered"
    assert calls >= EXPECTED_RECOVERY_CALLS
    assert maximum_active == 1
    assert active == 0


@pytest.mark.asyncio
async def test_initial_and_recovery_requests_share_rate_limiter() -> None:
    request_times: list[float] = []

    async def respond(prompt: str) -> str:
        del prompt
        request_times.append(time.monotonic())
        if len(request_times) == 1:
            return json.dumps({"questions": []})
        return _item("q1", "recovered")

    PromptDrivenLLM.respond = respond
    processor = EnrichmentProcessor(
        llm=PromptDrivenLLM(responses=[""]),
        requests_per_minute=1000,
    )
    processor.rate_limiter = AsyncLimiter(max_rate=1, time_period=0.05)
    processor.max_retries = 2
    processor.retry_base_delay = 0

    result = await run_enrich(processor, [make_question("q1")])

    assert result[0].metadata is not None
    assert len(request_times) == EXPECTED_RATE_LIMITED_REQUESTS
    assert (
        request_times[1] - request_times[0] >= MIN_RATE_LIMIT_INTERVAL_SECONDS
    )
