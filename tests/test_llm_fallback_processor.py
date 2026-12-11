"""Tests for LLM fallback processor identity preservation."""

from models.question import Question, QuestionOption
from utils.validation import validate_or_fallback_llm


def make_dummy_question(
    question_id: str = "",
    sources: list[str] | None = None,
    images: list[str] | None = None,
) -> Question:
    """Create a dummy question returned by LLM fallback."""
    return Question(
        question_id=question_id,
        question="QUESTÃO 01",
        statement="Enunciado corrigido pelo fallback",
        passage_text="Texto base",
        sources=sources or [],
        image=bool(images),
        images=images or [],
        options=[
            QuestionOption(label="A", text="Opção A"),
            QuestionOption(label="B", text="Opção B"),
            QuestionOption(label="C", text="Opção C"),
            QuestionOption(label="D", text="Opção D"),
            QuestionOption(label="E", text="Opção E"),
        ],
        correct_option="A",
    )


class DummyLLMFallback:
    """Simulates LLM fallback returning a Question."""

    def __init__(self, returned_question: Question) -> None:
        self.returned_question = returned_question

    def process_single_chunk(self, _raw_chunk: str) -> Question:
        return self.returned_question


def test_validate_or_fallback_restores_deterministic_id_and_fields() -> None:
    """When deterministic validation fails and fallback succeeds,
    validate_or_fallback_llm must restore deterministic question_id,
    sources, image, and images from parsed_data.
    """
    parsed_data = {
        "question_id": "enem_2024_d1_azul_q07_ab13c122",
        "question": "QUESTÃO 07",
        "statement": "Enunciado incompleto",
        "passage_text": "Texto",
        "sources": ["http://source.com"],
        "image": True,
        "images": ["img_07.jpg"],
        "options": [{"label": "A", "text": "Apenas uma opção"}],
    }

    llm_returned = make_dummy_question(
        question_id="",
        sources=[],
        images=[],
    )
    fallback_processor = DummyLLMFallback(llm_returned)

    result = validate_or_fallback_llm(
        parsed_data=parsed_data,
        raw_chunk="raw chunk text",
        exam_type="multiple_choice",
        llm_callback=fallback_processor,
    )

    expected_options_count = 5
    assert result.question_id == "enem_2024_d1_azul_q07_ab13c122"
    assert result.sources == ["http://source.com"]
    assert result.image is True
    assert result.images == ["img_07.jpg"]
    assert result.statement == "Enunciado corrigido pelo fallback"
    assert len(result.options) == expected_options_count
