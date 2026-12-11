import pytest
from pydantic import ValidationError

from models.question import Question
from prompts.loader import PromptLoader


def test_structure_prompt_v5_renders_with_runtime_variables() -> None:
    prompt = PromptLoader().load(
        "structure_questions/v5.md",
        format_instructions="JSON schema instructions",
        chunk="QUESTÃO 01\nTexto da questão",
        answer_key_text="Gabarito: 01 - B",
    )

    assert "JSON schema instructions" in prompt
    assert "QUESTÃO 01\nTexto da questão" in prompt
    assert "Gabarito: 01 - B" in prompt
    assert "Maximum of 5 strings" in prompt
    assert "Never invent or infer a missing date" in prompt
    assert '"Ciências da Natureza", "Matemática"' in prompt
    assert '"language" Classification Rules' in prompt
    assert "Never guess or infer the answer" in prompt


def test_question_schema_allows_up_to_five_source_strings() -> None:
    question_data = {
        "question": "QUESTÃO 01",
        "statement": "Enunciado",
        "options": [{"label": "A", "text": "Alternativa"}],
        "sources": [f"source-{index}" for index in range(1, 6)],
    }

    question = Question.model_validate(question_data)

    expected_sources = 5
    assert len(question.sources) == expected_sources


def test_question_schema_rejects_six_source_strings() -> None:
    question_data = {
        "question": "QUESTÃO 01",
        "statement": "Enunciado",
        "options": [{"label": "A", "text": "Alternativa"}],
        "sources": [f"source-{index}" for index in range(1, 7)],
    }

    with pytest.raises(ValidationError):
        Question.model_validate(question_data)
