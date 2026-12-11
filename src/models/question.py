"""Pydantic models for question and exam data structures.

This module defines the data models used throughout the application,
providing type safety, validation, and IDE support.
"""

import unicodedata
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Areas(StrEnum):
    """Supported areas for questions."""

    LINGUAGENS = "Linguagens"
    CIENCIAS_HUMANAS = "Ciências Humanas"
    CIENCIAS_NATUREZA = "Ciências da Natureza"
    MATEMATICA = "Matemática"


class Languages(StrEnum):
    """Supported languages for questions."""

    LINGUA_PORTUGUESA = "Língua Portuguesa"
    INGLES = "Inglês"
    ESPANHOL = "Espanhol"


def _normalize(value: str) -> str:
    """Remove accents, strip whitespace and lowercase."""
    return (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", "ignore")
        .decode()
        .strip()
        .lower()
    )


def _match_enum(value: str, enum_cls: type[StrEnum]) -> StrEnum | str:
    """Match ``value`` to an enum member after normalization.

    Returns the enum member on match; otherwise returns the original
    value so that Pydantic raises a clear validation error.
    """
    norm = _normalize(value)
    for member in enum_cls:
        if _normalize(member.value) == norm:
            return member
    return value


class QuestionOption(BaseModel):
    """Question answer options."""

    label: str = Field(
        ..., pattern=r"^[A-E]$", description="Option label (A-E)"
    )
    text: str = Field(..., description="Full text of the option")


class QuestionMetadata(BaseModel):
    """Question metadata (area, topic, language)."""

    area: Areas | None = Field(
        default=None,
        description="Question area (e.g., 'Linguagens')",
    )
    topic: str | None = Field(
        default=None, description="Question topic (e.g., 'Álgebra')"
    )
    language: Languages | None = Field(
        default=None,
        description="Question language (e.g., 'Língua Portuguesa')",
    )

    @field_validator("area", mode="before")
    @classmethod
    def normalize_area(cls, v: str | None) -> Areas | str | None:
        """Normalize area value to match the Areas enum."""
        if v is None or isinstance(v, Areas):
            return v
        return _match_enum(v, Areas)

    @field_validator("language", mode="before")
    @classmethod
    def normalize_language(cls, v: str | None) -> Languages | str | None:
        """Normalize language value to match the Languages enum."""
        if v is None or isinstance(v, Languages):
            return v
        return _match_enum(v, Languages)


class Question(BaseModel):
    """Model for a single exam question.

    Attributes:
        question_id: Unique identifier for the question
        question: Question identifier (e.g., "QUESTÃO 01")
        image: Whether the question includes images
        images: List of image file paths associated with this question
        passage_text: Text passage/context for the question
        sources: List of source URLs or references (max 5)
        statement: The actual question statement
        options: Answer options A-E
        correct_option: The correct answer (A-E)
        metadata: Question metadata (area, topic, language)
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question_id": "",
                "question": "QUESTÃO 01",
                "passage_text": "",
                "sources": ["http://example.com"],
                "image": True,
                "images": ["QUESTÃO 01_img123.jpeg"],
                "statement": "Qual é a resposta correta?",
                "options": [
                    {"label": "A", "text": "Opção A"},
                    {"label": "B", "text": "Opção B"},
                    {"label": "C", "text": "Opção C"},
                    {"label": "D", "text": "Opção D"},
                    {"label": "E", "text": "Opção E"},
                ],
                "correct_option": "C",
                "correct_option_source": "answer_key",
                "metadata": {
                    "area": "Ciências Humanas",
                    "topic": "História",
                    "language": "Língua Portuguesa",
                },
            }
        }
    )

    question_id: str = Field(
        default="", description="Unique identifier for the question"
    )
    question: str = Field(..., description="Question identifier")
    passage_text: str = Field(default="", description="Question passage text")
    sources: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Source URLs or references",
    )
    image: bool = Field(default=False, description="Has images")
    images: list[str] = Field(
        default_factory=list, description="List of image paths"
    )
    statement: str = Field(..., description="Question statement")
    options: list[QuestionOption] = Field(..., description="Answer options")
    correct_option: str | None = Field(
        default=None,
        pattern=r"^[A-E]$",
        description="Correct answer label (A-E)",
    )
    correct_option_source: Literal["answer_key", "llm_inference"] | None = (
        Field(
            default=None,
            description="Origin of the correct_option value",
        )
    )
    metadata: QuestionMetadata | None = Field(
        default=None,
        description="Question metadata (area, topic, language)",
    )


class QuestionEnrichment(BaseModel):
    """Model for enriching a question with metadata and
    optional correct option.
    """

    question_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier for the question",
    )
    metadata: QuestionMetadata = Field(
        ..., description="Question metadata (area, topic, language)"
    )
    correct_option: str | None = Field(
        default=None,
        pattern=r"^[A-E]$",
        description=(
            "Correct answer label (A-E), "
            "only when the answer key was not provided"
        ),
    )


class QuestionBatchEnrichment(BaseModel):
    """Batched LLM enrichment output, correlated by question_id."""

    questions: list[QuestionEnrichment] = Field(
        ..., description="List of questions to enrich"
    )
