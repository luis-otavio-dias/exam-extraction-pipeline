"""Pydantic models for question and exam data structures.

This module defines the data models used throughout the application,
providing type safety, validation, and IDE support.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from models.question import Question


class ExamProfile(BaseModel):
    """Model for diagnostic analysis results of an exam PDF."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "exam_name_base": "Exame Nacional do Ensino Médio",
                "exam_name_sigle": "ENEM",
                "exam_variant": "2024 - 1º Dia - Caderno Azul",
                "exam_year": 2024,
                "exam_type": "multiple_choice",
                "exam_style": "enem",
                "answer_key_location": "separate_document",
                "total_questions": 95,
            },
        }
    )

    exam_name_base: str = Field(
        default="unknown",
        description="Official full institutional name of the exam",
    )
    exam_name_sigle: str = Field(
        default="unknown",
        description="Common acronym or short name of the exam or institution",
    )
    exam_variant: str = Field(
        default="unknown",
        description=(
            "Specific variant or edition of the exam"
            " (e.g., '2024 - 1º Dia - Caderno Azul')"
        ),
    )
    exam_year: int = Field(
        default=0, description="Year the exam was administered"
    )
    exam_style: Literal[
        "enem_like", "vestibular", "concurso", "internal_exam", "unknown"
    ] = Field(default="unknown", description="Style of the exam")
    exam_type: Literal["multiple_choice", "open_ended", "mixed", "unknown"] = (
        Field(default="unknown", description="Type of the exam")
    )
    answer_key_location: Literal[
        "same_document", "separate_document", "not_found"
    ] = Field(default="not_found", description="Where the answer key is")
    total_questions: int = Field(
        default=0, description="Estimated total number of questions"
    )


class Exam(BaseModel):
    """Model for complete exam data.

    Attributes:
        questions: List of all questions in the exam
        metadata: Additional metadata about the exam
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "metadata": {
                    "exam_name_base": "Exame Nacional do Ensino Médio",
                    "exam_name_sigle": "ENEM",
                    "exam_variant": "2024 - 1º Dia - Caderno Azul",
                    "exam_year": 2024,
                    "exam_type": "multiple_choice",
                    "exam_style": "enem",
                    "answer_key_location": "separate_document",
                    "total_questions": 95,
                },
                "questions": [
                    {
                        "question_id": "enem_2024_d1_azul_q01_ab13c122",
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
                        "metadata": {
                            "area": "Ciências Humanas",
                            "topic": "História",
                            "language": "Língua Portuguesa",
                        },
                    }
                ],
            }
        }
    )

    metadata: ExamProfile = Field(
        default_factory=ExamProfile, description="Exam profile metadata"
    )
    questions: list[Question] = Field(..., description="List of questions")
