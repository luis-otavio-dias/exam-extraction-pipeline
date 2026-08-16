"""Motor de validação e fallback cirúrgico LLM (issue 05)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable


import time

from models.question import Question, QuestionOption


def validate_parsed_question(
    parsed_data: dict[str, Any],
    exam_type: str,
) -> Question:
    """Valida resultado determinístico considerando exam_type e coerência.

    Regras:
      - Pydantic valida min_length em statement e text das options.
      - multiple_choice com < 4 alternativas -> ValueError.
      - open_ended com alternativas -> ValueError (possível mistura).
      - image=True e images=[] -> ValueError.

    Args:
        parsed_data: dict com campos de Question.
        exam_type: 'multiple_choice', 'open_ended', 'mixed', 'unknown'.

    Returns:
        Question validada.

    Raises:
        pydantic.ValidationError: se campos mínimos falham.
        ValueError: se regras de coerência falham.
    """
    q = Question.model_validate(parsed_data)

    if exam_type == "multiple_choice" and len(q.options) < 4:
        raise ValueError(
            f"Alternativas insuficientes: {len(q.options)} encontradas."
        )

    if exam_type == "open_ended" and len(q.options) > 0:
        raise ValueError(
            "Questão aberta com alternativas extraídas — "
            "possível falha de parsing."
        )

    if q.image and not q.images:
        raise ValueError(
            "Questão marcada com imagem mas nenhuma imagem associada."
        )

    return q


def validate_or_fallback_llm(
    parsed_data: dict[str, Any],
    raw_chunk: str,
    exam_type: str,
    llm_callback: Callable[[str], Question] | None = None,
) -> Question:
    """Orquestra validação determinística + fallback cirúrgico LLM.

    Tenta validate_parsed_question primeiro. Se falhar:
      - se llm_callback fornecido: invoca callback para recuperar.
      - senão: monta Question marcada com validation_errors + needs_review.

    Args:
        parsed_data: dict com campos de Question.
        raw_chunk: texto bruto da questão (para o LLM recuperar).
        exam_type: tipo do exame (multiple_choice, open_ended, mixed, unknown).
        llm_callback: callable que recebe raw_chunk e retorna Question.

    Returns:
        Question validada ou recuperada/marcada.
    """
    try:
        return validate_parsed_question(parsed_data, exam_type)
    except Exception as err:
        if llm_callback is not None:
            try:
                if hasattr(llm_callback, "process_single_chunk"):
                    return llm_callback.process_single_chunk(raw_chunk)
                return llm_callback(raw_chunk)
            except Exception as llm_err:
                return _mark_needs_review(
                    parsed_data, [str(err), str(llm_err)]
                )
        return _mark_needs_review(parsed_data, [str(err)])


def _mark_needs_review(
    parsed_data: dict[str, Any],
    errors: list[str],
) -> Question:
    """Marca questão com validation_errors + status needs_review."""
    data = dict(parsed_data)
    data.setdefault("metadata", {})
    data.setdefault("correct_option", "A")
    data.setdefault("statement", "")
    data.setdefault("options", [])
    data["metadata"]["validation_errors"] = errors
    data["metadata"]["status"] = "needs_review"
    return Question.model_validate(data)


class LLMStub:
    """Stub/falso do processador LLM para testes e integração.

    Interface esperada em produção: process_single_chunk(raw) -> Question.
    Aqui: simula delay curto e retorna Question sintética com 5 options A-E.
    """

    def __init__(self, delay: float = 0.01) -> None:
        self.delay = delay

    def process_single_chunk(self, raw_chunk: str) -> Question:
        time.sleep(self.delay)
        return Question(
            question_id="stub_recovered",
            question="QUESTÃO RECOVERED",
            statement="Enunciado recuperado pelo stub LLM.",
            options=[
                QuestionOption(label=char, text=f"alternativa {char}")
                for char in ["A", "B", "C", "D", "E"]
            ],
            correct_option="A",
        )
