"""Deterministic answer key parser using regex patterns.

Extracts question number → correct option mappings from
various common answer key formats found in Brazilian exams.
"""

import re
from typing import Any


def parse_answer_key(text: str) -> dict[int, str]:
    """Extract question_number -> correct_option mapping from answer key text.

    Handles common Brazilian exam answer key formats:
    - "01 - A", "1. B", "Q1: C", "01 A"
    - Tabular formats with columns
    - QUESTÃO 01 ... A patterns

    Args:
        text: Raw text of the answer key.

    Returns:
        Dict mapping question number (int) to option letter (str).
        Example: {1: "A", 2: "C", 3: "B"}
    """
    answer_map: dict[int, str] = {}

    patterns = [
        # "01 - A" or "1 - B" or "01-A"
        r"(?:^|\s)(\d{1,3})\s*[-\u2013\u2014]\s*([A-Ea-e])(?:\s|$|[,;])",
        # "01. A" or "1. B"
        r"(?:^|\s)(\d{1,3})\.\s*([A-Ea-e])(?:\s|$|[,;])",
        # "01) A" or "1) B"
        r"(?:^|\s)(\d{1,3})\)\s*([A-Ea-e])(?:\s|$|[,;])",
        # "Q01: A" or "Q1: B" or "Q.01: A"
        r"[Qq]\.?\s*(\d{1,3})\s*[:=]\s*([A-Ea-e])(?:\s|$|[,;])",
        # "QUESTÃO 01 A" or "Questao 1 B"
        (
            r"[Qq]uest[ãa]o\s*(\d{1,3})\s*[:=\-\u2013\u2014]?\s*([A-Ea-e])"
            r"(?:\s|$|[,;])"
        ),
        # Simple "01 A" (two tokens separated by space)
        r"(?:^|\n)\s*(\d{1,3})\s+([A-Ea-e])(?:\s|$|\n)",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.MULTILINE | re.IGNORECASE)
        for match in matches:
            q_num = int(match[0])
            option = match[1].upper()
            if q_num not in answer_map:
                answer_map[q_num] = option

    return dict(sorted(answer_map.items()))


def apply_answer_key(
    questions: list[Any],
    answer_map: dict[int, str],
) -> int:
    """Apply answer key mappings to a list of Question objects.

    Args:
        questions: List of Question objects (with question_id or
            question fields).
        answer_map: Mapping from question number to correct option letter.

    Returns:
        Number of questions that had their correct_option updated.
    """
    updated = 0

    for question in questions:
        q_num = _extract_number(question.question)
        if q_num and q_num in answer_map:
            question.correct_option = answer_map[q_num]
            question.correct_option_source = "answer_key"
            updated += 1

    return updated


def _extract_number(question_label: str) -> int | None:
    """Extract question number from a label like 'QUESTÃO 01'."""
    match = re.search(r"(\d+)", question_label)
    return int(match.group(1)) if match else None
