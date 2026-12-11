"""Spatial exam extractor module.

This module provides functionality to extract the spatial layout of exam
questions from PDF files.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from langchain_core.language_models import BaseChatModel


import re

import fitz

from extractors.image_extractor import (
    PDFImageExtractor,
    associate_images_to_question_bbox,
    save_question_images,
)
from models import (
    Exam,
    ExamProfile,
    Question,
)
from utils.build_question_id import build_question_id
from utils.layout import (
    detect_column_count,
    detect_header_footer_bounds,
    find_question_anchors,
    get_useful_page_blocks,
    segment_questions,
    sort_blocks_by_reading_order,
)
from utils.parsing import (
    clean_repetitive_patterns,
    parse_question_content,
)
from utils.validation import validate_or_fallback_llm

_EXAM_PROFILE_DEFAULTS = ExamProfile().model_dump()


AVG_COLUMNS_THRESHOLD = 1.5


class SpatialExamExtractor:
    """Extract questions deterministically via spatial fitz analysis."""

    def __init__(
        self,
        llm_fallback_callback: Callable[[BaseChatModel], str] | None = None,
    ) -> None:
        self.llm_fallback_callback = llm_fallback_callback
        self.image_extractor = PDFImageExtractor()

    @staticmethod
    def _block_text(block: dict) -> str:
        """Concatenate spans of a fitz block into a single text string."""
        return "".join(
            span["text"]
            for line in block.get("lines", [])
            for span in line.get("spans", [])
        ).strip()

    def _extract_exam_metadata(self, doc: fitz.Document) -> dict:
        """Extract basic exam metadata from the PDF text."""
        metadata: dict = {}
        full_text = ""
        for page in doc:
            text = page.get_text()
            if isinstance(text, str):
                full_text += text

        year_match = re.search(r"ENEM(\d{4})", full_text)
        if year_match:
            metadata["exam_year"] = int(year_match.group(1))
        else:
            year_match = re.search(r"\b(20\d{2})\b", full_text)
            if year_match:
                metadata["exam_year"] = int(year_match.group(1))

        name_match = re.search(
            r"(VESTIBULAR\s+\w+|ENEM|FUVEST|UNICAMP|UNESP|VUNESP)",
            full_text,
            re.IGNORECASE,
        )
        if name_match:
            metadata["exam_name_base"] = name_match.group(1).strip()

        return metadata

    def extract(
        self,
        pdf_path: Path,
        output_dir: Path | None = None,
        answer_key_text: str | None = None,  # noqa: ARG002
        exam_profile: ExamProfile | None = None,
    ) -> Exam:
        """Extract the spatial layout of exam questions from a PDF file.

        Args:
            pdf_path: Path to the PDF file.
            output_dir: Directory to save question images (or None).
            answer_key_text: Text of the answer key (or None).
            exam_profile: Diagnostic LLM profile (hybrid mode).
                When provided, merges with the deterministic metadata
                and uses exam_type to validate questions. When None,
                uses only metadata extracted from the PDF.
        """
        doc = fitz.open(pdf_path)

        exam_metadata = self._extract_exam_metadata(doc)

        y_min, y_max = detect_header_footer_bounds(doc)
        doc_image_counts = self.image_extractor.count_image_occurrences(doc)

        questions: list[Question] = []
        column_counts: list[int] = []

        for page in doc:
            page_width = page.rect.width
            page_height = page.rect.height

            useful_blocks = get_useful_page_blocks(page, y_min, y_max)
            if not useful_blocks:
                continue

            column_count = detect_column_count(useful_blocks, page_width)
            column_counts.append(column_count)
            sorted_blocks = sort_blocks_by_reading_order(
                useful_blocks, page_width
            )

            anchors = find_question_anchors(sorted_blocks)
            if not anchors:
                continue

            segmented = segment_questions(
                sorted_blocks,
                anchors,
                page_width,
                page_height,
                column_count,
            )

            for seg in segmented:
                raw_lines = [
                    self._block_text(b)
                    for b in seg["blocks"]
                    if self._block_text(b)
                ]
                raw_text = clean_repetitive_patterns("\n".join(raw_lines))

                parsed = parse_question_content(raw_text)

                image_infos = associate_images_to_question_bbox(
                    page=page,
                    question_bbox=tuple(seg["bbox"]),
                    doc_image_counts=doc_image_counts,
                    img_extractor=self.image_extractor,
                )

                image_filenames = [info.filename for info in image_infos]
                if output_dir is not None and image_infos:
                    save_question_images(
                        output_dir=output_dir,
                        image_infos=image_infos,
                    )

                global_number = len(questions) + 1
                pdf_number = seg.get("number", global_number)

                if exam_profile is not None:
                    name_base = (
                        exam_profile.exam_name_base
                        if exam_profile.exam_name_base
                        != _EXAM_PROFILE_DEFAULTS["exam_name_base"]
                        else exam_metadata.get("exam_name_base", "unknown")
                    )
                    name_sigle = (
                        exam_profile.exam_name_sigle
                        if exam_profile.exam_name_sigle
                        != _EXAM_PROFILE_DEFAULTS["exam_name_sigle"]
                        else None
                    )
                    variant = (
                        exam_profile.exam_variant
                        if exam_profile.exam_variant
                        != _EXAM_PROFILE_DEFAULTS["exam_variant"]
                        else "unknown"
                    )
                    year = (
                        exam_profile.exam_year
                        if exam_profile.exam_year
                        != _EXAM_PROFILE_DEFAULTS["exam_year"]
                        else exam_metadata.get("exam_year", 0)
                    )
                else:
                    name_base = exam_metadata.get("exam_name_base", "unknown")
                    name_sigle = None
                    variant = "unknown"
                    year = exam_metadata.get("exam_year", 0)

                question_id = build_question_id(
                    exam_name_base=name_base,
                    exam_name_sigle=name_sigle,
                    exam_variant=variant,
                    exam_year=year,
                    question_number=global_number,
                )

                parsed_data = {
                    "question_id": question_id,
                    "question": f"QUESTÃO {pdf_number:02d}",
                    "passage_text": parsed.get("passage_text", ""),
                    "statement": parsed["statement"] or f"q{pdf_number}",
                    "options": [
                        {"label": o["label"], "text": o["text"]}
                        for o in parsed["options"]
                    ],
                    "correct_option": parsed.get("correct_option", "A"),
                    "sources": parsed.get("sources", []),
                    "image": bool(image_filenames),
                    "images": image_filenames,
                    "metadata": {},
                }

                if not parsed["options"]:
                    parsed_data["metadata"]["possible_type"] = "open_ended"

                question = validate_or_fallback_llm(
                    parsed_data=parsed_data,
                    raw_chunk=raw_text,
                    exam_type=(
                        exam_profile.exam_type
                        if exam_profile is not None
                        else "unknown"
                    ),
                    llm_callback=self.llm_fallback_callback,
                )

                questions.append(question)

        doc.close()

        exam_style = "unknown"
        if column_counts:
            avg_columns = sum(column_counts) / len(column_counts)
            exam_style = (
                "enem_like"
                if avg_columns >= AVG_COLUMNS_THRESHOLD
                else "vestibular"
            )

        merged_profile = _merge_exam_profile(
            deterministic=exam_metadata,
            llm_profile=exam_profile,
            total_questions=len(questions),
            exam_style=exam_style,
        )

        return Exam(
            metadata=merged_profile,
            questions=questions,
        )


def _merge_exam_profile(
    deterministic: dict,
    llm_profile: ExamProfile | None,
    total_questions: int,
    exam_style: str,
) -> ExamProfile:
    """Merge the deterministic and LLM-based exam profile into a single
    ExamProfile.

    Fields from the LLM profile take precedence over the default values
    (ex: exam_name_base != "unknown"). total_questions and exam_style
    are always deterministic (derived from the spatial analysis).
    """
    profile_data: dict = {}

    if llm_profile is not None:
        llm_dump = llm_profile.model_dump()
        for key, llm_value in llm_dump.items():
            default_value = _EXAM_PROFILE_DEFAULTS.get(key)
            if llm_value != default_value:
                profile_data[key] = llm_value

    profile_data.setdefault(
        "exam_name_base",
        deterministic.get("exam_name_base", "unknown"),
    )
    profile_data.setdefault("exam_year", deterministic.get("exam_year", 0))

    profile_data["total_questions"] = total_questions
    profile_data["exam_style"] = exam_style

    return ExamProfile.model_validate(profile_data)
