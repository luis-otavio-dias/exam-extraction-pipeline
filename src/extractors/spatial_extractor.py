"""Extrator deterministico v2 — integra utils das issues 01-04.

Backend: PyMuPDF (fitz) puro. Sem OCR/Docling.
Saida: modelo `Exam` Pydantic validado.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

import fitz

from models.question import (
    Exam,
    ExamProfile,
    Question,
    QuestionOption,
)
from utils.build_question_id import build_question_id, extract_question_number
from extractors.image_extractor import (
    PDFImageExtractor,
    ImageInfo,
    associate_images_to_question_bbox,
    build_images_b64,
    save_question_images,
)
from utils.layout import (
    detect_column_count,
    find_question_anchors,
    get_useful_page_blocks,
    segment_questions,
    sort_blocks_by_reading_order,
    detect_header_footer_bounds,
)
from utils.parsing import (
    clean_repetitive_patterns,
    parse_question_content,
)
from utils.validation import validate_or_fallback_llm


class SpatialExamExtractor:
    """Extrai questoes deterministicamente via analise espacial fitz."""

    def __init__(self, llm_fallback_callback: Callable | None = None) -> None:
        self.llm_fallback_callback = llm_fallback_callback
        self.image_extractor = PDFImageExtractor()

    @staticmethod
    def _block_text(block: dict) -> str:
        """Concatena spans de um block fitz num texto unico."""
        return "".join(
            span["text"]
            for line in block.get("lines", [])
            for span in line.get("spans", [])
        ).strip()

    def _extract_exam_metadata(self, doc: fitz.Document) -> dict:
        """Varre texto do PDF para extrair metadados básicos do exame."""
        metadata: dict = {}
        full_text = ""
        for page in doc:
            full_text += page.get_text()

        # Ano do exame: procura por ENEM2024 ou ano isolado
        year_match = re.search(r"ENEM(\d{4})", full_text)
        if year_match:
            metadata["exam_year"] = int(year_match.group(1))
        else:
            year_match = re.search(r"\b(20\d{2})\b", full_text)
            if year_match:
                metadata["exam_year"] = int(year_match.group(1))

        # Nome do exame: procura por headers conhecidos
        name_match = re.search(
            r"(VESTIBULAR\s+\w+|ENEM|FUVEST|UNICAMP|UNESP|VUNESP)",
            full_text,
            re.IGNORECASE,
        )
        if name_match:
            metadata["exam_name_base"] = name_match.group(1).strip()

        return metadata

    def extract(self, pdf_path: Path, output_dir: Path | None = None, answer_key_text: str | None = None) -> Exam:
        """Extrai questoes deterministicamente via analise espacial fitz."""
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
            sorted_blocks = sort_blocks_by_reading_order(useful_blocks, page_width)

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
                    self._block_text(b) for b in seg["blocks"] if self._block_text(b)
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
                images_b64 = build_images_b64(image_infos)
                if output_dir is not None and image_infos:
                    save_question_images(
                        output_dir=output_dir,
                        image_infos=image_infos,
                    )

                global_number = len(questions) + 1
                pdf_number = seg.get("number", global_number)
                question_id = build_question_id(
                    exam_name_base=exam_metadata.get("exam_name_base", "unknown"),
                    exam_name_sigle=None,
                    exam_variant="unknown",
                    exam_year=exam_metadata.get("exam_year", 0),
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
                    "metadata": {"images_b64": images_b64},
                }

                if not parsed["options"]:
                    parsed_data["metadata"]["possible_type"] = "open_ended"

                question = validate_or_fallback_llm(
                    parsed_data=parsed_data,
                    raw_chunk=raw_text,
                    exam_type="unknown",
                    llm_callback=self.llm_fallback_callback,
                )

                questions.append(question)

        doc.close()

        exam_style = "unknown"
        if column_counts:
            avg_columns = sum(column_counts) / len(column_counts)
            exam_style = "enem_like" if avg_columns >= 1.5 else "vestibular"

        return Exam(
            metadata=ExamProfile(
                total_questions=len(questions),
                exam_name_base=exam_metadata.get("exam_name_base", "unknown"),
                exam_year=exam_metadata.get("exam_year", 0),
                exam_style=exam_style,
            ),
            questions=questions,
        )
