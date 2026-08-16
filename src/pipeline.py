import asyncio
import logging
from pathlib import Path

from config import CONFIG
from extractors.exam_extractor import ExamExtractor
from extractors.spatial_extractor import SpatialExamExtractor
from extractors.text_extractor import PDFTextExtractor
from models.question import Exam
from processors import (
    ExamDiagnosticProcessor,
    QuestionProcessor,
    TextProcessor,
)
from processors.llm_fallback_processor import LLMFallbackProcessor
from utils.answer_key_parser import apply_answer_key, parse_answer_key
from utils.file_operations import async_write_json, verify_dir

logger = logging.getLogger(__name__)


async def run_pipeline(
    exam_pdf_path: Path,
    answer_key_pdf_path: Path | None,
    images_output_dir: Path,
    *,
    output_path: Path | None = None,
) -> Exam:
    """Run the full exam extraction pipeline.

    Routes to the appropriate pipeline implementation based on
    CONFIG.pipeline.mode:
    - "llm": Original LLM-heavy pipeline
    - "dla": DLA-first with LLM fallback only for failed validations
    - "hybrid": DLA-first with LLM enrichment (classification)

    Args:
        exam_pdf_path: Path to the exam PDF file.
        answer_key_pdf_path: Path to the answer key PDF (or None).
        images_output_dir: Directory to store extracted images.
        output_path: If provided, write the result JSON to this path.

    Returns:
        The constructed Exam object.

    Raises:
        RuntimeError: If the exam diagnostic fails (LLM mode only).
    """
    mode = CONFIG.pipeline.mode
    logger.info("Running pipeline in '%s' mode.", mode)

    if mode == "llm":
        return await _run_llm_pipeline(
            exam_pdf_path, answer_key_pdf_path, images_output_dir, output_path
        )
    if mode == "hybrid":
        return await _run_hybrid_pipeline(
            exam_pdf_path, answer_key_pdf_path, images_output_dir, output_path
        )
    return await _run_dla_pipeline(
        exam_pdf_path,
        answer_key_pdf_path,
        images_output_dir,
        output_path,
    )


async def _run_llm_pipeline(
    exam_pdf_path: Path,
    answer_key_pdf_path: Path | None,
    images_output_dir: Path,
    output_path: Path | None,
) -> Exam:
    """Original LLM-heavy pipeline (unchanged behavior)."""
    exam_extractor = ExamExtractor()
    text_processor = TextProcessor()

    exam_diagnostic_processor = ExamDiagnosticProcessor()

    question_processor = QuestionProcessor()

    logger.info("Running exam diagnostic...")
    exam_metadata = await exam_diagnostic_processor.diagnose(
        prompt_path="diagnostic/v3.md",
        exam_pdf_path=exam_pdf_path,
        answer_key_pdf_path=answer_key_pdf_path,
    )

    if exam_metadata is None:
        msg = "Failed to diagnose the exam."
        raise RuntimeError(msg)

    logger.info("Starting exam processing pipeline...")

    logger.info("Extracting content from PDFs...")
    exam_data = await asyncio.to_thread(
        exam_extractor.extract_content,
        exam_pdf_path=exam_pdf_path,
        answer_key_pdf_path=answer_key_pdf_path,
        images_output_dir=images_output_dir,
    )

    logger.info("Cleaning text...")
    cleaned_exam_text = text_processor.clean_text(exam_data["text"])

    logger.info("Splitting exam into exam content and answer key...")
    exam_text, answer_key_text = question_processor.split_answer_key(
        cleaned_exam_text
    )

    logger.info("Splitting exam into question chunks...")
    question_chunks = question_processor.split_into_questions(exam_text)

    logger.info("Extracted %d question chunks.", len(question_chunks))

    logger.info("Structuring questions using LLM...")
    structured_questions = await question_processor.structure_questions(
        "structure_questions/v4.md",
        question_chunks,
        answer_key_text,
        exam_metadata,
    )

    logger.info("Attaching images to questions...")
    question_processor.attach_images_to_questions(
        structured_questions, exam_data["images_map"]
    )

    exam = Exam(
        metadata=exam_metadata,
        questions=structured_questions,
    )

    if output_path is not None:
        logger.info("Writing output to %s...", output_path)
        await async_write_json(output_path, exam.model_dump())

    logger.info(
        "Successfully processed %d questions.",
        len(structured_questions),
    )

    return exam


async def _run_dla_pipeline(
    exam_pdf_path: Path,
    answer_key_pdf_path: Path | None,
    images_output_dir: Path,
    output_path: Path | None,
) -> Exam:
    """DLA-first pipeline with optional LLM enrichment.

    Uses deterministic spatial analysis for extraction and
    only falls back to LLM for questions that fail Pydantic
    validation.
    """

    answer_key_text = None
    if answer_key_pdf_path and await verify_dir(answer_key_pdf_path):
        logger.info("Extracting answer key from separate PDF...")
        text_extractor = PDFTextExtractor()
        answer_key_text = text_extractor.extract_text(answer_key_pdf_path)

    logger.info("Initializing LLM fallback processor...")
    fallback = LLMFallbackProcessor()

    logger.info("Running spatial DLA extraction...")
    spatial_extractor = SpatialExamExtractor(
        llm_fallback_callback=fallback,
    )
    exam = await asyncio.to_thread(
        spatial_extractor.extract,
        exam_pdf_path,
        images_output_dir,
        answer_key_text,
    )

    # 4. Apply answer key if available
    if answer_key_text:
        logger.info("Applying answer key...")
        answer_map = parse_answer_key(answer_key_text)
        if answer_map:
            updated = apply_answer_key(exam.questions, answer_map)
            logger.info(
                "Applied answer key to %d/%d questions.",
                updated,
                len(exam.questions),
            )

    # 5. Save output
    if output_path is not None:
        logger.info("Writing output to %s...", output_path)
        await async_write_json(output_path, exam.model_dump())

    logger.info(
        "Successfully processed %d questions.",
        len(exam.questions),
    )

    return exam


async def _run_hybrid_pipeline(
    exam_pdf_path: Path,
    answer_key_pdf_path: Path | None,
    images_output_dir: Path,
    output_path: Path | None,
) -> Exam:
    """
    Pipeline hybrid: diagnóstico LLM -> DLA + fallback ->
    (enriquecimento posterior).

    Fluxo:
      1. Diagnóstico do exame via LLM (ExamDiagnosticProcessor -> ExamProfile).
      2. Extração determinística via DLA (SpatialExamExtractor), usando o
         ExamProfile diagnosticado para:
         - guiar validate_or_fallback_llm com exam_type real;
         - mergir com metadados determinísticos no Exam final.
      3. Aplicação do gabarito.
      4. (Posterior) Enriquecimento batch LLM: classificação area/topic
         escrita em question.metadata.
    """

    # 1. Exam diagnosis (LLM)
    exam_diagnostic_processor = ExamDiagnosticProcessor()

    logger.info("Running exam diagnostic...")
    exam_metadata = await exam_diagnostic_processor.diagnose(
        prompt_path="diagnostic/v3.md",
        exam_pdf_path=exam_pdf_path,
        answer_key_pdf_path=answer_key_pdf_path,
    )

    if exam_metadata is None:
        logger.warning(
            "Hybrid mode: exam diagnostic returned None; "
            "falling back to deterministic-only metadata."
        )

    # 2. Extract answer key text if separate PDF provided
    answer_key_text = None
    if answer_key_pdf_path and await verify_dir(answer_key_pdf_path):
        logger.info("Extracting answer key from separate PDF...")
        text_extractor = PDFTextExtractor()
        answer_key_text = text_extractor.extract_text(answer_key_pdf_path)

    # 3. Create LLM fallback callback
    logger.info("Initializing LLM fallback processor...")
    fallback = LLMFallbackProcessor()

    # 4. Run spatial extraction (deterministic + fallback), passing exam_metadata
    logger.info("Running spatial DLA extraction...")
    spatial_extractor = SpatialExamExtractor(
        llm_fallback_callback=fallback,
    )
    exam = await asyncio.to_thread(
        spatial_extractor.extract,
        exam_pdf_path,
        images_output_dir,
        answer_key_text,
        exam_metadata,
    )

    if answer_key_text:
        logger.info("Applying answer key...")
        answer_map = parse_answer_key(answer_key_text)
        if answer_map:
            updated = apply_answer_key(exam.questions, answer_map)
            logger.info(
                "Applied answer key to %d/%d questions.",
                updated,
                len(exam.questions),
            )

    # 6. Enrich with LLM classification (hybrid mode) — POSTERIOR
    # TODO: implementar enriquecimento batch LLM (area/topic -> question.metadata)
    logger.info("Hybrid mode: LLM enrichment not yet implemented.")

    # 7. Save output
    if output_path is not None:
        logger.info("Writing output to %s...", output_path)
        await async_write_json(output_path, exam.model_dump())

    logger.info(
        "Successfully processed %d questions.",
        len(exam.questions),
    )

    return exam


async def run_pipeline_cli() -> None:
    """CLI entry-point that uses the default hardcoded paths."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    await run_pipeline(
        exam_pdf_path=Path("data/prova.pdf"),
        answer_key_pdf_path=Path("data/gabarito.pdf"),
        images_output_dir=CONFIG.paths.extracted_images_dir,
        output_path=CONFIG.paths.final_output_path,
    )


if __name__ == "__main__":
    asyncio.run(run_pipeline_cli())
