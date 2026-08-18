"""Image extraction module for PDF files.

This module provides functionality to extract images from PDF files
with configurable quality filters and question mapping.
"""

import base64
import io
import logging
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from fitz import Document, Page
from PIL import Image

from config import CONFIG, ImageFilterConfig

logger = logging.getLogger(__name__)


class PDFImageExtractor:
    """Handles PDF image extraction with configurable filters."""

    def __init__(self, filter_config: ImageFilterConfig | None = None) -> None:
        """Initialize the image extractor.

        Args:
            filter_config: Configuration for image quality filters.
                          If None, uses default from CONFIG.
        """
        self.filter_config = filter_config or CONFIG.image_filter
        self.question_pattern = re.compile(
            CONFIG.question.question_split_pattern, re.IGNORECASE
        )

    def count_image_occurrences(self, doc: Document) -> dict[int, int]:
        """Count occurrences of each image in the PDF document.

        Args:
            doc: The PDF document.

        Returns:
            Dictionary mapping image xref to its occurrence count.
        """
        image_counts = {}

        for page in doc.pages():
            images = page.get_images(full=True)
            for img in images:
                xref = img[0]
                image_counts[xref] = image_counts.get(xref, 0) + 1

        return image_counts

    def passes_filters(
        self,
        image: Image.Image,
        image_bytes: bytes,
        xref: int,
        image_counts: dict[int, int],
    ) -> bool:
        """Check if an image passes the defined quality filters.

        Args:
            image: PIL Image object
            image_bytes: Raw image bytes
            xref: Image xref identifier
            image_counts: Dictionary of image occurrence counts

        Returns:
            True if image passes all filters, False otherwise.
        """

        if image_counts[xref] > self.filter_config.max_repetitions:
            return False

        if len(image_bytes) < self.filter_config.min_size_bytes:
            return False

        width, height = image.size
        if (
            width < self.filter_config.min_width
            or height < self.filter_config.min_height
        ):
            return False

        aspect_ratio = width / height
        if (
            aspect_ratio > self.filter_config.max_aspect_ratio
            or aspect_ratio < self.filter_config.min_aspect_ratio
        ):
            return False

        image_rgb = image.convert("RGB")
        colors = image_rgb.getcolors(maxcolors=10000)
        if colors and len(colors) < self.filter_config.min_unique_colors:
            return False

        # Check for palette mode with transparency (likely icon/logo)
        return not (image.mode == "P" and "transparency" in image.info)

    def save_image(
        self,
        image_bytes: bytes,
        output_path: Path,
        filename: str,
    ) -> None:
        """Save image to the specified output path.

        Args:
            image_bytes: Raw image bytes
            output_path: Directory to save the image
            filename: Name of the file to save
        """
        output_path.mkdir(parents=True, exist_ok=True)
        file_path = output_path / filename
        with file_path.open("wb") as f:
            f.write(image_bytes)

    def extract_and_filter_image(
        self,
        doc: Document,
        xref: int,
        image_counts: dict[int, int],
        current_question: str,
        output_dir: Path,
    ) -> str | None:
        """Extract and filter a single image if it passes quality checks.

        Args:
            doc: The PDF document
            xref: Image xref identifier
            image_counts: Dictionary of image occurrence counts
            current_question: Question identifier this image belongs to
            output_dir: Directory to save the image

        Returns:
            Image filename if image was saved, None otherwise
        """
        base_image = doc.extract_image(xref)
        image_bytes = base_image["image"]

        try:
            image = Image.open(BytesIO(image_bytes))

            if self.passes_filters(image, image_bytes, xref, image_counts):
                img_filename = (
                    f"{current_question}_img{xref}.{base_image['ext']}"
                )
                self.save_image(image_bytes, output_dir, img_filename)
                return img_filename

        except Exception:
            logger.exception("Error processing xref %d", xref)

        return None


@dataclass
class ImageInfo:
    """
    Represents an image associated with a question, with bytes ready to be
    written.
    """

    xref: int
    filename: str
    ext: str
    image_bytes: bytes
    b64_data: str


def associate_images_to_question_bbox(
    page: Page,
    question_bbox: tuple[float, float, float, float],
    doc_image_counts: dict[int, int],
    img_extractor: PDFImageExtractor,
) -> list[ImageInfo]:
    """
    Associate images from the page to the question bounding box if their
    centers (X, Y) are within the box and pass the quality filters.
    Returns ImageInfo with bytes ready to be written.
    """
    qx0, qy0, qx1, qy1 = question_bbox
    associated: list[ImageInfo] = []

    for img_info in page.get_images(full=True):
        xref = img_info[0]
        rects = page.get_image_rects(xref)
        if not rects:
            continue

        img_rect = rects[0]
        img_center_y = (img_rect.y0 + img_rect.y1) / 2.0
        img_center_x = (img_rect.x0 + img_rect.x1) / 2.0

        if qy0 <= img_center_y <= qy1 and qx0 <= img_center_x <= qx1:
            base_img = page.parent.extract_image(xref)
            image_bytes = base_img["image"]
            ext = base_img["ext"]
            pil_img = Image.open(io.BytesIO(image_bytes))

            if img_extractor.passes_filters(
                pil_img, image_bytes, xref, doc_image_counts
            ):
                filename = f"img_xref_{xref}.{ext}"
                b64_data = base64.b64encode(image_bytes).decode("utf-8")
                associated.append(
                    ImageInfo(
                        xref=xref,
                        filename=filename,
                        ext=ext,
                        image_bytes=image_bytes,
                        b64_data=b64_data,
                    )
                )

    return associated


def build_images_b64(image_infos: list[ImageInfo]) -> list[dict]:
    """
    Convert ImageInfo to base64 dict for JSON output.
    """
    return [
        {
            "type": "base64",
            "filename": info.filename,
            "type_b64": "base64",
            "data": info.b64_data,
        }
        for info in image_infos
    ]


def save_question_images(
    output_dir: Path,
    image_infos: list[ImageInfo],
) -> list[dict]:
    """
    Write each ImageInfo to output_dir and return a list of dicts
    with both file path (for JSON) and base64
    (for compatibility with convert.py).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    result: list[dict] = []

    for info in image_infos:
        file_path = output_dir / info.filename
        file_path.write_bytes(info.image_bytes)

        result.append(
            {
                "type": "file",
                "path": str(file_path.resolve()),
                "filename": info.filename,
                "type_b64": "base64",
                "data": info.b64_data,
            }
        )

    return result
