import re
import unicodedata

import fitz

from utils.build_question_id import extract_question_number


def _normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFD", text)
    text = text.encode("ascii", "ignore").decode("utf-8").lower()
    text = re.sub(r"[--\-]", "_", text)
    text = re.sub(r"[^a-z0-9_ ]", "", text)
    text = re.sub(r"\s+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


TWO_COLUMNS = 2
MIN_PAGES_FOR_HEADER_DETECTION = 3

ANCHOR_PATTERN = re.compile(
    r"^\s*quest[aã]o\s*n?[o°.]?\s*\d{1,3}\b",
    re.IGNORECASE,
)


def find_question_anchors(blocks: list[dict]) -> list[dict]:
    """
    Returns, in reading order, the blocks that are question titles
    (e.g. 'QUESTÃO 01'), along with their bbox and extracted question number.
    """
    anchors = []
    for b in blocks:
        text = "".join(
            span["text"]
            for line in b.get("lines", [])
            for span in line.get("spans", [])
        ).strip()

        if ANCHOR_PATTERN.match(text):
            try:
                number = extract_question_number(text)
            except ValueError:
                continue
            anchors.append(
                {"block": b, "text": text, "number": number, "bbox": b["bbox"]}
            )

    return anchors


def segment_questions(
    blocks: list[dict],
    anchors: list[dict],
    page_width: float,
    page_height: float,
    column_count: int,
) -> list[dict]:
    """
    Segments the page blocks into individual questions based on anchor
    Y-positions.
    Returns a list of dictionaries, each containing:
      - "number": question number
      - "bbox": (x0, y0, x1, y1) bounding box of the question
      - "blocks": list of blocks belonging to this question
    """
    mid_x = page_width / 2.0
    is_two_columns = column_count == TWO_COLUMNS
    questions = []

    # Sort anchors by reading order
    sorted_anchors = sorted(
        anchors,
        key=lambda a: (
            a["bbox"][0] >= mid_x if is_two_columns else 0,
            a["bbox"][1],
        ),
    )

    for idx, anchor in enumerate(sorted_anchors):
        ax0, ay0, ax1, _ = anchor["bbox"]
        anchor_center_x = (ax0 + ax1) / 2.0

        if is_two_columns:
            is_right = anchor_center_x >= mid_x
            x0_bound = mid_x if is_right else 0.0
            x1_bound = page_width if is_right else mid_x
        else:
            is_right = False
            x0_bound = 0.0
            x1_bound = page_width

        # Find the next anchor in the SAME column
        next_anchor_y = page_height
        for other_anchor in sorted_anchors[idx + 1 :]:
            o_x0, o_y0, o_x1, _ = other_anchor["bbox"]
            o_center_x = (o_x0 + o_x1) / 2.0
            other_is_right = is_two_columns and o_center_x >= mid_x
            if other_is_right == is_right:
                next_anchor_y = o_y0
                break

        # Question bbox vertical range: [ay0, next_anchor_y]
        q_bbox = [x0_bound, ay0, x1_bound, next_anchor_y]

        # Get blocks that are inside this question bbox
        q_blocks = []
        for b in blocks:
            bx0, by0, bx1, by1 = b["bbox"]
            b_center_x = (bx0 + bx1) / 2.0
            b_center_y = (by0 + by1) / 2.0

            if (
                q_bbox[1] <= b_center_y < q_bbox[3]
                and q_bbox[0] <= b_center_x < q_bbox[2]
            ):
                q_blocks.append(b)

        questions.append(
            {
                "number": anchor["number"],
                "bbox": q_bbox,
                "blocks": q_blocks,
            }
        )

    return questions


def detect_header_footer_bounds(
    doc: fitz.Document,
    fallback_top_pct: float = 0.08,
    fallback_bottom_pct: float = 0.08,
) -> tuple[float, float]:
    """
    Detects the Y boundaries of headers and footers by comparing repeated
    text across pages.
    Returns (y_min_content, y_max_content) in absolute page coordinates.
    Falls back to a fixed percentage if the document has fewer than 3 pages.
    """
    if doc.page_count < MIN_PAGES_FOR_HEADER_DETECTION:
        rect = doc[0].rect
        return rect.height * fallback_top_pct, rect.height * (
            1.0 - fallback_bottom_pct
        )

    page_height = doc[0].rect.height
    text_by_position: dict[str, list[float]] = {}

    for page in doc:
        blocks = page.get_text("dict").get("blocks", [])
        for b in blocks:
            if b.get("type") != 0:
                continue
            text = "".join(
                span["text"]
                for line in b.get("lines", [])
                for span in line.get("spans", [])
            ).strip()
            if not text:
                continue
            key = _normalize_text(text)
            text_by_position.setdefault(key, []).append(b["bbox"][1])

    # Text that repeats on almost all pages (>= 80%) at the same Y coordinate
    # is header/footer
    repeated_y = [
        sum(ys) / len(ys)
        for ys in text_by_position.values()
        if len(ys) >= doc.page_count * 0.8
    ]

    top_candidates = [y for y in repeated_y if y < page_height * 0.2]
    bottom_candidates = [y for y in repeated_y if y > page_height * 0.8]

    y_min = (
        max(top_candidates) + 5
        if top_candidates
        else page_height * fallback_top_pct
    )
    y_max = (
        min(bottom_candidates) - 5
        if bottom_candidates
        else page_height * (1.0 - fallback_bottom_pct)
    )

    return y_min, y_max


def get_useful_page_blocks(
    page: fitz.Page, y_min: float, y_max: float
) -> list[dict]:
    """
    Returns text/image blocks that are within the useful vertical bounds
    (y_min to y_max).
    Uses center Y for both bounds to avoid discarding valid blocks whose edges
    extend slightly into header/footer zones (e.g. long option text blocks).
    """
    text_page = page.get_text("dict")
    blocks = text_page.get("blocks", [])
    result = []
    for b in blocks:
        y0, y1 = b["bbox"][1], b["bbox"][3]
        center_y = (y0 + y1) / 2.0
        if center_y >= y_min and center_y <= y_max:
            result.append(b)
            continue
        # Always include question anchor blocks even if near header/footer
        text = "".join(
            span["text"]
            for line in b.get("lines", [])
            for span in line.get("spans", [])
        ).strip()
        if ANCHOR_PATTERN.match(text):
            result.append(b)
    return result


def detect_column_count(
    blocks: list[dict], page_width: float, min_density_ratio: float = 0.15
) -> int:
    """
    Decides if the page is single-column (1) or double-column (2) based on
    the text area ratio on the right half of the page. Blocks that span both
    halves (full-width) are excluded from the left/right classification to
    avoid false positives on single-column layouts where full-width blocks
    have center_x near the midpoint.
    """
    mid_x = page_width / 2.0
    left_area = 0.0
    right_area = 0.0

    for b in blocks:
        if b.get("type") != 0:  # ignore non-text blocks (like images)
            continue
        x0, y0, x1, y1 = b["bbox"]
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)

        # Full-width blocks that cross mid_x → skip column classification
        if x0 < mid_x and x1 > mid_x:
            continue

        # Classify by center of block, not left edge
        center_x = (x0 + x1) / 2.0
        if center_x < mid_x:
            left_area += area
        else:
            right_area += area

    classified_area = left_area + right_area
    if classified_area == 0:
        return 1

    right_ratio = right_area / classified_area
    # If the right half has very little content, it's a single-column layout
    return 2 if right_ratio >= min_density_ratio else 1


def sort_blocks_by_reading_order(
    blocks: list[dict], page_width: float
) -> list[dict]:
    """
    Sorts blocks by natural reading order.
    For single-column, sorts strictly by Y.
    For double-column, splits by the X center and sorts each column by Y.
    """
    column_count = detect_column_count(blocks, page_width)

    if column_count == 1:
        return sorted(blocks, key=lambda b: b["bbox"][1])

    mid_x = page_width / 2.0
    col1, col2 = [], []
    for b in blocks:
        x0, _, x1, _ = b["bbox"]
        center_x = (x0 + x1) / 2.0
        (col1 if center_x < mid_x else col2).append(b)

    col1.sort(key=lambda b: b["bbox"][1])
    col2.sort(key=lambda b: b["bbox"][1])
    return col1 + col2
