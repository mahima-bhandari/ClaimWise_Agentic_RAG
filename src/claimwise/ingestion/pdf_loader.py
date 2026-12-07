
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4
from statistics import median

import pymupdf

from .ocr import extract_page_ocr_details


# Pages with fewer characters than this are flagged for OCR.
MIN_TEXT_CHARS_FOR_OCR = 40


@dataclass
class PageExtraction:
    """Stores extracted information for one PDF page."""

    page_number: int
    text: str
    character_count: int
    needs_ocr: bool
    extraction_method: str


@dataclass
class ExtractedPDFElement:
    """Stores one extracted source element from a PDF."""

    element_id: str
    page_number: int
    element_index: int
    element_type: str
    content_text: str
    bounding_box: dict[str, float]
    metadata: dict = field(default_factory=dict)


@dataclass
class PDFExtractionResult:
    """Stores the complete PDF extraction result."""

    file_path: str
    file_name: str
    total_pages: int
    pages: list[PageExtraction]
    title: str | None
    author: str | None
    elements: list[ExtractedPDFElement] = field(default_factory=list)

    @property
    def pages_requiring_ocr(self) -> list[int]:
        """Return page numbers that still need OCR."""

        return [
            page.page_number
            for page in self.pages
            if page.needs_ocr
        ]




def _identify_text_elements(
    lines: list[dict],
    page_number: int,
    extraction_method: str,
) -> list[ExtractedPDFElement]:
    """
    Identify document elements from extracted text lines.

    This function is shared by native PDF extraction and OCR.
    Raw extraction blocks/lines are temporary inputs.

    First-pass identification:
    - Detect likely standalone headings.
    - Group nearby, similarly aligned paragraph lines.
    - Preserve source references and bounding boxes.
    """

    if not lines:
        return []

    lines = sorted(
        lines,
        key=lambda item: (
            round(item["bbox"]["y0"], 1),
            item["bbox"]["x0"],
        ),
    )

    visual_sizes = [
        line["visual_size"]
        for line in lines
        if line["visual_size"] > 0
    ]

    typical_size = (
        median(visual_sizes)
        if visual_sizes
        else 0.0
    )

    # Identify likely headings using relative visual size.
    for line in lines:
        line["is_heading"] = (
            typical_size > 0
            and line["visual_size"] >= typical_size * 1.2
        )

    groups = []
    current_group = [lines[0]]

    for next_line in lines[1:]:

        previous_line = current_group[-1]

        previous_box = previous_line["bbox"]
        next_box = next_line["bbox"]

        previous_height = (
            previous_box["y1"] - previous_box["y0"]
        )

        vertical_gap = (
            next_box["y0"] - previous_box["y1"]
        )

        horizontal_difference = abs(
            next_box["x0"] - previous_box["x0"]
        )

        similar_alignment = (
            horizontal_difference <= 18.0
        )

        similar_visual_size = (
            abs(
                next_line["visual_size"]
                - previous_line["visual_size"]
            ) <= max(
                1.5,
                previous_line["visual_size"] * 0.1,
            )
        )

        close_vertical_spacing = (
            -2.0 <= vertical_gap
            <= max(4.0, previous_height * 0.75)
        )

        both_paragraph_lines = (
            not next_line["is_heading"]
            and not previous_line["is_heading"]
        )

        can_merge = (
            similar_alignment
            and similar_visual_size
            and close_vertical_spacing
            and both_paragraph_lines
        )

        if can_merge:
            current_group.append(next_line)
        else:
            groups.append(current_group)
            current_group = [next_line]

    groups.append(current_group)

    elements = []

    for element_index, group in enumerate(groups):

        x0 = min(line["bbox"]["x0"] for line in group)
        y0 = min(line["bbox"]["y0"] for line in group)
        x1 = max(line["bbox"]["x1"] for line in group)
        y1 = max(line["bbox"]["y1"] for line in group)

        content_text = "\n".join(
            line["text"]
            for line in group
        )

        metadata = {
            "extraction_method": extraction_method,
            "element_role": (
                "heading"
                if group[0]["is_heading"]
                else "paragraph"
            ),
            "source_line_count": len(group),
        }

        if extraction_method == "native":
            metadata["source_block_indices"] = sorted({
                line["source_index"]
                for line in group
            })

        elif extraction_method == "ocr":
            metadata["source_line_indices"] = sorted({
                line["source_index"]
                for line in group
            })

            metadata["average_ocr_confidence"] = (
                sum(line["confidence"] for line in group)
                / len(group)
            )

        elements.append(
            ExtractedPDFElement(
                element_id=str(uuid4()),
                page_number=page_number,
                element_index=element_index,
                element_type="text",
                content_text=content_text,
                bounding_box={
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                },
                metadata=metadata,
            )
        )

    return elements


def _extract_native_text_blocks(
    page: pymupdf.Page,
    page_number: int,
) -> list[ExtractedPDFElement]:
    """Extract native PDF text and identify document elements."""

    page_data = page.get_text("dict", sort=True)
    lines = []

    for block_index, block in enumerate(page_data["blocks"]):

        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):

            spans = line.get("spans", [])

            line_text = "".join(
                span.get("text", "")
                for span in spans
            ).strip()

            if not line_text:
                continue

            x0, y0, x1, y1 = line["bbox"]

            font_sizes = [
                float(span.get("size", 0))
                for span in spans
                if span.get("text", "").strip()
            ]

            lines.append({
                "text": line_text,
                "bbox": {
                    "x0": float(x0),
                    "y0": float(y0),
                    "x1": float(x1),
                    "y1": float(y1),
                },
                "visual_size": max(font_sizes, default=0.0),
                "source_index": block_index,
            })

    return _identify_text_elements(
        lines=lines,
        page_number=page_number,
        extraction_method="native",
    )


def _group_ocr_lines_into_elements(
    ocr_blocks,
    page_number: int,
) -> list[ExtractedPDFElement]:
    """Identify document elements from OCR-recognized text lines."""

    lines = []

    for line_index, ocr_line in enumerate(ocr_blocks):

        bbox = ocr_line.bounding_box

        line_height = bbox["y1"] - bbox["y0"]

        lines.append({
            "text": ocr_line.text,
            "bbox": {
                "x0": bbox["x0"],
                "y0": bbox["y0"],
                "x1": bbox["x1"],
                "y1": bbox["y1"],
            },
            "visual_size": line_height,
            "source_index": line_index,
            "confidence": ocr_line.confidence,
        })

    return _identify_text_elements(
        lines=lines,
        page_number=page_number,
        extraction_method="ocr",
    )


def extract_pdf(
    pdf_path: str | Path,
    enable_ocr: bool = True,
    ocr_language: str = "eng",
    ocr_dpi: int = 200,
) -> PDFExtractionResult:
    """
    Validate a PDF, extract native text blocks and apply OCR
    to pages with insufficient native text.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    extracted_pages = []
    extracted_elements = []

    try:
        with pymupdf.open(str(pdf_path)) as document:

            if document.needs_pass:
                raise ValueError(
                    "This PDF is password protected."
                )

            metadata = document.metadata or {}

            for page_index, page in enumerate(document):

                page_number = page_index + 1

                # First attempt: native text extraction.
                native_text = page.get_text(
                    "text",
                    sort=True,
                ).strip()

                final_text = native_text
                extraction_method = "native"

                page_elements = _extract_native_text_blocks(
                    page=page,
                    page_number=page_number,
                )

                # Apply OCR when native text is insufficient.
                if (
                    enable_ocr
                    and len(native_text) < MIN_TEXT_CHARS_FOR_OCR
                ):
                    ocr_result = extract_page_ocr_details(
                        page=page,
                        language=ocr_language,
                        dpi=ocr_dpi,
                    )

                    # Use OCR only when it produces more text.
                    if len(ocr_result.text) > len(native_text):

                        final_text = ocr_result.text
                        extraction_method = "ocr"

                        page_elements = (
                            _group_ocr_lines_into_elements(
                                ocr_blocks=ocr_result.blocks,
                                page_number=page_number,
                            )
                        )

                character_count = len(final_text)

                needs_ocr = (
                    character_count < MIN_TEXT_CHARS_FOR_OCR
                )

                extracted_pages.append(
                    PageExtraction(
                        page_number=page_number,
                        text=final_text,
                        character_count=character_count,
                        needs_ocr=needs_ocr,
                        extraction_method=extraction_method,
                    )
                )

                extracted_elements.extend(page_elements)

            return PDFExtractionResult(
                file_path=str(pdf_path.resolve()),
                file_name=pdf_path.name,
                total_pages=len(document),
                pages=extracted_pages,
                title=metadata.get("title"),
                author=metadata.get("author"),
                elements=extracted_elements,
            )

    except (FileNotFoundError, ValueError):
        raise

    except pymupdf.FileDataError as error:
        raise ValueError(
            "The PDF is invalid, corrupted or unreadable."
        ) from error

    except RuntimeError:
        raise

    except Exception as error:
        raise RuntimeError(
            f"Unexpected error while processing PDF: {error}"
        ) from error
