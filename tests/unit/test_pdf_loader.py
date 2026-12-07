
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from claimwise.ingestion.pdf_loader import (
    extract_pdf,
    _extract_native_text_blocks,
    _group_ocr_lines_into_elements,
)


def create_digital_pdf(pdf_path: Path):
    """Create a PDF containing selectable digital text."""

    document = pymupdf.open()
    page = document.new_page()

    text = (
        "Health Insurance Policy\n"
        "Pre-existing diseases have a waiting period "
        "of thirty-six months.\n"
        "Room rent is subject to policy limits."
    )

    page.insert_textbox(
        pymupdf.Rect(50, 50, 550, 250),
        text,
        fontsize=14,
    )

    document.save(str(pdf_path))
    document.close()


def create_scanned_pdf(pdf_path: Path):
    """Create a PDF containing text as an image."""

    image = Image.new("RGB", (1800, 900), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=65)

    lines = [
        "CLAIMWISE OCR TEST",
        "Health Insurance Policy",
        "Pre-existing diseases have a waiting",
        "period of thirty-six months.",
        "Room rent is subject to policy limits.",
    ]

    y_position = 100

    for line in lines:
        draw.text(
            (100, y_position),
            line,
            fill="black",
            font=font,
        )
        y_position += 130

    image_bytes_path = pdf_path.parent / "temporary_scan.png"
    image.save(image_bytes_path)

    document = pymupdf.open()
    page = document.new_page(width=900, height=450)

    page.insert_image(
        page.rect,
        filename=str(image_bytes_path),
    )

    document.save(str(pdf_path))
    document.close()

    image_bytes_path.unlink()

class FakePDFPage:
    """Provides controlled PyMuPDF-like text extraction data."""

    def __init__(self, blocks):
        self.blocks = blocks

    def get_text(self, mode, sort=False):
        assert mode == "dict"
        return {"blocks": self.blocks}


def create_text_block(lines):
    """Create a PyMuPDF-like text block for testing."""

    return {
        "type": 0,
        "lines": [
            {
                "bbox": [x0, y0, x1, y1],
                "spans": [
                    {
                        "text": text,
                        "size": font_size,
                    }
                ],
            }
            for text, x0, y0, x1, y1, font_size in lines
        ],
    }
    
def create_ocr_line(
    text,
    x0,
    y0,
    x1,
    y1,
    confidence=95.0,
):
    """Create a controlled OCR line for testing."""

    return SimpleNamespace(
        text=text,
        bounding_box={
            "x0": float(x0),
            "y0": float(y0),
            "x1": float(x1),
            "y1": float(y1),
        },
        confidence=confidence,
    )

def test_native_text_extraction(tmp_path):
    """Digitally generated PDFs should use native extraction."""

    pdf_path = tmp_path / "digital_policy.pdf"
    create_digital_pdf(pdf_path)

    result = extract_pdf(pdf_path)

    assert result.total_pages == 1
    assert result.pages[0].extraction_method == "native"
    assert "Health Insurance Policy" in result.pages[0].text
    assert result.pages[0].needs_ocr is False
    
    # Native text should produce source elements.
    assert len(result.elements) > 0

    assert all(
        element.element_type == "text"
        for element in result.elements
    )

    assert all(
        element.metadata["extraction_method"] == "native"
        for element in result.elements
    )

    # Every element should have a unique ID.
    element_ids = [
        element.element_id
        for element in result.elements
    ]

    assert len(element_ids) == len(set(element_ids))

    # Every element should have a valid bounding box.
    for element in result.elements:
        bbox = element.bounding_box

        assert bbox["x1"] > bbox["x0"]
        assert bbox["y1"] > bbox["y0"]

        assert element.page_number == 1
        assert element.content_text.strip()


def test_scanned_pdf_uses_ocr(tmp_path):
    """Image-based PDFs should use OCR."""

    pdf_path = tmp_path / "scanned_policy.pdf"
    create_scanned_pdf(pdf_path)

    result = extract_pdf(pdf_path)

    assert result.total_pages == 1
    assert result.pages[0].extraction_method == "ocr"
    assert "Health Insurance Policy" in result.pages[0].text
    assert result.pages[0].needs_ocr is False
    
    # OCR should produce source elements.
    assert len(result.elements) > 0

    assert all(
        element.metadata["extraction_method"] == "ocr"
        for element in result.elements
    )

    assert all(
        element.element_type == "text"
        for element in result.elements
    )

    # OCR elements must have unique IDs and valid coordinates.
    element_ids = [
        element.element_id
        for element in result.elements
    ]

    assert len(element_ids) == len(set(element_ids))

    for element in result.elements:
        bbox = element.bounding_box

        assert bbox["x1"] > bbox["x0"]
        assert bbox["y1"] > bbox["y0"]

        assert element.page_number == 1
        assert element.content_text.strip()

        assert (
            element.metadata["average_ocr_confidence"] >= 0
        )


def test_ocr_can_be_disabled(tmp_path):
    """OCR should not run when explicitly disabled."""

    pdf_path = tmp_path / "scanned_policy.pdf"
    create_scanned_pdf(pdf_path)

    result = extract_pdf(
        pdf_path,
        enable_ocr=False,
    )

    assert result.pages[0].extraction_method == "native"
    assert result.pages[0].needs_ocr is True


def test_missing_pdf_raises_error(tmp_path):
    """A missing file should raise FileNotFoundError."""

    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        extract_pdf(pdf_path)


def test_wrong_file_extension_raises_error(tmp_path):
    """Non-PDF files should be rejected."""

    file_path = tmp_path / "document.txt"
    file_path.write_text("This is not a PDF.")

    with pytest.raises(ValueError):
        extract_pdf(file_path)

def test_one_native_block_can_produce_multiple_elements():
    """A heading and separate paragraphs should become distinct elements."""

    page = FakePDFPage([
        create_text_block([
            ("Waiting Period", 50, 50, 250, 75, 20),
            (
                "Pre-existing diseases have a waiting period.",
                50, 100, 450, 115, 12
            ),
            (
                "Room rent is subject to policy limits.",
                50, 150, 400, 165, 12
            ),
        ])
    ])

    elements = _extract_native_text_blocks(
        page=page,
        page_number=1,
    )

    assert len(elements) == 3

    assert elements[0].metadata["element_role"] == "heading"
    assert elements[1].metadata["element_role"] == "paragraph"
    assert elements[2].metadata["element_role"] == "paragraph"

    assert elements[0].content_text == "Waiting Period"

    assert (
        elements[1].content_text
        == "Pre-existing diseases have a waiting period."
    )

    assert (
        elements[2].content_text
        == "Room rent is subject to policy limits."
    )

    assert len({
        element.element_id for element in elements
    }) == 3
    
def test_multiple_native_blocks_can_merge_into_one_element():
    """Consecutive lines from separate blocks should merge."""

    page = FakePDFPage([
        create_text_block([
            (
                "Pre-existing diseases have a",
                50, 50, 350, 62, 12
            ),
        ]),
        create_text_block([
            (
                "waiting period of thirty-six months.",
                50, 64, 400, 76, 12
            ),
        ]),
    ])

    elements = _extract_native_text_blocks(
        page=page,
        page_number=1,
    )

    assert len(elements) == 1

    element = elements[0]

    assert element.content_text == (
        "Pre-existing diseases have a\n"
        "waiting period of thirty-six months."
    )

    assert element.metadata["source_block_indices"] == [0, 1]
    assert element.metadata["source_line_count"] == 2
    assert element.metadata["element_role"] == "paragraph"
    
def test_merged_element_preserves_combined_bounding_box():
    """The resulting bounding box should cover all contributing lines."""

    page = FakePDFPage([
        create_text_block([
            ("First line", 50, 50, 200, 62, 12),
        ]),
        create_text_block([
            ("Second line", 55, 64, 250, 76, 12),
        ]),
    ])

    elements = _extract_native_text_blocks(
        page=page,
        page_number=2,
    )

    assert len(elements) == 1

    bbox = elements[0].bounding_box

    assert bbox == {
        "x0": 50.0,
        "y0": 50.0,
        "x1": 250.0,
        "y1": 76.0,
    }

    assert elements[0].page_number == 2

def test_multiple_ocr_lines_merge_into_one_element():
    """Nearby OCR lines should form one paragraph element."""

    ocr_lines = [
        create_ocr_line(
            "Pre-existing diseases have a",
            50, 50, 350, 62,
        ),
        create_ocr_line(
            "waiting period of thirty-six months.",
            50, 64, 400, 76,
        ),
    ]

    elements = _group_ocr_lines_into_elements(
        ocr_blocks=ocr_lines,
        page_number=1,
    )

    assert len(elements) == 1

    element = elements[0]

    assert element.content_text == (
        "Pre-existing diseases have a\n"
        "waiting period of thirty-six months."
    )

    assert element.metadata["extraction_method"] == "ocr"
    assert element.metadata["source_line_count"] == 2
    assert element.metadata["source_line_indices"] == [0, 1]
    
def test_ocr_heading_and_paragraph_are_separate_elements():
    """A visibly larger heading should be separated from paragraph text."""

    ocr_lines = [
        create_ocr_line(
            "Waiting Period",
            50, 50, 250, 72,
        ),
        create_ocr_line(
            "Pre-existing diseases have a waiting period.",
            50, 100, 450, 112,
        ),
    ]

    elements = _group_ocr_lines_into_elements(
        ocr_blocks=ocr_lines,
        page_number=1,
    )

    assert len(elements) == 2

    assert elements[0].metadata["element_role"] == "heading"
    assert elements[1].metadata["element_role"] == "paragraph"

    assert elements[0].content_text == "Waiting Period"
    
    
def test_merged_ocr_element_preserves_bbox_and_confidence():
    """Merged OCR elements should preserve geometry and confidence."""

    ocr_lines = [
        create_ocr_line(
            "First line",
            50, 50, 200, 62,
            confidence=90.0,
        ),
        create_ocr_line(
            "Second line",
            55, 64, 250, 76,
            confidence=80.0,
        ),
    ]

    elements = _group_ocr_lines_into_elements(
        ocr_blocks=ocr_lines,
        page_number=2,
    )

    assert len(elements) == 1

    element = elements[0]

    assert element.bounding_box == {
        "x0": 50.0,
        "y0": 50.0,
        "x1": 250.0,
        "y1": 76.0,
    }

    assert element.metadata["average_ocr_confidence"] == 85.0
    assert element.page_number == 2