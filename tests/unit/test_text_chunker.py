
import pytest

from claimwise.ingestion.pdf_loader import (
    PageExtraction,
    ExtractedPDFElement,
    PDFExtractionResult,
)
from claimwise.chunking.text_chunker import (
    chunk_document,
    estimate_tokens,
)


def create_extraction_result():
    """Create a sample two-page extraction result."""

    return PDFExtractionResult(
        file_path="sample_policy.pdf",
        file_name="sample_policy.pdf",
        total_pages=2,
        title="Sample Health Policy",
        author="ClaimWise Test",
        pages=[
            PageExtraction(
                page_number=1,
                text=(
                    "Section 1: Waiting Periods\n\n"
                    "Pre-existing diseases are covered "
                    "after thirty-six months of continuous coverage."
                ),
                character_count=120,
                needs_ocr=False,
                extraction_method="native",
            ),
            PageExtraction(
                page_number=2,
                text=(
                    "Section 2: Room Rent\n\n"
                    "Room rent is subject to the limits "
                    "mentioned in the policy schedule."
                ),
                character_count=100,
                needs_ocr=False,
                extraction_method="native",
            ),
        ],
        elements=[
            ExtractedPDFElement(
                element_id="element-001",
                page_number=1,
                element_index=0,
                element_type="text",
                content_text="Section 1: Waiting Periods",
                bounding_box={"x0": 50, "y0": 50, "x1": 300, "y1": 70},
                metadata={"element_role": "heading"},
            ),
            ExtractedPDFElement(
                element_id="element-002",
                page_number=1,
                element_index=1,
                element_type="text",
                content_text=(
                    "Pre-existing diseases are covered "
                    "after thirty-six months of continuous coverage."
                ),
                bounding_box={"x0": 50, "y0": 75, "x1": 450, "y1": 110},
                metadata={"element_role": "paragraph"},
            ),
            ExtractedPDFElement(
                element_id="element-003",
                page_number=2,
                element_index=0,
                element_type="text",
                content_text="Section 2: Room Rent",
                bounding_box={"x0": 50, "y0": 50, "x1": 300, "y1": 70},
                metadata={"element_role": "heading"},
            ),
            ExtractedPDFElement(
                element_id="element-004",
                page_number=2,
                element_index=1,
                element_type="text",
                content_text=(
                    "Room rent is subject to the limits "
                    "mentioned in the policy schedule."
                ),
                bounding_box={"x0": 50, "y0": 75, "x1": 450, "y1": 110},
                metadata={"element_role": "paragraph"},
            ),
        ],
    )

def create_custom_extraction_result(elements):
    """Create an extraction result using custom source elements."""

    return PDFExtractionResult(
        file_path="custom_policy.pdf",
        file_name="custom_policy.pdf",
        total_pages=1,
        pages=[],
        title="Custom Policy",
        author="ClaimWise Test",
        elements=elements,
    )


def create_element(element_id, element_index, content_text):
    """Create a source text element for chunking tests."""

    return ExtractedPDFElement(
        element_id=element_id,
        page_number=1,
        element_index=element_index,
        element_type="text",
        content_text=content_text,
        bounding_box={
            "x0": 50,
            "y0": 50,
            "x1": 450,
            "y1": 100,
        },
        metadata={"element_role": "paragraph"},
    )

def test_chunk_document_creates_chunks():
    result = create_extraction_result()

    chunks = chunk_document(
        result,
        document_id="test-document-001",
    )

    assert len(chunks) > 0


def test_chunks_preserve_document_id():
    result = create_extraction_result()

    chunks = chunk_document(
        result,
        document_id="test-document-001",
    )

    assert all(
        chunk.document_id == "test-document-001"
        for chunk in chunks
    )


def test_chunks_preserve_page_numbers():
    result = create_extraction_result()

    chunks = chunk_document(
        result,
        document_id="test-document-001",
    )

    page_numbers = {
        chunk.page_number
        for chunk in chunks
    }

    assert page_numbers == {1, 2}


def test_chunk_indexes_are_sequential():
    result = create_extraction_result()

    chunks = chunk_document(
        result,
        document_id="test-document-001",
    )

    indexes = [
        chunk.chunk_index
        for chunk in chunks
    ]

    assert indexes == list(range(len(chunks)))


def test_chunk_ids_are_unique():
    result = create_extraction_result()

    chunks = chunk_document(
        result,
        document_id="test-document-001",
    )

    chunk_ids = [
        chunk.chunk_id
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_empty_elements_are_skipped():
    result = create_extraction_result()

    result.elements = []

    chunks = chunk_document(
        result,
        document_id="test-document-001",
    )

    assert chunks == []

def test_invalid_document_id_is_rejected():
    result = create_extraction_result()

    with pytest.raises(ValueError):
        chunk_document(
            result,
            document_id=" ",
        )


def test_invalid_chunk_size_is_rejected():
    result = create_extraction_result()

    with pytest.raises(ValueError):
        chunk_document(
            result,
            document_id="test-document-001",
            target_tokens=0,
        )


def test_overlap_must_be_smaller_than_chunk_size():
    result = create_extraction_result()

    with pytest.raises(ValueError):
        chunk_document(
            result,
            document_id="test-document-001",
            target_tokens=100,
            overlap_tokens=100,
        )


def test_token_estimation():
    estimated = estimate_tokens(
        "Health insurance policy waiting period"
    )

    assert estimated == 7

def test_chunks_preserve_source_element_ids():
    result = create_extraction_result()

    chunks = chunk_document(
        result,
        document_id="test-document-001",
    )

    source_ids = {
        element_id
        for chunk in chunks
        for element_id in chunk.source_element_ids
    }

    assert source_ids == {
        "element-001",
        "element-002",
        "element-003",
        "element-004",
    }

    assert all(
        chunk.source_element_ids
        for chunk in chunks
    )
    
def test_chunk_preserves_all_elements_when_multiple_elements_fit():
    result = create_custom_extraction_result([
        create_element(
            "element-001",
            0,
            "Waiting periods apply to pre existing diseases",
        ),
        create_element(
            "element-002",
            1,
            "Coverage begins after thirty six months",
        ),
    ])

    chunks = chunk_document(
        result,
        document_id="test-document-001",
        target_tokens=20,
        overlap_tokens=2,
    )

    assert len(chunks) == 1

    assert chunks[0].source_element_ids == [
        "element-001",
        "element-002",
    ]
    
def test_overlap_preserves_source_element_ids():
    result = create_custom_extraction_result([
        create_element(
            "element-001",
            0,
            "one two three four five six seven eight",
        ),
        create_element(
            "element-002",
            1,
            "nine ten eleven twelve thirteen",
        ),
    ])

    chunks = chunk_document(
        result,
        document_id="test-document-001",
        target_tokens=13,
        overlap_tokens=2,
    )

    assert len(chunks) == 2

    assert chunks[0].source_element_ids == [
        "element-001",
    ]

    assert chunks[1].source_element_ids == [
        "element-001",
        "element-002",
    ]

    # The final word of chunk 0 is repeated in chunk 1.
    assert chunks[0].text.split()[-1] == (
        chunks[1].text.split()[0]
    )
    
def test_long_element_preserves_source_id_across_chunks():
    content = (
        "one two three four five six seven eight nine ten "
        "eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen twenty twentyone "
        "twentytwo twentythree"
    )

    result = create_custom_extraction_result([
        create_element(
            "element-001",
            0,
            content,
        ),
    ])

    chunks = chunk_document(
        result,
        document_id="test-document-001",
        target_tokens=13,
        overlap_tokens=2,
    )

    assert len(chunks) == 3

    # Every chunk must retain the original source element.
    assert all(
        chunk.source_element_ids == ["element-001"]
        for chunk in chunks
    )

    # Verify overlap between consecutive chunks.
    assert chunks[0].text.split()[-1] == (
        chunks[1].text.split()[0]
    )

    assert chunks[1].text.split()[-1] == (
        chunks[2].text.split()[0]
    )