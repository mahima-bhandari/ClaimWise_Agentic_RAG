
from dataclasses import dataclass, field
from math import ceil
from uuid import uuid4

from claimwise.ingestion.pdf_loader import PDFExtractionResult


@dataclass
class TextChunk:
    """Represents one searchable piece of a policy document."""

    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    page_number: int
    estimated_tokens: int
    source_element_ids: list[str] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    """
    Estimate token count without loading a tokenizer.

    This is a rough estimate, not an exact model token count.
    """

    word_count = len(text.split())

    return ceil(word_count * 1.3)


def _create_chunk(
    words_with_sources: list[tuple[str, str]],
    document_id: str,
    chunk_index: int,
    page_number: int,
) -> TextChunk | None:
    """Create a chunk while preserving its source element IDs."""

    if not words_with_sources:
        return None

    chunk_text = " ".join(
        word for word, _ in words_with_sources
    ).strip()

    if not chunk_text:
        return None

    source_element_ids = list(dict.fromkeys(
        element_id
        for _, element_id in words_with_sources
    ))

    return TextChunk(
        chunk_id=str(uuid4()),
        document_id=document_id,
        chunk_index=chunk_index,
        text=chunk_text,
        page_number=page_number,
        estimated_tokens=estimate_tokens(chunk_text),
        source_element_ids=source_element_ids,
    )


def chunk_document(
    extraction_result: PDFExtractionResult,
    document_id: str,
    target_tokens: int = 400,
    overlap_tokens: int = 60,
) -> list[TextChunk]:
    """
    Convert identified PDF document elements into searchable chunks.

    Chunks are created page by page to preserve citation accuracy.

    Each chunk retains the IDs of every source element contributing
    words to it, including elements represented through overlap.
    """

    if not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    if target_tokens <= 0:
        raise ValueError("Target tokens must be positive.")

    if overlap_tokens < 0:
        raise ValueError("Overlap tokens cannot be negative.")

    if overlap_tokens >= target_tokens:
        raise ValueError(
            "Overlap must be smaller than the target chunk size."
        )

    words_per_chunk = max(1, int(target_tokens / 1.3))
    overlap_words = int(overlap_tokens / 1.3)

    chunks = []
    chunk_index = 0

    # Group identified elements by page.
    elements_by_page = {}

    for element in extraction_result.elements:
        elements_by_page.setdefault(
            element.page_number, []
        ).append(element)

    for page_number in sorted(elements_by_page):

        page_elements = sorted(
            elements_by_page[page_number],
            key=lambda element: element.element_index,
        )

        # Each word retains the element from which it originated.
        current_words: list[tuple[str, str]] = []

        def save_chunk() -> None:
            nonlocal chunk_index

            chunk = _create_chunk(
                words_with_sources=current_words,
                document_id=document_id,
                chunk_index=chunk_index,
                page_number=page_number,
            )

            if chunk is not None:
                chunks.append(chunk)
                chunk_index += 1

        def retain_overlap() -> list[tuple[str, str]]:
            if overlap_words <= 0:
                return []

            return current_words[-overlap_words:]

        for element in page_elements:

            if not element.content_text.strip():
                continue

            element_words = element.content_text.split()

            if not element_words:
                continue

            # Prefer keeping an element together when it fits
            # within one chunk.
            if (
                current_words
                and len(current_words) + len(element_words)
                > words_per_chunk
                and len(element_words) <= words_per_chunk
            ):
                save_chunk()
                current_words = retain_overlap()

            # Split long elements when necessary.
            while element_words:

                available_space = (
                    words_per_chunk - len(current_words)
                )

                if available_space <= 0:
                    save_chunk()
                    current_words = retain_overlap()

                    available_space = (
                        words_per_chunk - len(current_words)
                    )

                words_to_add = element_words[:available_space]

                current_words.extend(
                    (word, element.element_id)
                    for word in words_to_add
                )

                element_words = element_words[available_space:]

                if element_words:
                    save_chunk()
                    current_words = retain_overlap()

        # Save the remaining content on this page.
        save_chunk()

    return chunks
