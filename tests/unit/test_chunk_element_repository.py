
import sqlite3

import pytest

from claimwise.storage.database import (
    get_connection,
    initialize_database,
)
from claimwise.storage.element_repository import (
    DocumentElement,
    save_elements,
)
from claimwise.storage.chunk_element_repository import (
    ChunkElementMapping,
    get_chunks_for_element,
    get_elements_for_chunk,
    save_chunk_element_mappings,
)


def create_document(database_path, document_id="doc-001"):
    """Create a parent document required by foreign keys."""

    initialize_database(database_path)

    connection = get_connection(database_path)

    try:
        connection.execute(
            """
            INSERT INTO documents (
                document_id,
                content_hash,
                file_name,
                file_size_bytes,
                file_extension,
                uploaded_at,
                source_type,
                total_pages
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                "a" * 64,
                "policy.pdf",
                1000,
                ".pdf",
                "2026-12-06T12:00:00+00:00",
                "user_upload",
                10,
            ),
        )
        connection.commit()

    finally:
        connection.close()



def create_chunk(
    database_path,
    chunk_id,
    document_id="doc-001",
    chunk_index=0,
):
    """Insert a test retrieval chunk."""

    connection = get_connection(database_path)

    try:
        connection.execute(
            """
            INSERT INTO document_chunks (
                chunk_id,
                document_id,
                chunk_index,
                text,
                page_number,
                estimated_tokens
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                chunk_id,
                document_id,
                chunk_index,
                "Sample insurance policy text.",
                1,
                10,
            ),
        )
        connection.commit()

    finally:
        connection.close()



def create_element(database_path, element_id, document_id="doc-001"):
    """Create a test source element."""

    element = DocumentElement(
        element_id=element_id,
        document_id=document_id,
        page_number=1,
        element_index=0,
        element_type="text",
        content_text="Sample source element.",
    )

    save_elements(
        document_id,
        [element],
        database_path,
    )


def test_save_and_retrieve_chunk_element_mapping(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    create_document(database_path)
    create_chunk(database_path, "chunk-001")
    create_element(database_path, "element-001")

    mappings = [
        ChunkElementMapping(
            chunk_id="chunk-001",
            element_id="element-001",
        )
    ]

    saved_count = save_chunk_element_mappings(
        mappings,
        database_path,
    )

    assert saved_count == 1

    results = get_elements_for_chunk(
        "chunk-001",
        database_path,
    )

    assert results == [
        {
            "element_id": "element-001",
            "relationship_type": "derived_from",
        }
    ]


def test_get_chunks_for_element(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    create_document(database_path)

    create_chunk(database_path, "chunk-001", chunk_index=0)
    create_chunk(database_path, "chunk-002", chunk_index=1)

    create_element(database_path, "element-001")

    mappings = [
        ChunkElementMapping(
            chunk_id="chunk-001",
            element_id="element-001",
        ),
        ChunkElementMapping(
            chunk_id="chunk-002",
            element_id="element-001",
            relationship_type="references",
        ),
    ]

    save_chunk_element_mappings(mappings, database_path)

    results = get_chunks_for_element(
        "element-001",
        database_path,
    )

    assert results == [
        {
            "chunk_id": "chunk-001",
            "relationship_type": "derived_from",
        },
        {
            "chunk_id": "chunk-002",
            "relationship_type": "references",
        },
    ]


def test_mapping_supports_references_relationship(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    create_document(database_path)
    create_chunk(database_path, "chunk-001")
    create_element(database_path, "element-001")

    saved_count = save_chunk_element_mappings(
        [
            ChunkElementMapping(
                chunk_id="chunk-001",
                element_id="element-001",
                relationship_type="references",
            )
        ],
        database_path,
    )

    assert saved_count == 1

    results = get_elements_for_chunk(
        "chunk-001",
        database_path,
    )

    assert results[0]["relationship_type"] == "references"


def test_save_mapping_rejects_missing_chunk(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    create_document(database_path)
    create_element(database_path, "element-001")

    mapping = ChunkElementMapping(
        chunk_id="missing-chunk",
        element_id="element-001",
    )

    with pytest.raises(ValueError, match="Chunk not found"):
        save_chunk_element_mappings(
            [mapping],
            database_path,
        )


def test_save_mapping_rejects_missing_element(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    create_document(database_path)
    create_chunk(database_path, "chunk-001")

    mapping = ChunkElementMapping(
        chunk_id="chunk-001",
        element_id="missing-element",
    )

    with pytest.raises(ValueError, match="Element not found"):
        save_chunk_element_mappings(
            [mapping],
            database_path,
        )


def test_save_mapping_rejects_different_parent_documents(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    create_document(database_path)

    create_chunk(database_path, "chunk-001")
    create_element(database_path, "element-001")

    # Create a second parent document.
    connection = get_connection(database_path)

    try:
        connection.execute(
            """
            INSERT INTO documents (
                document_id,
                content_hash,
                file_name,
                file_size_bytes,
                file_extension,
                uploaded_at,
                source_type,
                total_pages
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "doc-002",
                "b" * 64,
                "another-policy.pdf",
                2000,
                ".pdf",
                "2026-12-06T12:00:00+00:00",
                "user_upload",
                5,
            ),
        )
        connection.commit()

    finally:
        connection.close()

    create_chunk(
        database_path,
        "chunk-002",
        document_id="doc-002",
    )

    mapping = ChunkElementMapping(
        chunk_id="chunk-002",
        element_id="element-001",
    )

    with pytest.raises(
        ValueError,
        match="same document",
    ):
        save_chunk_element_mappings(
            [mapping],
            database_path,
        )


def test_invalid_relationship_type_is_rejected(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    create_document(database_path)
    create_chunk(database_path, "chunk-001")
    create_element(database_path, "element-001")

    mapping = ChunkElementMapping(
        chunk_id="chunk-001",
        element_id="element-001",
        relationship_type="invalid_type",
    )

    with pytest.raises(sqlite3.IntegrityError):
        save_chunk_element_mappings(
            [mapping],
            database_path,
        )

    assert get_elements_for_chunk(
        "chunk-001",
        database_path,
    ) == []


def test_duplicate_mapping_does_not_save_partial_batch(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    create_document(database_path)

    create_chunk(database_path, "chunk-001", chunk_index=0)
    create_chunk(database_path, "chunk-002", chunk_index=1)

    create_element(database_path, "element-001")

    mappings = [
        ChunkElementMapping(
            chunk_id="chunk-001",
            element_id="element-001",
        ),
        ChunkElementMapping(
            chunk_id="chunk-001",
            element_id="element-001",
        ),
        ChunkElementMapping(
            chunk_id="chunk-002",
            element_id="element-001",
        ),
    ]

    with pytest.raises(sqlite3.IntegrityError):
        save_chunk_element_mappings(
            mappings,
            database_path,
        )

    assert get_chunks_for_element(
        "element-001",
        database_path,
    ) == []


def test_save_empty_mapping_list_returns_zero(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    initialize_database(database_path)

    saved_count = save_chunk_element_mappings(
        [],
        database_path,
    )

    assert saved_count == 0


def test_retrieval_returns_empty_list_for_unmapped_chunk(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    initialize_database(database_path)

    assert get_elements_for_chunk(
        "chunk-001",
        database_path,
    ) == []


def test_retrieval_returns_empty_list_for_unmapped_element(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    initialize_database(database_path)

    assert get_chunks_for_element(
        "element-001",
        database_path,
    ) == []
