import sqlite3
import pytest

from claimwise.storage.database import initialize_database
from claimwise.storage.element_repository import (
    DocumentElement,
    delete_elements_for_document,
    get_element_by_id,
    get_elements_by_document,
    save_elements,
)


def create_document(database_path, document_id="doc-001"):
    """Create a parent document required by the foreign key."""

    initialize_database(database_path)

    from claimwise.storage.database import get_connection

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


def test_save_and_retrieve_document_elements(tmp_path):
    database_path = tmp_path / "test_claimwise.db"
    create_document(database_path)

    elements = [
        DocumentElement(
            element_id="element-text-001",
            document_id="doc-001",
            page_number=1,
            element_index=0,
            element_type="text",
            content_text="This policy covers hospitalization.",
        ),
        DocumentElement(
            element_id="element-table-001",
            document_id="doc-001",
            page_number=2,
            element_index=0,
            element_type="table",
            content_text="Room rent eligibility",
            structured_data={
                "headers": ["Room", "Daily limit"],
                "rows": [
                    ["General ward", "₹3,000"],
                    ["Private room", "₹5,000"],
                ],
            },
        ),
        DocumentElement(
            element_id="element-image-001",
            document_id="doc-001",
            page_number=3,
            element_index=0,
            element_type="image",
            content_text="Hospitalization process diagram",
            storage_path="data/extracted/diagram-001.png",
            metadata={
                "extraction_method": "pymupdf",
                "image_format": "png",
            },
        ),
    ]

    saved_count = save_elements(
        "doc-001",
        elements,
        database_path,
    )

    assert saved_count == 3

    retrieved = get_elements_by_document(
        "doc-001",
        database_path,
    )

    assert len(retrieved) == 3

    table = retrieved[1]

    assert table["element_id"] == "element-table-001"
    assert table["element_type"] == "table"
    assert table["structured_data"] == {
        "headers": ["Room", "Daily limit"],
        "rows": [
            ["General ward", "₹3,000"],
            ["Private room", "₹5,000"],
        ],
    }

    image = retrieved[2]

    assert image["storage_path"] == (
        "data/extracted/diagram-001.png"
    )
    assert image["metadata"]["extraction_method"] == "pymupdf"


def test_elements_are_retrieved_in_page_and_element_order(tmp_path):
    database_path = tmp_path / "test_claimwise.db"
    create_document(database_path)

    elements = [
        DocumentElement(
            element_id="element-003",
            document_id="doc-001",
            page_number=2,
            element_index=1,
            element_type="text",
            content_text="Second element on page 2",
        ),
        DocumentElement(
            element_id="element-001",
            document_id="doc-001",
            page_number=1,
            element_index=0,
            element_type="text",
            content_text="First element on page 1",
        ),
        DocumentElement(
            element_id="element-002",
            document_id="doc-001",
            page_number=2,
            element_index=0,
            element_type="table",
            content_text="First element on page 2",
        ),
    ]

    save_elements("doc-001", elements, database_path)

    retrieved = get_elements_by_document(
        "doc-001",
        database_path,
    )

    assert [
        element["element_id"]
        for element in retrieved
    ] == [
        "element-001",
        "element-002",
        "element-003",
    ]


def test_get_element_by_id_returns_element(tmp_path):
    database_path = tmp_path / "test_claimwise.db"
    create_document(database_path)

    element = DocumentElement(
        element_id="element-001",
        document_id="doc-001",
        page_number=1,
        element_index=0,
        element_type="text",
        content_text="Waiting period is 30 days.",
        metadata={"confidence": 0.98},
    )

    save_elements("doc-001", [element], database_path)

    retrieved = get_element_by_id(
        "element-001",
        database_path,
    )

    assert retrieved is not None
    assert retrieved["content_text"] == (
        "Waiting period is 30 days."
    )
    assert retrieved["metadata"] == {"confidence": 0.98}


def test_get_element_by_id_returns_none_for_missing_element(tmp_path):
    database_path = tmp_path / "test_claimwise.db"
    initialize_database(database_path)

    result = get_element_by_id(
        "missing-element",
        database_path,
    )

    assert result is None


def test_save_elements_rejects_missing_document(tmp_path):
    database_path = tmp_path / "test_claimwise.db"
    initialize_database(database_path)

    element = DocumentElement(
        element_id="element-001",
        document_id="missing-document",
        page_number=1,
        element_index=0,
        element_type="text",
        content_text="Some text",
    )

    with pytest.raises(ValueError, match="Document not found"):
        save_elements(
            "missing-document",
            [element],
            database_path,
        )


def test_save_elements_rejects_mismatched_document_id(tmp_path):
    database_path = tmp_path / "test_claimwise.db"
    create_document(database_path)

    element = DocumentElement(
        element_id="element-001",
        document_id="doc-002",
        page_number=1,
        element_index=0,
        element_type="text",
        content_text="Some text",
    )

    with pytest.raises(ValueError, match="must belong"):
        save_elements(
            "doc-001",
            [element],
            database_path,
        )


def test_failed_batch_does_not_save_partial_elements(tmp_path):
    database_path = tmp_path / "test_claimwise.db"
    create_document(database_path)

    elements = [
        DocumentElement(
            element_id="element-001",
            document_id="doc-001",
            page_number=1,
            element_index=0,
            element_type="text",
            content_text="Valid element",
        ),
        DocumentElement(
            element_id="element-001",
            document_id="doc-001",
            page_number=2,
            element_index=0,
            element_type="text",
            content_text="Duplicate element ID",
        ),
    ]

    with pytest.raises(sqlite3.IntegrityError):
        save_elements(
            "doc-001",
            elements,
            database_path,
        )

    retrieved = get_elements_by_document(
        "doc-001",
        database_path,
    )

    assert retrieved == []


def test_save_elements_rejects_invalid_json_data(tmp_path):
    database_path = tmp_path / "test_claimwise.db"
    create_document(database_path)

    element = DocumentElement(
        element_id="element-001",
        document_id="doc-001",
        page_number=1,
        element_index=0,
        element_type="table",
        structured_data={"invalid": object()},
    )

    with pytest.raises(
        ValueError,
        match="JSON serializable",
    ):
        save_elements(
            "doc-001",
            [element],
            database_path,
        )


def test_save_elements_rejects_invalid_page_number(tmp_path):
    database_path = tmp_path / "test_claimwise.db"
    create_document(database_path)

    element = DocumentElement(
        element_id="element-001",
        document_id="doc-001",
        page_number=0,
        element_index=0,
        element_type="text",
        content_text="Invalid page",
    )

    with pytest.raises(
        ValueError,
        match="page number",
    ):
        save_elements(
            "doc-001",
            [element],
            database_path,
        )


def test_delete_elements_for_document(tmp_path):
    database_path = tmp_path / "test_claimwise.db"
    create_document(database_path)

    elements = [
        DocumentElement(
            element_id="element-001",
            document_id="doc-001",
            page_number=1,
            element_index=0,
            element_type="text",
            content_text="First element",
        ),
        DocumentElement(
            element_id="element-002",
            document_id="doc-001",
            page_number=1,
            element_index=1,
            element_type="table",
            content_text="Second element",
        ),
    ]

    save_elements("doc-001", elements, database_path)

    deleted_count = delete_elements_for_document(
        "doc-001",
        database_path,
    )

    assert deleted_count == 2

    retrieved = get_elements_by_document(
        "doc-001",
        database_path,
    )

    assert retrieved == []


def test_save_empty_element_list_returns_zero(tmp_path):
    database_path = tmp_path / "test_claimwise.db"
    create_document(database_path)

    saved_count = save_elements(
        "doc-001",
        [],
        database_path,
    )

    assert saved_count == 0
