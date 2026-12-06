
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from claimwise.storage.database import get_connection


@dataclass
class DocumentElement:
    """Represents one extracted element from a source document."""

    element_id: str
    document_id: str
    page_number: int
    element_index: int
    element_type: str

    content_text: str | None = None
    structured_data: dict | list | None = None
    storage_path: str | None = None
    bounding_box: dict | list | None = None
    section_title: str | None = None
    metadata: dict | list | None = None


def _serialize_json(value: Any) -> str | None:
    """Serialize optional structured data into JSON."""

    if value is None:
        return None

    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Element structured data must be JSON serializable."
        ) from error


def _deserialize_element(row: Any) -> dict:
    """Convert a database row into a Python dictionary."""

    element = dict(row)

    json_fields = {
        "structured_data_json": "structured_data",
        "bounding_box_json": "bounding_box",
        "metadata_json": "metadata",
    }

    for database_field, output_field in json_fields.items():
        raw_value = element.pop(database_field)

        try:
            element[output_field] = (
                json.loads(raw_value)
                if raw_value is not None
                else None
            )
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON stored in {database_field} "
                f"for element {element['element_id']}."
            ) from error

    return element


def save_elements(
    document_id: str,
    elements: list[DocumentElement],
    database_path: str | Path | None = None,
) -> int:
    """
    Save all extracted elements belonging to a document.

    Returns the number of elements saved.
    """

    if not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    connection = get_connection(database_path)

    try:
        # Step 1: Verify that the parent document exists.
        document = connection.execute(
            """
            SELECT document_id
            FROM documents
            WHERE document_id = ?
            """,
            (document_id,),
        ).fetchone()

        if document is None:
            raise ValueError(
                f"Document not found: {document_id}"
            )

        # Step 2: Verify element ownership.
        if any(
            element.document_id != document_id
            for element in elements
        ):
            raise ValueError(
                "All elements must belong to the supplied document ID."
            )

        # Step 3: Handle an empty element list.
        if not elements:
            return 0

        # Step 4: Prepare element records.
        records = []

        for element in elements:
            if not element.element_id.strip():
                raise ValueError("Element ID cannot be empty.")

            if element.page_number < 1:
                raise ValueError(
                    "Element page number must be at least 1."
                )

            if element.element_index < 0:
                raise ValueError(
                    "Element index cannot be negative."
                )

            records.append(
                (
                    element.element_id,
                    element.document_id,
                    element.page_number,
                    element.element_index,
                    element.element_type,
                    element.content_text,
                    _serialize_json(element.structured_data),
                    element.storage_path,
                    _serialize_json(element.bounding_box),
                    element.section_title,
                    _serialize_json(element.metadata),
                )
            )

        # Step 5: Insert all elements.
        connection.executemany(
            """
            INSERT INTO document_elements (
                element_id,
                document_id,
                page_number,
                element_index,
                element_type,
                content_text,
                structured_data_json,
                storage_path,
                bounding_box_json,
                section_title,
                metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )

        # Step 6: Commit the complete batch.
        connection.commit()

        return len(elements)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def get_elements_by_document(
    document_id: str,
    database_path: str | Path | None = None,
) -> list[dict]:
    """Retrieve a document's elements in their original page order."""

    connection = get_connection(database_path)

    try:
        results = connection.execute(
            """
            SELECT *
            FROM document_elements
            WHERE document_id = ?
            ORDER BY page_number ASC, element_index ASC
            """,
            (document_id,),
        ).fetchall()

        return [
            _deserialize_element(row)
            for row in results
        ]

    finally:
        connection.close()


def get_element_by_id(
    element_id: str,
    database_path: str | Path | None = None,
) -> dict | None:
    """Retrieve one document element using its unique ID."""

    connection = get_connection(database_path)

    try:
        result = connection.execute(
            """
            SELECT *
            FROM document_elements
            WHERE element_id = ?
            """,
            (element_id,),
        ).fetchone()

        return _deserialize_element(result) if result else None

    finally:
        connection.close()


def delete_elements_for_document(
    document_id: str,
    database_path: str | Path | None = None,
) -> int:
    """Delete all extracted elements belonging to a document."""

    connection = get_connection(database_path)

    try:
        cursor = connection.execute(
            """
            DELETE FROM document_elements
            WHERE document_id = ?
            """,
            (document_id,),
        )

        connection.commit()

        return cursor.rowcount

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()
