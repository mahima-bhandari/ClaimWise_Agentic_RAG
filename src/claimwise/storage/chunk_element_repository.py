
from dataclasses import dataclass
from pathlib import Path

from claimwise.storage.database import get_connection


@dataclass
class ChunkElementMapping:
    """Represents a relationship between a chunk and source element."""

    chunk_id: str
    element_id: str
    relationship_type: str = "derived_from"


def save_chunk_element_mappings(
    mappings: list[ChunkElementMapping],
    database_path: str | Path | None = None,
) -> int:
    """
    Save relationships between retrieval chunks and source elements.

    All chunks and elements in a mapping must belong to the same
    parent document.

    Returns the number of mappings saved.
    """

    if not mappings:
        return 0

    connection = get_connection(database_path)

    try:
        records = []

        for mapping in mappings:
            if not mapping.chunk_id.strip():
                raise ValueError("Chunk ID cannot be empty.")

            if not mapping.element_id.strip():
                raise ValueError("Element ID cannot be empty.")

            result = connection.execute(
                """
                SELECT
                    c.document_id AS chunk_document_id,
                    e.document_id AS element_document_id
                FROM document_chunks AS c
                LEFT JOIN document_elements AS e
                    ON e.element_id = ?
                WHERE c.chunk_id = ?
                """,
                (
                    mapping.element_id,
                    mapping.chunk_id,
                ),
            ).fetchone()

            if result is None:
                raise ValueError(
                    f"Chunk not found: {mapping.chunk_id}"
                )

            if result["element_document_id"] is None:
                raise ValueError(
                    f"Element not found: {mapping.element_id}"
                )

            if (
                result["chunk_document_id"]
                != result["element_document_id"]
            ):
                raise ValueError(
                    "Chunk and element must belong to the same document."
                )

            records.append(
                (
                    mapping.chunk_id,
                    mapping.element_id,
                    mapping.relationship_type,
                )
            )

        connection.executemany(
            """
            INSERT INTO document_chunk_elements (
                chunk_id,
                element_id,
                relationship_type
            )
            VALUES (?, ?, ?)
            """,
            records,
        )

        connection.commit()

        return len(records)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def get_elements_for_chunk(
    chunk_id: str,
    database_path: str | Path | None = None,
) -> list[dict]:
    """Retrieve all source-element relationships for a chunk."""

    connection = get_connection(database_path)

    try:
        results = connection.execute(
            """
            SELECT
                element_id,
                relationship_type
            FROM document_chunk_elements
            WHERE chunk_id = ?
            ORDER BY element_id
            """,
            (chunk_id,),
        ).fetchall()

        return [
            dict(row)
            for row in results
        ]

    finally:
        connection.close()


def get_chunks_for_element(
    element_id: str,
    database_path: str | Path | None = None,
) -> list[dict]:
    """Retrieve all chunk relationships associated with an element."""

    connection = get_connection(database_path)

    try:
        results = connection.execute(
            """
            SELECT
                chunk_id,
                relationship_type
            FROM document_chunk_elements
            WHERE element_id = ?
            ORDER BY chunk_id
            """,
            (element_id,),
        ).fetchall()

        return [
            dict(row)
            for row in results
        ]

    finally:
        connection.close()
