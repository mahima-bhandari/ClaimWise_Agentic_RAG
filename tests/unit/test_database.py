import pytest
import sqlite3

from claimwise.storage.database import (
    get_connection,
    initialize_database,
)


def test_database_initialization(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    initialize_database(database_path)

    assert database_path.exists()

    connection = get_connection(database_path)

    try:
        result = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name = 'documents'
            """
        ).fetchone()

        assert result is not None

    finally:
        connection.close()


def test_documents_table_has_expected_columns(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    initialize_database(database_path)

    connection = get_connection(database_path)

    try:
        columns = connection.execute(
            "PRAGMA table_info(documents)"
        ).fetchall()

        column_names = {
            column["name"]
            for column in columns
        }

        expected_columns = {
            "document_id",
            "content_hash",
            "file_name",
            "file_size_bytes",
            "file_extension",
            "uploaded_at",
            "source_type",
            "title",
            "author",
            "total_pages",
            "policy_group_id",
            "version_label",
        }

        assert expected_columns.issubset(column_names)

    finally:
        connection.close()


def test_database_initialization_is_idempotent(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    initialize_database(database_path)
    initialize_database(database_path)

    connection = get_connection(database_path)

    try:
        result = connection.execute(
            """
            SELECT COUNT(*)
            FROM sqlite_master
            WHERE type = 'table'
            AND name = 'documents'
            """
        ).fetchone()

        assert result[0] == 1

    finally:
        connection.close()


def test_invalid_source_type_is_rejected(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    initialize_database(database_path)

    connection = get_connection(database_path)

    try:
        with pytest.raises(sqlite3.IntegrityError):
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
                    "test-id",
                    "a" * 64,
                    "policy.pdf",
                    1000,
                    ".pdf",
                    "2026-11-15T12:00:00+00:00",
                    "invalid_source",
                    10,
                ),
            )

    finally:
        connection.close()


def test_document_elements_table_has_expected_columns(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    initialize_database(database_path)

    connection = get_connection(database_path)

    try:
        columns = connection.execute(
            "PRAGMA table_info(document_elements)"
        ).fetchall()

        column_names = {column["name"] for column in columns}

        expected_columns = {
            "element_id",
            "document_id",
            "page_number",
            "element_index",
            "element_type",
            "content_text",
            "structured_data_json",
            "storage_path",
            "bounding_box_json",
            "section_title",
            "metadata_json",
        }

        assert expected_columns.issubset(column_names)

    finally:
        connection.close()


def test_document_chunk_elements_table_has_expected_columns(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    initialize_database(database_path)

    connection = get_connection(database_path)

    try:
        columns = connection.execute(
            "PRAGMA table_info(document_chunk_elements)"
        ).fetchall()

        column_names = {column["name"] for column in columns}

        expected_columns = {
            "chunk_id",
            "element_id",
            "relationship_type",
        }

        assert expected_columns == column_names

    finally:
        connection.close()


def test_new_tables_are_created_idempotently(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    initialize_database(database_path)
    initialize_database(database_path)

    connection = get_connection(database_path)

    try:
        tables = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()

        table_names = {row["name"] for row in tables}

        assert "document_elements" in table_names
        assert "document_chunk_elements" in table_names

    finally:
        connection.close()


def test_document_deletion_cascades_to_elements_and_mappings(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

    initialize_database(database_path)

    connection = get_connection(database_path)

    try:
        # Create a document.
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
                "doc-001",
                "a" * 64,
                "policy.pdf",
                1000,
                ".pdf",
                "2026-12-05T12:00:00+00:00",
                "user_upload",
                10,
            ),
        )

        # Create a retrieval chunk.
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
                "chunk-001",
                "doc-001",
                0,
                "Room rent eligibility information.",
                2,
                10,
            ),
        )

        # Create a table element.
        connection.execute(
            """
            INSERT INTO document_elements (
                element_id,
                document_id,
                page_number,
                element_index,
                element_type,
                content_text,
                structured_data_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "element-001",
                "doc-001",
                2,
                0,
                "table",
                "Room rent eligibility",
                '{"headers": ["Room", "Limit"], "rows": []}',
            ),
        )

        # Connect the chunk to its source table.
        connection.execute(
            """
            INSERT INTO document_chunk_elements (
                chunk_id,
                element_id,
                relationship_type
            )
            VALUES (?, ?, ?)
            """,
            (
                "chunk-001",
                "element-001",
                "derived_from",
            ),
        )

        connection.commit()

        # Delete the parent document.
        connection.execute(
            """
            DELETE FROM documents
            WHERE document_id = ?
            """,
            ("doc-001",),
        )

        connection.commit()

        # All dependent records should be removed.
        chunk_count = connection.execute(
            "SELECT COUNT(*) FROM document_chunks"
        ).fetchone()[0]

        element_count = connection.execute(
            "SELECT COUNT(*) FROM document_elements"
        ).fetchone()[0]

        mapping_count = connection.execute(
            "SELECT COUNT(*) FROM document_chunk_elements"
        ).fetchone()[0]

        assert chunk_count == 0
        assert element_count == 0
        assert mapping_count == 0

    finally:
        connection.close()


def test_document_elements_reject_invalid_element_type(tmp_path):
    database_path = tmp_path / "test_claimwise.db"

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
                "doc-001",
                "a" * 64,
                "policy.pdf",
                1000,
                ".pdf",
                "2026-12-05T12:00:00+00:00",
                "user_upload",
                10,
            ),
        )

        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO document_elements (
                    element_id,
                    document_id,
                    page_number,
                    element_index,
                    element_type
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "element-001",
                    "doc-001",
                    1,
                    0,
                    "audio",
                ),
            )

    finally:
        connection.close()


def test_old_database_receives_new_tables_and_missing_columns(tmp_path):
    database_path = tmp_path / "legacy_claimwise.db"

    # Simulate a database created before the newer columns existed.
    connection = sqlite3.connect(str(database_path))

    try:
        connection.execute(
            """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                file_name TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                file_extension TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                source_type TEXT NOT NULL,
                title TEXT,
                author TEXT,
                total_pages INTEGER NOT NULL,
                policy_group_id TEXT,
                version_label TEXT,
                UNIQUE (content_hash, source_type)
            )
            """
        )
        connection.commit()

    finally:
        connection.close()

    # Initialize should migrate the old database.
    initialize_database(database_path)

    connection = get_connection(database_path)

    try:
        document_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(documents)"
            ).fetchall()
        }

        assert "storage_path" in document_columns
        assert "ingestion_status" in document_columns
        assert "error_message" in document_columns
        assert "chunk_count" in document_columns

        tables = {
            row["name"]
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                """
            ).fetchall()
        }

        assert "document_elements" in tables
        assert "document_chunk_elements" in tables

    finally:
        connection.close()
