
import pymupdf
import pytest

from claimwise.ingestion.metadata import create_document_metadata
from claimwise.ingestion.pdf_loader import extract_pdf
from claimwise.storage.database import (
    initialize_database,
    get_connection,
)
from claimwise.storage.repository import (
    DuplicateDocumentError,
    save_document,
    get_document_by_id,
    get_document_by_hash,
    list_documents,
    update_ingestion_status,
    delete_document,
    begin_document_deletion,
    get_pending_deletions,
    record_deletion_failure,
    complete_pending_deletion,
)


def create_test_metadata(tmp_path):
    """Create a test PDF and its metadata."""

    pdf_path = tmp_path / "policy.pdf"

    document = pymupdf.open()
    page = document.new_page()

    page.insert_text(
        (50, 50),
        "ClaimWise Health Insurance Policy Test",
    )

    document.save(str(pdf_path))
    document.close()

    extraction_result = extract_pdf(
        pdf_path,
        enable_ocr=False,
    )

    metadata = create_document_metadata(
        extraction_result
    )

    return metadata, pdf_path


def test_save_and_retrieve_document(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    metadata, pdf_path = create_test_metadata(tmp_path)

    document_id = save_document(
        metadata,
        pdf_path,
        database_path,
    )

    result = get_document_by_id(
        document_id,
        database_path,
    )

    assert result is not None
    assert result["document_id"] == document_id
    assert result["file_name"] == "policy.pdf"
    assert result["storage_path"] == str(pdf_path.resolve())
    assert result["ingestion_status"] == "pending"


def test_duplicate_document_is_rejected(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    metadata, pdf_path = create_test_metadata(tmp_path)

    save_document(
        metadata,
        pdf_path,
        database_path,
    )

    with pytest.raises(DuplicateDocumentError):
        save_document(
            metadata,
            pdf_path,
            database_path,
        )


def test_get_document_by_hash(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    metadata, pdf_path = create_test_metadata(tmp_path)

    save_document(
        metadata,
        pdf_path,
        database_path,
    )

    result = get_document_by_hash(
        metadata.content_hash,
        metadata.source_type,
        database_path,
    )

    assert result is not None
    assert result["document_id"] == metadata.document_id


def test_list_documents(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    metadata, pdf_path = create_test_metadata(tmp_path)

    save_document(
        metadata,
        pdf_path,
        database_path,
    )

    results = list_documents(
        database_path=database_path,
    )

    assert len(results) == 1
    assert results[0]["document_id"] == metadata.document_id


def test_update_ingestion_status(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    metadata, pdf_path = create_test_metadata(tmp_path)

    save_document(
        metadata,
        pdf_path,
        database_path,
    )

    updated = update_ingestion_status(
        document_id=metadata.document_id,
        status="completed",
        chunk_count=12,
        database_path=database_path,
    )

    result = get_document_by_id(
        metadata.document_id,
        database_path,
    )

    assert updated is True
    assert result["ingestion_status"] == "completed"
    assert result["chunk_count"] == 12


def test_invalid_ingestion_status_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        update_ingestion_status(
            document_id="unknown",
            status="invalid",
            database_path=tmp_path / "test.db",
        )


def test_delete_document(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    metadata, pdf_path = create_test_metadata(tmp_path)

    save_document(
        metadata,
        pdf_path,
        database_path,
    )

    deleted = delete_document(
        metadata.document_id,
        database_path,
    )

    result = get_document_by_id(
        metadata.document_id,
        database_path,
    )

    assert deleted is True
    assert result is None
    # The repository must not delete the original PDF.
    assert pdf_path.exists()


def test_begin_document_deletion_success(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    metadata, pdf_path = create_test_metadata(tmp_path)

    save_document(metadata, pdf_path, database_path)

    result = begin_document_deletion(
        metadata.document_id,
        database_path,
    )

    assert result == {
        "document_id": metadata.document_id,
        "storage_path": str(pdf_path.resolve()),
    }

    connection = get_connection(database_path)

    try:
        document = connection.execute(
            "SELECT * FROM documents WHERE document_id = ?",
            (metadata.document_id,),
        ).fetchone()

        pending = connection.execute(
            "SELECT * FROM pending_deletions WHERE document_id = ?",
            (metadata.document_id,),
        ).fetchone()

        assert document is None
        assert pending is not None
        assert pending["storage_path"] == str(pdf_path.resolve())
        assert pending["attempts"] == 0
        assert pending["last_error"] is None

        # Repository deletion must not remove the original PDF.
        assert pdf_path.exists()

    finally:
        connection.close()


def test_begin_document_deletion_nonexistent_document(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    result = begin_document_deletion(
        "nonexistent-document",
        database_path,
    )

    assert result is None

    connection = get_connection(database_path)

    try:
        count = connection.execute(
            "SELECT COUNT(*) FROM pending_deletions"
        ).fetchone()[0]

        assert count == 0

    finally:
        connection.close()


def test_begin_document_deletion_rolls_back_on_failure(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    metadata, pdf_path = create_test_metadata(tmp_path)

    save_document(metadata, pdf_path, database_path)

    connection = get_connection(database_path)

    try:
        # Simulate a database failure during document deletion.
        connection.execute(
            f"""
            CREATE TRIGGER prevent_document_deletion
            BEFORE DELETE ON documents
            BEGIN
                SELECT RAISE(ABORT, 'Simulated deletion failure');
            END;
            """
        )
        connection.commit()

    finally:
        connection.close()

    with pytest.raises(Exception, match="Simulated deletion failure"):
        begin_document_deletion(
            metadata.document_id,
            database_path,
        )

    connection = get_connection(database_path)

    try:
        document = connection.execute(
            "SELECT * FROM documents WHERE document_id = ?",
            (metadata.document_id,),
        ).fetchone()

        pending = connection.execute(
            "SELECT * FROM pending_deletions WHERE document_id = ?",
            (metadata.document_id,),
        ).fetchone()

        assert document is not None
        assert pending is None

    finally:
        connection.close()


def test_get_pending_deletions(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    metadata, pdf_path = create_test_metadata(tmp_path)

    save_document(metadata, pdf_path, database_path)

    begin_document_deletion(
        metadata.document_id,
        database_path,
    )

    results = get_pending_deletions(database_path)

    assert len(results) == 1
    assert results[0]["document_id"] == metadata.document_id
    assert results[0]["storage_path"] == str(pdf_path.resolve())
    assert results[0]["attempts"] == 0


def test_record_deletion_failure(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    metadata, pdf_path = create_test_metadata(tmp_path)

    save_document(metadata, pdf_path, database_path)

    begin_document_deletion(
        metadata.document_id,
        database_path,
    )

    first_result = record_deletion_failure(
        metadata.document_id,
        "Qdrant unavailable",
        database_path,
    )

    second_result = record_deletion_failure(
        metadata.document_id,
        "PDF permission denied",
        database_path,
    )

    assert first_result is True
    assert second_result is True

    results = get_pending_deletions(database_path)

    assert len(results) == 1
    assert results[0]["attempts"] == 2
    assert results[0]["last_error"] == "PDF permission denied"
    assert results[0]["updated_at"] >= results[0]["created_at"]


def test_record_deletion_failure_rejects_empty_error(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    with pytest.raises(ValueError):
        record_deletion_failure(
            "doc-123",
            "",
            database_path,
        )


def test_complete_pending_deletion(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    metadata, pdf_path = create_test_metadata(tmp_path)

    save_document(metadata, pdf_path, database_path)

    begin_document_deletion(
        metadata.document_id,
        database_path,
    )

    completed = complete_pending_deletion(
        metadata.document_id,
        database_path,
    )

    assert completed is True
    assert get_pending_deletions(database_path) == []

    # Completing the queue entry must not affect the PDF.
    assert pdf_path.exists()


def test_complete_nonexistent_pending_deletion(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    completed = complete_pending_deletion(
        "nonexistent-document",
        database_path,
    )

    assert completed is False
