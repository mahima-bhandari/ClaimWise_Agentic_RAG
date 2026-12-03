
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from claimwise.ingestion.ingestion_service import (
    IngestionService,
    IngestionResult,
)
from claimwise.ingestion.metadata import DocumentMetadata
from claimwise.ingestion.pdf_loader import PDFExtractionResult
from claimwise.chunking.text_chunker import TextChunk


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a temporary PDF placeholder for mocked tests."""
    pdf_path = tmp_path / "policy.pdf"
    pdf_path.write_bytes(b"fake pdf content")
    return pdf_path


@pytest.fixture
def sample_extraction():
    return PDFExtractionResult(
        file_path="policy.pdf",
        file_name="policy.pdf",
        total_pages=1,
        pages=[],
        title="Test Policy",
        author="Test Author",
    )


@pytest.fixture
def sample_metadata():
    return DocumentMetadata(
        document_id="doc-123",
        content_hash="abc123",
        file_name="policy.pdf",
        file_size_bytes=100,
        file_extension=".pdf",
        uploaded_at="2026-11-22T10:00:00+00:00",
        source_type="user_upload",
        title="Test Policy",
        author="Test Author",
        total_pages=1,
    )


@pytest.fixture
def sample_chunks():
    return [
        TextChunk(
            chunk_id="chunk-1",
            document_id="doc-123",
            chunk_index=0,
            text="Policy coverage details.",
            page_number=1,
            estimated_tokens=5,
        ),
        TextChunk(
            chunk_id="chunk-2",
            document_id="doc-123",
            chunk_index=1,
            text="Policy exclusion details.",
            page_number=1,
            estimated_tokens=5,
        ),
    ]


@pytest.fixture
def mock_indexing_service():
    service = Mock()
    service.index_chunks.return_value = 2
    return service

@pytest.fixture
def mock_index_manager():
    return Mock()

@pytest.fixture
def ingestion_service(
    tmp_path,
    mock_indexing_service,
    mock_index_manager,
):
    return IngestionService(
        indexing_service=mock_indexing_service,
        upload_dir=tmp_path / "uploads",
        index_manager=mock_index_manager,
    )


@patch("claimwise.ingestion.ingestion_service.update_ingestion_status")
@patch("claimwise.ingestion.ingestion_service.save_chunks")
@patch("claimwise.ingestion.ingestion_service.chunk_document")
@patch("claimwise.ingestion.ingestion_service.save_document")
@patch("claimwise.ingestion.ingestion_service.create_document_metadata")
@patch("claimwise.ingestion.ingestion_service.extract_pdf")

def test_successful_ingestion(
    mock_extract_pdf,
    mock_create_metadata,
    mock_save_document,
    mock_chunk_document,
    mock_save_chunks,
    mock_update_status,
    ingestion_service,
    sample_pdf,
    sample_extraction,
    sample_metadata,
    sample_chunks,
    mock_indexing_service,
    mock_index_manager,
):
    mock_extract_pdf.return_value = sample_extraction
    mock_create_metadata.return_value = sample_metadata
    mock_chunk_document.return_value = sample_chunks
    mock_save_chunks.return_value = 2

    result = ingestion_service.ingest_pdf(sample_pdf)

    assert isinstance(result, IngestionResult)
    assert result.metadata == sample_metadata
    assert result.chunk_count == 2
    assert Path(result.storage_path).exists()

    mock_extract_pdf.assert_called_once_with(sample_pdf)
    mock_save_document.assert_called_once()
    mock_save_chunks.assert_called_once_with(
        document_id="doc-123",
        chunks=sample_chunks,
        database_path=None,
    )
    mock_indexing_service.index_chunks.assert_called_once_with(
        sample_chunks
    )

    assert mock_update_status.call_count == 2
    
    # Verify that BM25 refresh was triggered.
    mock_index_manager.refresh.assert_called_once()

@patch("claimwise.ingestion.ingestion_service.extract_pdf")
def test_pdf_extraction_failure(
    mock_extract_pdf,
    ingestion_service,
    sample_pdf,
):
    mock_extract_pdf.side_effect = ValueError("Invalid PDF")

    with pytest.raises(ValueError, match="Invalid PDF"):
        ingestion_service.ingest_pdf(sample_pdf)

    mock_extract_pdf.assert_called_once()
    assert list(ingestion_service.upload_dir.iterdir()) == []


@patch("claimwise.ingestion.ingestion_service.update_ingestion_status")
@patch("claimwise.ingestion.ingestion_service.save_document")
@patch("claimwise.ingestion.ingestion_service.create_document_metadata")
@patch("claimwise.ingestion.ingestion_service.extract_pdf")
def test_document_save_failure_removes_copied_pdf(
    mock_extract_pdf,
    mock_create_metadata,
    mock_save_document,
    mock_update_status,
    ingestion_service,
    sample_pdf,
    sample_extraction,
    sample_metadata,
    mock_indexing_service,
):
    mock_extract_pdf.return_value = sample_extraction
    mock_create_metadata.return_value = sample_metadata
    mock_save_document.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        ingestion_service.ingest_pdf(sample_pdf)

    assert list(ingestion_service.upload_dir.iterdir()) == []

    mock_indexing_service.index_chunks.assert_not_called()
    mock_update_status.assert_not_called()


@patch("claimwise.ingestion.ingestion_service.update_ingestion_status")
@patch("claimwise.ingestion.ingestion_service.delete_chunks_for_document")
@patch("claimwise.ingestion.ingestion_service.save_chunks")
@patch("claimwise.ingestion.ingestion_service.chunk_document")
@patch("claimwise.ingestion.ingestion_service.save_document")
@patch("claimwise.ingestion.ingestion_service.create_document_metadata")
@patch("claimwise.ingestion.ingestion_service.extract_pdf")
def test_indexing_failure_marks_document_failed(
    mock_extract_pdf,
    mock_create_metadata,
    mock_save_document,
    mock_chunk_document,
    mock_save_chunks,
    mock_delete_chunks,
    mock_update_status,
    ingestion_service,
    sample_pdf,
    sample_extraction,
    sample_metadata,
    sample_chunks,
    mock_indexing_service,
):
    mock_extract_pdf.return_value = sample_extraction
    mock_create_metadata.return_value = sample_metadata
    mock_chunk_document.return_value = sample_chunks
    mock_save_chunks.return_value = 2

    mock_indexing_service.index_chunks.side_effect = RuntimeError(
        "Qdrant unavailable"
    )

    with pytest.raises(RuntimeError, match="Qdrant unavailable"):
        ingestion_service.ingest_pdf(sample_pdf)

    mock_indexing_service.delete_document_vectors.assert_called_once_with(
        "doc-123"
    )
    mock_delete_chunks.assert_called_once_with(
        "doc-123",
        database_path=None,
    )

    failed_call = mock_update_status.call_args_list[-1]

    assert failed_call.kwargs["status"] == "failed"
    assert "Qdrant unavailable" in failed_call.kwargs["error_message"]


@patch("claimwise.ingestion.ingestion_service.update_ingestion_status")
@patch("claimwise.ingestion.ingestion_service.delete_chunks_for_document")
@patch("claimwise.ingestion.ingestion_service.save_chunks")
@patch("claimwise.ingestion.ingestion_service.chunk_document")
@patch("claimwise.ingestion.ingestion_service.save_document")
@patch("claimwise.ingestion.ingestion_service.create_document_metadata")
@patch("claimwise.ingestion.ingestion_service.extract_pdf")
def test_chunk_index_count_mismatch(
    mock_extract_pdf,
    mock_create_metadata,
    mock_save_document,
    mock_chunk_document,
    mock_save_chunks,
    mock_delete_chunks,
    mock_update_status,
    ingestion_service,
    sample_pdf,
    sample_extraction,
    sample_metadata,
    sample_chunks,
    mock_indexing_service,
):
    mock_extract_pdf.return_value = sample_extraction
    mock_create_metadata.return_value = sample_metadata
    mock_chunk_document.return_value = sample_chunks
    mock_save_chunks.return_value = 2
    mock_indexing_service.index_chunks.return_value = 1

    with pytest.raises(RuntimeError, match="does not match"):
        ingestion_service.ingest_pdf(sample_pdf)

    failed_call = mock_update_status.call_args_list[-1]

    assert failed_call.kwargs["status"] == "failed"
    mock_delete_chunks.assert_called_once_with(
        "doc-123",
        database_path=None,
    )


def test_close_delegates_to_indexing_service(ingestion_service):
    ingestion_service.close()

    ingestion_service.indexing_service.close.assert_called_once()

    
def test_delete_nonexistent_document(
    ingestion_service,
    mock_indexing_service,
    mock_index_manager,
):
    with patch(
        "claimwise.ingestion.ingestion_service.get_document_by_id",
        return_value=None,
    ):

        result = ingestion_service.delete_document("missing-doc")

    assert result is False

    mock_indexing_service.delete_document_vectors.assert_not_called()
    mock_index_manager.refresh.assert_not_called()
    
def test_qdrant_cleanup_failure(
    ingestion_service,
    tmp_path,
    mock_indexing_service,
    mock_index_manager,
):
    pdf_path = tmp_path / "stored_policy.pdf"
    pdf_path.write_bytes(b"fake pdf content")

    document = {
        "document_id": "doc-123",
        "storage_path": str(pdf_path),
    }

    mock_indexing_service.delete_document_vectors.side_effect = (
        RuntimeError("Qdrant unavailable")
    )

    with patch(
        "claimwise.ingestion.ingestion_service.get_document_by_id",
        return_value=document,
    ), patch(
        "claimwise.ingestion.ingestion_service.delete_document",
        return_value=True,
    ):

        with pytest.raises(
            RuntimeError,
            match="Qdrant cleanup failed",
        ):
            ingestion_service.delete_document("doc-123")

    # Other cleanup operations should still be attempted.
    mock_index_manager.refresh.assert_called_once()
    assert not pdf_path.exists()
    
def test_bm25_refresh_failure(
    ingestion_service,
    tmp_path,
    mock_indexing_service,
    mock_index_manager,
):
    pdf_path = tmp_path / "stored_policy.pdf"
    pdf_path.write_bytes(b"fake pdf content")

    document = {
        "document_id": "doc-123",
        "storage_path": str(pdf_path),
    }

    mock_index_manager.refresh.side_effect = RuntimeError(
        "BM25 rebuild failed"
    )

    with patch(
        "claimwise.ingestion.ingestion_service.get_document_by_id",
        return_value=document,
    ), patch(
        "claimwise.ingestion.ingestion_service.delete_document",
        return_value=True,
    ):

        with pytest.raises(
            RuntimeError,
            match="BM25 refresh failed",
        ):
            ingestion_service.delete_document("doc-123")

    mock_indexing_service.delete_document_vectors.assert_called_once_with(
        "doc-123"
    )

    assert not pdf_path.exists()
    
    
def test_successful_document_deletion(
    ingestion_service,
    tmp_path,
    mock_indexing_service,
    mock_index_manager,
):
    document_id = "doc-123"

    pdf_path = tmp_path / "stored_policy.pdf"
    pdf_path.write_bytes(b"fake pdf content")

    deletion = {
        "document_id": document_id,
        "storage_path": str(pdf_path),
    }

    with patch(
        "claimwise.ingestion.ingestion_service.begin_document_deletion",
        return_value=deletion,
    ) as mock_begin, patch(
        "claimwise.ingestion.ingestion_service.complete_pending_deletion",
        return_value=True,
    ) as mock_complete:

        result = ingestion_service.delete_document(document_id)

    assert result is True

    mock_begin.assert_called_once_with(
        document_id=document_id,
        database_path=None,
    )

    mock_indexing_service.delete_document_vectors.assert_called_once_with(
        document_id
    )

    mock_index_manager.refresh.assert_called_once()

    mock_complete.assert_called_once_with(
        document_id=document_id,
        database_path=None,
    )

    assert not pdf_path.exists()


def test_delete_nonexistent_document(
    ingestion_service,
    mock_indexing_service,
    mock_index_manager,
):
    with patch(
        "claimwise.ingestion.ingestion_service.begin_document_deletion",
        return_value=None,
    ) as mock_begin:

        result = ingestion_service.delete_document("missing-doc")

    assert result is False

    mock_begin.assert_called_once_with(
        document_id="missing-doc",
        database_path=None,
    )

    mock_indexing_service.delete_document_vectors.assert_not_called()
    mock_index_manager.refresh.assert_not_called()


def test_qdrant_cleanup_failure(
    ingestion_service,
    tmp_path,
    mock_indexing_service,
    mock_index_manager,
):
    document_id = "doc-123"

    pdf_path = tmp_path / "stored_policy.pdf"
    pdf_path.write_bytes(b"fake pdf content")

    deletion = {
        "document_id": document_id,
        "storage_path": str(pdf_path),
    }

    mock_indexing_service.delete_document_vectors.side_effect = (
        RuntimeError("Qdrant unavailable")
    )

    with patch(
        "claimwise.ingestion.ingestion_service.begin_document_deletion",
        return_value=deletion,
    ), patch(
        "claimwise.ingestion.ingestion_service.record_deletion_failure",
        return_value=True,
    ) as mock_record_failure, patch(
        "claimwise.ingestion.ingestion_service.complete_pending_deletion",
    ) as mock_complete:

        with pytest.raises(
            RuntimeError,
            match="Qdrant cleanup failed",
        ):
            ingestion_service.delete_document(document_id)

    # Other cleanup operations should still be attempted.
    mock_index_manager.refresh.assert_called_once()

    # The PDF can still be deleted even if Qdrant cleanup fails.
    assert not pdf_path.exists()

    mock_record_failure.assert_called_once()

    assert "Qdrant cleanup failed" in (
        mock_record_failure.call_args.kwargs["error_message"]
    )

    # The pending record must remain for retry.
    mock_complete.assert_not_called()


def test_bm25_refresh_failure(
    ingestion_service,
    tmp_path,
    mock_indexing_service,
    mock_index_manager,
):
    document_id = "doc-123"

    pdf_path = tmp_path / "stored_policy.pdf"
    pdf_path.write_bytes(b"fake pdf content")

    deletion = {
        "document_id": document_id,
        "storage_path": str(pdf_path),
    }

    mock_index_manager.refresh.side_effect = RuntimeError(
        "BM25 rebuild failed"
    )

    with patch(
        "claimwise.ingestion.ingestion_service.begin_document_deletion",
        return_value=deletion,
    ), patch(
        "claimwise.ingestion.ingestion_service.record_deletion_failure",
        return_value=True,
    ) as mock_record_failure, patch(
        "claimwise.ingestion.ingestion_service.complete_pending_deletion",
    ) as mock_complete:

        with pytest.raises(
            RuntimeError,
            match="BM25 refresh failed",
        ):
            ingestion_service.delete_document(document_id)

    mock_indexing_service.delete_document_vectors.assert_called_once_with(
        document_id
    )

    # PDF deletion is still attempted.
    assert not pdf_path.exists()

    mock_record_failure.assert_called_once()

    assert "BM25 refresh failed" in (
        mock_record_failure.call_args.kwargs["error_message"]
    )

    mock_complete.assert_not_called()


def test_recover_pending_deletion_successfully(
    ingestion_service,
    mock_indexing_service,
    mock_index_manager,
):
    deletion = {
        "document_id": "doc-123",
        "storage_path": "nonexistent_policy.pdf",
    }

    with patch(
        "claimwise.ingestion.ingestion_service.get_pending_deletions",
        return_value=[deletion],
    ) as mock_get_pending, patch(
        "claimwise.ingestion.ingestion_service.complete_pending_deletion",
        return_value=True,
    ) as mock_complete:

        summary = ingestion_service.recover_pending_deletions()

    assert summary == {
        "attempted": 1,
        "completed": 1,
        "failed": 0,
    }

    mock_get_pending.assert_called_once_with(
        database_path=None,
    )

    mock_indexing_service.delete_document_vectors.assert_called_once_with(
        "doc-123"
    )

    mock_index_manager.refresh.assert_called_once()

    mock_complete.assert_called_once_with(
        document_id="doc-123",
        database_path=None,
    )


def test_recover_pending_deletion_failure(
    ingestion_service,
    mock_indexing_service,
    mock_index_manager,
):
    deletion = {
        "document_id": "doc-123",
        "storage_path": "nonexistent_policy.pdf",
    }

    mock_indexing_service.delete_document_vectors.side_effect = (
        RuntimeError("Qdrant unavailable")
    )

    with patch(
        "claimwise.ingestion.ingestion_service.get_pending_deletions",
        return_value=[deletion],
    ), patch(
        "claimwise.ingestion.ingestion_service.record_deletion_failure",
        return_value=True,
    ) as mock_record_failure, patch(
        "claimwise.ingestion.ingestion_service.complete_pending_deletion",
    ) as mock_complete:

        summary = ingestion_service.recover_pending_deletions()

    assert summary == {
        "attempted": 1,
        "completed": 0,
        "failed": 1,
    }

    mock_index_manager.refresh.assert_called_once()

    mock_record_failure.assert_called_once()

    assert "Qdrant cleanup failed" in (
        mock_record_failure.call_args.kwargs["error_message"]
    )

    mock_complete.assert_not_called()


def test_recover_multiple_pending_deletions(
    ingestion_service,
    mock_indexing_service,
    mock_index_manager,
):
    pending_deletions = [
        {
            "document_id": "doc-123",
            "storage_path": "policy_one.pdf",
        },
        {
            "document_id": "doc-456",
            "storage_path": "policy_two.pdf",
        },
    ]

    with patch(
        "claimwise.ingestion.ingestion_service.get_pending_deletions",
        return_value=pending_deletions,
    ), patch(
        "claimwise.ingestion.ingestion_service.complete_pending_deletion",
        return_value=True,
    ) as mock_complete:

        summary = ingestion_service.recover_pending_deletions()

    assert summary == {
        "attempted": 2,
        "completed": 2,
        "failed": 0,
    }

    assert (
        mock_indexing_service.delete_document_vectors.call_count == 2
    )

    assert mock_index_manager.refresh.call_count == 2

    assert mock_complete.call_count == 2
