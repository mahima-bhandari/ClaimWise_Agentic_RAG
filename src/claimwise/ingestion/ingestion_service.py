
import shutil
from dataclasses import dataclass
from pathlib import Path

from claimwise.retrieval.index_manager import RetrievalIndexManager
from claimwise.retrieval.bm25_retriever import BM25Retriever

from claimwise.config import settings
from claimwise.ingestion.pdf_loader import extract_pdf
from claimwise.ingestion.metadata import (
    DocumentMetadata,
    create_document_metadata,
)
from claimwise.chunking.text_chunker import (
    TextChunk,
    chunk_document,
)
from claimwise.storage.repository import (
    save_document,
    update_ingestion_status,
    get_document_by_id,
    delete_document,
)
from claimwise.storage.chunk_repository import (
    save_chunks,
    delete_chunks_for_document,
    get_all_chunks,
)
from claimwise.indexing.indexing_service import IndexingService


@dataclass
class IngestionResult:
    """Summary of a successfully ingested document."""

    metadata: DocumentMetadata
    chunk_count: int
    storage_path: str


class IngestionService:
    """
    Coordinates the complete PDF ingestion pipeline.
    """

    def __init__(
        self,
        indexing_service: IndexingService | None = None,
        upload_dir: str | Path | None = None,
        database_path: str | Path | None = None,
        index_manager: RetrievalIndexManager | None = None,
    ):
        self.indexing_service = (
            indexing_service or IndexingService()
        )

        self.upload_dir = Path(
            upload_dir
            or settings.absolute_data_dir / "uploads"
        )

        self.database_path = database_path
        
        self.index_manager = (
            index_manager
            or RetrievalIndexManager(
                lexical_retriever=BM25Retriever(
                    chunk_loader=lambda: get_all_chunks(
                        self.database_path
                    )
                )
            )
        )

        self.upload_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        source_type: str = "user_upload",
        policy_group_id: str | None = None,
        version_label: str | None = None,
    ) -> IngestionResult:

        pdf_path = Path(pdf_path)

        # Step 1: Extract PDF text.
        extraction_result = extract_pdf(pdf_path)

        # Step 2: Create document metadata.
        metadata = create_document_metadata(
            extraction_result=extraction_result,
            source_type=source_type,
            policy_group_id=policy_group_id,
            version_label=version_label,
        )

        # Step 3: Copy original PDF into ClaimWise storage.
        storage_path = self.upload_dir / (
            f"{metadata.document_id}{pdf_path.suffix.lower()}"
        )

        shutil.copy2(pdf_path, storage_path)

        document_saved = False

        try:
            # Step 4: Save document metadata.
            save_document(
                metadata=metadata,
                storage_path=str(storage_path),
                database_path=self.database_path,
            )

            document_saved = True

            update_ingestion_status(
                document_id=metadata.document_id,
                status="processing",
                database_path=self.database_path,
            )

            # Step 5: Create text chunks.
            chunks = chunk_document(
                extraction_result=extraction_result,
                document_id=metadata.document_id,
            )

            # Step 6: Save chunks in SQLite.
            saved_count = save_chunks(
                document_id=metadata.document_id,
                chunks=chunks,
                database_path=self.database_path,
            )

            # Step 7: Generate embeddings and index in Qdrant.
            indexed_count = self.indexing_service.index_chunks(
                chunks
            )

            if indexed_count != saved_count:
                raise RuntimeError(
                    "The number of indexed chunks does not match "
                    "the number of saved chunks."
                )
            # Step 7.5: Refresh the lexical retrieval index.
            self.index_manager.refresh()

            # Step 8: Mark ingestion as completed.
            update_ingestion_status(
                document_id=metadata.document_id,
                status="completed",
                chunk_count=saved_count,
                error_message=None,
                database_path=self.database_path,
            )

            return IngestionResult(
                metadata=metadata,
                chunk_count=saved_count,
                storage_path=str(storage_path),
            )

        except Exception as error:

            if document_saved:

                try:
                    self.indexing_service.delete_document_vectors(
                        metadata.document_id
                    )
                except Exception:
                    pass

                try:
                    delete_chunks_for_document(
                        metadata.document_id,
                        database_path=self.database_path,
                    )
                except Exception:
                    pass

                try:
                    update_ingestion_status(
                        document_id=metadata.document_id,
                        status="failed",
                        error_message=str(error)[:1000],
                        database_path=self.database_path,
                    )
                except Exception:
                    pass

            else:
                if storage_path.exists():
                    storage_path.unlink()

            raise

    def delete_document(
        self,
        document_id: str,
    ) -> bool:
        """
        Delete a document and clean up its associated resources.

        SQLite is treated as the source of truth.
        """

        # Step 1: Retrieve document metadata before deletion.
        document = get_document_by_id(
            document_id,
            database_path=self.database_path,
        )

        if document is None:
            return False

        storage_path = Path(document["storage_path"])

        # Step 2: Delete the document and its chunks from SQLite.
        deleted = delete_document(
            document_id=document_id,
            database_path=self.database_path,
        )

        if not deleted:
            return False

        cleanup_errors = []

        # Step 3: Delete associated vectors from Qdrant.
        try:
            self.indexing_service.delete_document_vectors(
                document_id
            )
        except Exception as error:
            cleanup_errors.append(
                f"Qdrant cleanup failed: {error}"
            )

        # Step 4: Rebuild BM25 using the remaining SQLite chunks.
        try:
            self.index_manager.refresh()
        except Exception as error:
            cleanup_errors.append(
                f"BM25 refresh failed: {error}"
            )

        # Step 5: Delete the original PDF from local storage.
        try:
            if storage_path.exists():
                storage_path.unlink()
        except OSError as error:
            cleanup_errors.append(
                f"PDF deletion failed: {error}"
            )

        if cleanup_errors:
            raise RuntimeError(
                "Document was deleted from SQLite, but some "
                "cleanup operations failed: "
                + "; ".join(cleanup_errors)
            )

        return True

    def close(self) -> None:
        """Close the underlying indexing service."""

        self.indexing_service.close()
