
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
    #get_document_by_id,
    #delete_document,
    begin_document_deletion,
    get_pending_deletions,
    record_deletion_failure,
    complete_pending_deletion,
)
from claimwise.storage.chunk_repository import (
    save_chunks,
    delete_chunks_for_document,
    get_all_chunks,
)

from claimwise.storage.element_repository import (
    DocumentElement,
    save_elements,
    delete_elements_for_document,
)

from claimwise.storage.chunk_element_repository import (
    ChunkElementMapping,
    save_chunk_element_mappings,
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

    def _create_document_elements(self, extraction_result, document_id):
        """Convert extracted PDF elements into database elements."""

        return [
            DocumentElement(
                element_id=element.element_id,
                document_id=document_id,
                page_number=element.page_number,
                element_index=element.element_index,
                element_type=element.element_type,
                content_text=element.content_text,
                bounding_box=element.bounding_box,
                section_title=element.metadata.get("section_title"),
                metadata=element.metadata,
            )
            for element in extraction_result.elements
        ]
    

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        source_type: str = "user_upload",
        policy_group_id: str | None = None,
        version_label: str | None = None,
    ) -> IngestionResult:

        pdf_path = Path(pdf_path)

        # Step 1: Extract PDF content and source elements.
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

            # Step 5: Convert extracted elements into storage models.
            document_elements = [
                DocumentElement(
                    element_id=element.element_id,
                    document_id=metadata.document_id,
                    page_number=element.page_number,
                    element_index=element.element_index,
                    element_type=element.element_type,
                    content_text=element.content_text,
                    bounding_box=element.bounding_box,
                    section_title=element.metadata.get("section_title"),
                    metadata=element.metadata,
                )
                for element in extraction_result.elements
            ]

            # Step 6: Persist source elements in SQLite.
            save_elements(
                document_id=metadata.document_id,
                elements=document_elements,
                database_path=self.database_path,
            )

            # Step 7: Generate retrieval chunks.
            chunks = chunk_document(
                extraction_result=extraction_result,
                document_id=metadata.document_id,
            )

            # Step 8: Persist chunks in SQLite.
            saved_count = save_chunks(
                document_id=metadata.document_id,
                chunks=chunks,
                database_path=self.database_path,
            )

            # Step 9: Build chunk-to-source-element relationships.
            chunk_element_mappings = [
                ChunkElementMapping(
                    chunk_id=chunk.chunk_id,
                    element_id=element_id,
                    relationship_type="derived_from",
                )
                for chunk in chunks
                for element_id in chunk.source_element_ids
            ]

            # Step 10: Persist relationships in SQLite.
            if chunk_element_mappings:
                save_chunk_element_mappings(
                    mappings=chunk_element_mappings,
                    database_path=self.database_path,
                )

            # Step 11: Generate embeddings and index chunks in Qdrant.
            indexed_count = self.indexing_service.index_chunks(chunks)

            if indexed_count != saved_count:
                raise RuntimeError(
                    "The number of indexed chunks does not match "
                    "the number of saved chunks."
                )

            # Step 12: Refresh the lexical retrieval index.
            self.index_manager.refresh()

            # Step 13: Mark ingestion as completed.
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

                # Clean up Qdrant vectors.
                try:
                    self.indexing_service.delete_document_vectors(
                        metadata.document_id
                    )
                except Exception:
                    pass

                # Clean up SQLite chunks.
                try:
                    delete_chunks_for_document(
                        metadata.document_id,
                        database_path=self.database_path,
                    )
                except Exception:
                    pass

                # Clean up SQLite source elements.
                # Associated chunk-element mappings are removed
                # automatically through foreign-key cascades.
                try:
                    delete_elements_for_document(
                        metadata.document_id,
                        database_path=self.database_path,
                    )
                except Exception:
                    pass

                # Rebuild BM25 in case it was refreshed before failure.
                try:
                    self.index_manager.refresh()
                except Exception:
                    pass

                # Preserve the document record with failed status.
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
                # Document metadata was never saved.
                if storage_path.exists():
                    storage_path.unlink()

            raise



    def _process_pending_deletion(
        self,
        deletion: dict,
    ) -> list[str]:
        """
        Process all cleanup operations for one pending deletion.

        Returns a list of cleanup errors. An empty list means
        the deletion was completed successfully.
        """

        document_id = deletion["document_id"]
        storage_path = Path(deletion["storage_path"])

        cleanup_errors = []

        # Step 1: Remove the document's vectors from Qdrant.
        try:
            self.indexing_service.delete_document_vectors(
                document_id
            )
        except Exception as error:
            cleanup_errors.append(
                f"Qdrant cleanup failed: {error}"
            )

        # Step 2: Rebuild BM25 from the remaining SQLite chunks.
        try:
            self.index_manager.refresh()
        except Exception as error:
            cleanup_errors.append(
                f"BM25 refresh failed: {error}"
            )

        # Step 3: Delete the original PDF.
        try:
            if storage_path.is_file():
                storage_path.unlink()
        except OSError as error:
            cleanup_errors.append(
                f"PDF deletion failed: {error}"
            )

        # If any cleanup operation failed, preserve the queue record.
        if cleanup_errors:
            error_message = "; ".join(cleanup_errors)

            try:
                record_deletion_failure(
                    document_id=document_id,
                    error_message=error_message[:1000],
                    database_path=self.database_path,
                )
            except Exception as error:
                cleanup_errors.append(
                    f"Could not record cleanup failure: {error}"
                )

            return cleanup_errors

        # All cleanup operations succeeded. Remove the queue record.
        try:
            complete_pending_deletion(
                document_id=document_id,
                database_path=self.database_path,
            )
        except Exception as error:
            cleanup_errors.append(
                f"Could not complete deletion record: {error}"
            )

            try:
                record_deletion_failure(
                    document_id=document_id,
                    error_message=str(error)[:1000],
                    database_path=self.database_path,
                )
            except Exception as recording_error:
                cleanup_errors.append(
                    f"Could not record completion failure: "
                    f"{recording_error}"
                )

        return cleanup_errors

    def delete_document(
        self,
        document_id: str,
    ) -> bool:
        """
        Begin document deletion and process associated cleanup.

        Returns False if the document does not exist.
        Raises RuntimeError if cleanup remains incomplete.
        """

        # Step 1: Atomically create the cleanup record and
        # delete the document and its chunks from SQLite.
        deletion = begin_document_deletion(
            document_id=document_id,
            database_path=self.database_path,
        )

        if deletion is None:
            return False

        # Step 2: Process the pending cleanup operations.
        cleanup_errors = self._process_pending_deletion(
            deletion
        )

        if cleanup_errors:
            raise RuntimeError(
                f"Document {document_id} was deleted from SQLite, "
                f"but some cleanup operations remain incomplete: "
                + "; ".join(cleanup_errors)
            )

        return True

    def recover_pending_deletions(self) -> dict[str, int]:
        """
        Retry all unfinished document deletions.

        Intended to be called during application startup.
        """

        pending_deletions = get_pending_deletions(
            database_path=self.database_path
        )

        summary = {
            "attempted": len(pending_deletions),
            "completed": 0,
            "failed": 0,
        }

        for deletion in pending_deletions:
            cleanup_errors = self._process_pending_deletion(
                deletion
            )

            if cleanup_errors:
                summary["failed"] += 1
            else:
                summary["completed"] += 1

        return summary


    def close(self) -> None:
        """Close the underlying indexing service."""

        self.indexing_service.close()
