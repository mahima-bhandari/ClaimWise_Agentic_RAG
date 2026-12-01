
from claimwise.retrieval.bm25_retriever import BM25Retriever


class RetrievalIndexManagerError(RuntimeError):
    """Raised when retrieval index management fails."""


class RetrievalIndexManager:
    """
    Manages the lifecycle of retrieval indexes.

    Currently responsible for initializing and refreshing
    the in-memory BM25 lexical index.
    """

    def __init__(
        self,
        lexical_retriever: BM25Retriever | None = None,
    ):
        self.lexical_retriever = (
            lexical_retriever or BM25Retriever()
        )

        self.is_initialized = False

    def initialize(self) -> int:
        """
        Initialize retrieval indexes during application startup.

        Returns the number of chunks indexed by BM25.
        """

        return self.refresh()

    def refresh(self) -> int:
        """
        Rebuild the BM25 index using the latest chunks
        available in SQLite.

        Returns the number of chunks indexed.
        """

        try:
            indexed_count = self.lexical_retriever.build_index()

            self.is_initialized = True

            return indexed_count

        except Exception as error:

            self.is_initialized = False

            raise RetrievalIndexManagerError(
                f"Failed to refresh retrieval indexes: {error}"
            ) from error
