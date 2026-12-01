
import pytest

from claimwise.retrieval.index_manager import (
    RetrievalIndexManager,
    RetrievalIndexManagerError,
)


class FakeBM25Retriever:

    def __init__(self, indexed_count=5, should_fail=False):
        self.indexed_count = indexed_count
        self.should_fail = should_fail
        self.build_calls = 0

    def build_index(self):
        self.build_calls += 1

        if self.should_fail:
            raise RuntimeError("BM25 indexing failed")

        return self.indexed_count


def test_initialize_builds_bm25_index():

    retriever = FakeBM25Retriever(indexed_count=5)
    manager = RetrievalIndexManager(retriever)

    result = manager.initialize()

    assert result == 5
    assert retriever.build_calls == 1
    assert manager.is_initialized is True


def test_refresh_rebuilds_bm25_index():

    retriever = FakeBM25Retriever(indexed_count=8)
    manager = RetrievalIndexManager(retriever)

    result = manager.refresh()

    assert result == 8
    assert retriever.build_calls == 1
    assert manager.is_initialized is True


def test_refresh_can_be_called_multiple_times():

    retriever = FakeBM25Retriever(indexed_count=5)
    manager = RetrievalIndexManager(retriever)

    manager.initialize()
    manager.refresh()

    assert retriever.build_calls == 2
    assert manager.is_initialized is True


def test_refresh_failure_marks_manager_uninitialized():

    retriever = FakeBM25Retriever(should_fail=True)
    manager = RetrievalIndexManager(retriever)

    with pytest.raises(RetrievalIndexManagerError):
        manager.initialize()

    assert manager.is_initialized is False


def test_refresh_failure_preserves_original_exception():

    retriever = FakeBM25Retriever(should_fail=True)
    manager = RetrievalIndexManager(retriever)

    with pytest.raises(RetrievalIndexManagerError) as error:
        manager.refresh()

    assert isinstance(error.value.__cause__, RuntimeError)
