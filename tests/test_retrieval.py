
import pytest
from pathlib import Path

from neet_assistant.retrieval import DocumentRetriever


# Project dataset path
DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "documents.json"
)


@pytest.fixture(scope="session")
def retriever():
    """
    Load the retrieval system once
    and reuse it across all tests.
    """
    return DocumentRetriever(DATA_PATH)


def test_fee_retrieval(retriever):

    results = retriever.search(
        "What is ABC Medical College tuition fee?",
        session="2026-27",
        college="ABC Medical College",
        doc_type="fee"
    )

    assert len(results) > 0
    assert results[0]["id"] == "DOC002"
    assert results[0]["type"] == "fee"


def test_bond_retrieval(retriever):

    results = retriever.search(
        "What is ABC Medical College bond?",
        session="2026-27",
        college="ABC Medical College",
        doc_type="bond"
    )

    assert len(results) > 0
    assert results[0]["id"] == "DOC005"
    assert results[0]["type"] == "bond"


def test_unsupported_session(retriever):

    results = retriever.search(
        "What is ABC Medical College fee?",
        session="2027-28",
        college="ABC Medical College",
        doc_type="fee"
    )

    assert results == []


def test_wrong_college(retriever):

    results = retriever.search(
        "What is ABC Medical College fee?",
        session="2026-27",
        college="Unknown Medical College",
        doc_type="fee"
    )

    assert results == []


def test_wrong_document_type(retriever):

    results = retriever.search(
        "What is ABC Medical College fee?",
        session="2026-27",
        college="ABC Medical College",
        doc_type="admission"
    )

    assert results == []


def test_session_filtering(retriever):

    results = retriever.search(
        "What is ABC Medical College tuition fee?",
        session="2025-26",
        college="ABC Medical College",
        doc_type="fee"
    )

    assert len(results) > 0

    for result in results:
        assert result["session"] == "2025-26"

    assert results[0]["id"] == "DOC001"


def test_top_k_limit(retriever):

    results = retriever.search(
        "What are the medical college fees?",
        session="2026-27",
        doc_type="fee",
        top_k=2
    )

    assert len(results) <= 2


def test_result_metadata(retriever):

    results = retriever.search(
        "What is ABC Medical College tuition fee?",
        session="2026-27",
        college="ABC Medical College",
        doc_type="fee"
    )

    assert len(results) > 0

    required_fields = [
        "id",
        "college",
        "state",
        "session",
        "type",
        "content",
        "score"
    ]

    for field in required_fields:
        assert field in results[0]


def test_rrf_score_is_positive(retriever):

    results = retriever.search(
        "What is ABC Medical College tuition fee?",
        session="2026-27",
        college="ABC Medical College",
        doc_type="fee"
    )

    assert len(results) > 0
    assert results[0]["score"] > 0
