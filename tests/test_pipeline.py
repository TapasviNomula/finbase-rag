import pytest

from rag.ingest import load_chunks
from rag.llm import NOT_FOUND, parse_answer
from rag.retriever import Retriever


@pytest.fixture(scope="module")
def chunks():
    return load_chunks()


def test_all_documents_loaded(chunks):
    assert len({c.source for c in chunks}) == 6


def test_rupee_sign_fixed(chunks):
    text = " ".join(c.text for c in chunks)
    assert "₹1,000" in text and "n1,000" not in text and "\u25a0" not in text


def test_table_values_stay_with_headers(chunks):
    assert any("Tenure Bucket: 1 year to less than 2 years" in c.text and "8.00%" in c.text
               for c in chunks)


def test_retrieves_foreclosure_policy(chunks):
    found, _ = Retriever(chunks, mode="bm25").search("personal loan foreclosure charge")
    assert any(c.source == "sample_5.pdf" and "3%" in c.text for c in found)


def test_uncited_answer_is_rejected(chunks):
    assert parse_answer("The charge is 2%.", chunks[:3]) == (NOT_FOUND, [])


def test_invalid_citation_is_ignored(chunks):
    _, sources = parse_answer("Yes [1, 9].", chunks[:3])
    assert [n for n, _ in sources] == [1]
