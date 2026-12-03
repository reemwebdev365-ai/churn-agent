"""Tests for search_retention_docs + build_vector_db (owner: Youstina 1).
No LLM and no model download: a tiny fake embedding function is used."""
import hashlib

import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

from scripts import build_vector_db as bvd
from shared.rules import OFFERS, SEGMENTS
from src.tools import vector_tool as vt


class FakeEF(EmbeddingFunction):
    """Deterministic bag-of-words hashing embedding (not semantic, just stable)."""
    def __init__(self): pass
    def __call__(self, input: Documents) -> Embeddings:
        out = []
        for t in input:
            v = [0.0] * 64
            for w in t.lower().split():
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            out.append(v)
        return out
    @staticmethod
    def name(): return "fake_ef"
    def get_config(self): return {}
    @staticmethod
    def build_from_config(config): return FakeEF()


@pytest.fixture
def built_db(tmp_path, monkeypatch):
    bvd.build(embedding_function=FakeEF(), chroma_dir=tmp_path)
    monkeypatch.setattr(vt, "CHROMA_DIR", tmp_path)
    monkeypatch.setattr(vt, "get_embedding_function", lambda: FakeEF())
    monkeypatch.setattr(vt, "_collection", None)
    yield
    monkeypatch.setattr(vt, "_collection", None)


# ---------- input validation ----------
@pytest.mark.parametrize("q", ["", "   ", None, 5, [], {}])
def test_bad_query(q):
    r = vt.search_retention_docs(q)
    assert r["status"] == "error" and r["error_code"] == "INVALID_INPUT"


@pytest.mark.parametrize("k", [0, 9, -1, "4", 2.5, None, True])
def test_bad_k(k):
    r = vt.search_retention_docs("autopay", k)
    assert r["status"] == "error" and r["error_code"] == "INVALID_INPUT"


# ---------- missing DB ----------
def test_missing_db_is_tool_error(tmp_path, monkeypatch):
    monkeypatch.setattr(vt, "CHROMA_DIR", tmp_path / "nothing_here")
    monkeypatch.setattr(vt, "get_embedding_function", lambda: FakeEF())
    monkeypatch.setattr(vt, "_collection", None)
    r = vt.search_retention_docs("autopay")
    assert r["status"] == "error" and r["error_code"] == "TOOL_ERROR"


# ---------- happy path ----------
def test_output_shape(built_db):
    r = vt.search_retention_docs("autopay discount electronic check", k=3)
    assert r["status"] == "ok" and 1 <= len(r["results"]) <= 3
    for item in r["results"]:
        assert set(item) == {"text", "source", "score"}
        assert item["source"].endswith(".md") and isinstance(item["score"], float)


def test_k_limits_results(built_db):
    assert len(vt.search_retention_docs("offer", k=1)["results"]) == 1
    assert len(vt.search_retention_docs("offer", k=8)["results"]) <= 8


def test_scores_sorted_best_first(built_db):
    scores = [x["score"] for x in vt.search_retention_docs("loyalty cashback", k=5)["results"]]
    assert scores == sorted(scores, reverse=True)


def test_rebuild_does_not_duplicate(tmp_path):
    n1 = bvd.build(embedding_function=FakeEF(), chroma_dir=tmp_path)
    n2 = bvd.build(embedding_function=FakeEF(), chroma_dir=tmp_path)
    assert n1 == n2


# ---------- chunking ----------
def test_chunking_size_and_overlap():
    text = ("word " * 400).strip()
    chunks = bvd.chunk_text(text)
    assert len(chunks) > 1 and all(len(c) <= bvd.CHUNK_SIZE for c in chunks)
    assert bvd.chunk_text("") == []
    assert bvd.chunk_text("short text") == ["short text"]


# ---------- policy documents vs rules.py ----------
def _docs():
    return dict(bvd.load_documents())


def test_one_doc_per_offer_with_exact_eligibility():
    docs = _docs()
    for i, (name, o) in enumerate(OFFERS.items(), start=1):
        text = docs[f"offer_{i}.md"]
        assert name in text, f"offer_{i}.md must mention '{name}'"
        assert o["eligibility"] in text, f"offer_{i}.md must contain eligibility text of '{name}'"
        for plan in o["plans"]:
            assert plan in text


def test_all_segments_in_segment_policy():
    text = _docs()["segment_policy.md"]
    assert all(s in text for s in SEGMENTS)


def test_expected_files_exist():
    assert {"retention_strategies.md", "customer_communication.md", "segment_policy.md"} <= set(_docs())
