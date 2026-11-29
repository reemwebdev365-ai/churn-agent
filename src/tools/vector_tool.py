# """search_retention_docs - owner: Yustina 1. See project.docx section 5.
# Must never raise: always return {"status": "ok", ...} or {"status": "error", "error_code": ..., "message": ...}."""


# def search_retention_docs(query: str, k: int = 4) -> dict:
#     return {"status": "error", "error_code": "TOOL_ERROR", "message": "not implemented yet"}


"""search_retention_docs - owner: Youstina 1. See project plan, section 5.2.

Semantic search over the retention policy documents stored in ChromaDB.
Must never raise: always returns {"status": "ok", ...} or
{"status": "error", "error_code": ..., "message": ...}.
"""
from pathlib import Path

# Paths come from __file__, not from the current working directory.
ROOT = Path(__file__).resolve().parent.parent.parent
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "retention_docs"
EMBED_MODEL = "all-MiniLM-L6-v2"

MIN_K, MAX_K = 1, 8

_collection = None  # cached so the model and DB load once, not on every call


def _error(code, message, **extra):
    return {"status": "error", "error_code": code, "message": message, **extra}


def get_embedding_function():
    """Same embedding model for building AND searching (they must match)."""
    from chromadb.utils import embedding_functions
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)


def _get_collection():
    global _collection
    if _collection is None:
        import chromadb
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_collection(
            name=COLLECTION_NAME, embedding_function=get_embedding_function()
        )
    return _collection


def search_retention_docs(query: str, k: int = 4) -> dict:
    # 1) validate input -> INVALID_INPUT
    if not isinstance(query, str) or not query.strip():
        return _error("INVALID_INPUT", "query must be a non-empty string")
    if isinstance(k, bool) or not isinstance(k, int) or not MIN_K <= k <= MAX_K:
        return _error("INVALID_INPUT", f"k must be an integer between {MIN_K} and {MAX_K}")

    # 2) search -> anything unexpected becomes TOOL_ERROR (never raise)
    try:
        collection = _get_collection()
        count = collection.count()
        if count == 0:
            return _error("TOOL_ERROR",
                          "retention_docs is empty; run: python -m scripts.build_vector_db")
        res = collection.query(query_texts=[query.strip()], n_results=min(k, count))
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        results = [
            {"text": text,
             "source": (meta or {}).get("source", "unknown"),
             "score": round(1 - dist, 2)}  # cosine: score = 1 - distance (higher = better)
            for text, meta, dist in zip(docs, metas, dists)
        ]
        return {"status": "ok", "results": results}
    except Exception as e:  # noqa: BLE001 - tool contract: never raise
        return _error("TOOL_ERROR",
                      f"vector search failed ({type(e).__name__}). "
                      "If the DB is missing, run: python -m scripts.build_vector_db")
