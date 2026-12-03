"""Chunk + embed data/policies into chroma_db/ - owner: Youstina 1.

Run from the repo root:  python -m scripts.build_vector_db
Safe to re-run: the collection is deleted and rebuilt, so no duplicates.
"""
from pathlib import Path

from src.tools.vector_tool import CHROMA_DIR, COLLECTION_NAME, ROOT

POLICIES_DIR = ROOT / "data" / "policies"
CHUNK_SIZE = 500
OVERLAP = 50


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Split text into ~size-char chunks; each chunk starts `overlap` chars
    before the previous one ended, so a sentence cut in half still appears
    whole in one chunk. Prefers to cut at a line break or space."""
    text = text.strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:  # only cut at a boundary if it isn't too early
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # always move forward
    return chunks


def load_documents(folder: Path = POLICIES_DIR) -> list[tuple[str, str]]:
    return [(p.name, p.read_text(encoding="utf8"))
            for p in sorted(list(folder.glob("*.md")) + list(folder.glob("*.txt")))]


def build(embedding_function=None, chroma_dir: Path = CHROMA_DIR, folder: Path = POLICIES_DIR) -> int:
    import chromadb
    from src.tools.vector_tool import get_embedding_function

    docs = load_documents(folder)
    if not docs:
        raise SystemExit(f"No policy documents found in {folder}")

    ef = embedding_function or get_embedding_function()
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        client.delete_collection(COLLECTION_NAME)  # rebuild from scratch
    except Exception:  # collection didn't exist yet
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME, embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    ids, texts, metas = [], [], []
    for source, text in docs:
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{source}::{i}")
            texts.append(chunk)
            metas.append({"source": source, "chunk": i})
    collection.add(ids=ids, documents=texts, metadatas=metas)
    print(f"Indexed {len(texts)} chunks from {len(docs)} documents into {chroma_dir}")
    return len(texts)


if __name__ == "__main__":
    build()
