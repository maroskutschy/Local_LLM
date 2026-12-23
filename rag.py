"""Minimal local RAG: extract text from documents/, chunk, embed, and search.

Index is kept in data/rag_index.json: {"files": {path: {hash, chunk_ids}}, "chunks": [...]}.
Re-indexing is incremental — only new or changed files are re-embedded.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from pypdf import PdfReader

from config import DOCUMENTS_DIR, EMBED_MODEL, RAG_CHUNK_OVERLAP, RAG_CHUNK_SIZE, RAG_TOP_K
from ollama_client import embed_texts

DOCS_PATH = Path(__file__).parent / DOCUMENTS_DIR
INDEX_PATH = Path(__file__).parent / "data" / "rag_index.json"

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_text(path: Path) -> str:
    if path.suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _chunk_text(text: str, chunk_size: int = RAG_CHUNK_SIZE, overlap: int = RAG_CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def _load_index() -> dict:
    if not INDEX_PATH.exists():
        return {"files": {}, "chunks": []}
    with INDEX_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_index(index: dict) -> None:
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with INDEX_PATH.open("w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)


def list_documents() -> list[dict]:
    """List files currently in the documents folder and their indexing status."""
    DOCS_PATH.mkdir(parents=True, exist_ok=True)
    index = _load_index()
    files = sorted(p for p in DOCS_PATH.iterdir() if p.is_file() and not p.name.startswith("."))

    result = []
    for path in files:
        rel = path.name
        supported = path.suffix.lower() in SUPPORTED_EXTENSIONS
        indexed = rel in index["files"]
        chunk_count = len(index["files"][rel]["chunk_ids"]) if indexed else 0
        result.append({
            "name": rel,
            "supported": supported,
            "indexed": indexed,
            "chunks": chunk_count,
        })
    return result


def build_index() -> dict:
    """Scan the documents folder and (re)index new or changed files. Returns a summary."""
    DOCS_PATH.mkdir(parents=True, exist_ok=True)
    index = _load_index()
    disk_files = {p.name: p for p in DOCS_PATH.iterdir() if p.is_file() and not p.name.startswith(".")}

    added, updated, removed, skipped = [], [], [], []

    for rel in list(index["files"].keys()):
        if rel not in disk_files:
            chunk_ids = set(index["files"][rel]["chunk_ids"])
            index["chunks"] = [c for c in index["chunks"] if c["id"] not in chunk_ids]
            del index["files"][rel]
            removed.append(rel)

    next_id = max((c["id"] for c in index["chunks"]), default=-1) + 1

    for rel, path in disk_files.items():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            skipped.append(rel)
            continue

        file_hash = _file_hash(path)
        existing = index["files"].get(rel)
        if existing and existing["hash"] == file_hash:
            continue

        if existing:
            chunk_ids = set(existing["chunk_ids"])
            index["chunks"] = [c for c in index["chunks"] if c["id"] not in chunk_ids]

        text = _extract_text(path)
        pieces = _chunk_text(text)
        if not pieces:
            index["files"][rel] = {"hash": file_hash, "chunk_ids": []}
            (updated if existing else added).append(rel)
            continue

        embeddings = embed_texts(EMBED_MODEL, pieces)
        chunk_ids = []
        for piece, embedding in zip(pieces, embeddings):
            chunk_id = next_id
            next_id += 1
            index["chunks"].append({"id": chunk_id, "source": rel, "text": piece, "embedding": embedding})
            chunk_ids.append(chunk_id)

        index["files"][rel] = {"hash": file_hash, "chunk_ids": chunk_ids}
        (updated if existing else added).append(rel)

    _save_index(index)
    return {"added": added, "updated": updated, "removed": removed, "skipped": skipped}


def search(query: str, top_k: int = RAG_TOP_K) -> list[dict]:
    """Return the top_k most relevant chunks for the query, each with text/source/score."""
    index = _load_index()
    if not index["chunks"]:
        return []

    query_embedding = np.array(embed_texts(EMBED_MODEL, [query])[0])
    query_norm = np.linalg.norm(query_embedding)
    if query_norm == 0:
        return []

    scored = []
    for chunk in index["chunks"]:
        vec = np.array(chunk["embedding"])
        norm = np.linalg.norm(vec)
        if norm == 0:
            continue
        score = float(np.dot(query_embedding, vec) / (query_norm * norm))
        scored.append({"text": chunk["text"], "source": chunk["source"], "score": score})

    scored.sort(key=lambda c: c["score"], reverse=True)
    return scored[:top_k]
