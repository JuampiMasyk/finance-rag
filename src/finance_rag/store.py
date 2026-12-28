"""SQLite backed index: chunks and their vectors live in one file."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np

from .chunking import Chunk, chunk_document
from .embeddings import Embedder

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id   TEXT NOT NULL,
    title    TEXT NOT NULL,
    section  TEXT NOT NULL,
    position INTEGER NOT NULL,
    text     TEXT NOT NULL,
    vector   BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks (doc_id);
"""


class IndexMismatch(RuntimeError):
    """The index on disk was built with a different embedder than the one in use."""


def read_corpus(corpus_dir: Path) -> dict[str, str]:
    files = sorted(Path(corpus_dir).glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No .md documents found in {corpus_dir}")
    return {f.stem: f.read_text(encoding="utf-8") for f in files}


def corpus_fingerprint(corpus: dict[str, str]) -> str:
    """Hash of every document name and text. Changes when a document is added, removed or edited."""
    digest = hashlib.sha256()
    for doc_id in sorted(corpus):
        digest.update(doc_id.encode("utf-8") + b"\0" + corpus[doc_id].encode("utf-8") + b"\0")
    return digest.hexdigest()


def index_is_current(corpus_dir: Path, db_path: Path) -> bool:
    """False when the documents changed after the index was built, so answers would be stale.

    If the documents are not available (an index shipped on its own) there is nothing to
    compare against, and the index is used as it is.
    """
    try:
        corpus = read_corpus(corpus_dir)
    except FileNotFoundError:
        return True
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT value FROM meta WHERE key = 'corpus'").fetchone()
    except sqlite3.Error:
        return False
    finally:
        con.close()
    return row is not None and row[0] == corpus_fingerprint(corpus)


def build_index(corpus_dir: Path, db_path: Path, embedder: Embedder, max_words: int = 90) -> int:
    """Chunk every document, embed the chunks and write them to ``db_path``. Returns the chunk count."""
    chunks: list[Chunk] = []
    corpus = read_corpus(corpus_dir)
    for doc_id, markdown in corpus.items():
        chunks.extend(chunk_document(doc_id, markdown, max_words=max_words))
    vectors = embedder.embed([c.search_text for c in chunks])

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    with sqlite3.connect(db_path) as con:
        con.executescript(SCHEMA)
        con.executemany(
            "INSERT INTO meta VALUES (?, ?)",
            [("embedder", embedder.name), ("dim", str(embedder.dim)), ("corpus", corpus_fingerprint(corpus))],
        )
        con.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (c.chunk_id, c.doc_id, c.title, c.section, c.position, c.text, v.astype(np.float32).tobytes())
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
    con.close()
    return len(chunks)


def load_index(db_path: Path, embedder: Embedder) -> tuple[list[Chunk], np.ndarray]:
    """Read chunks and vectors back. The file is opened read only."""
    if not Path(db_path).exists():
        raise FileNotFoundError(f"Index not found: {db_path}. Run finrag-index first.")
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        meta = dict(con.execute("SELECT key, value FROM meta"))
        if meta.get("embedder") != embedder.name:
            raise IndexMismatch(
                f"Index built with {meta.get('embedder')!r}, but running {embedder.name!r}. Rebuild it."
            )
        rows = con.execute(
            "SELECT doc_id, title, section, text, position, vector FROM chunks ORDER BY doc_id, position"
        ).fetchall()
    finally:
        con.close()
    chunks = [Chunk(r[0], r[1], r[2], r[3], r[4]) for r in rows]
    vectors = np.vstack([np.frombuffer(r[5], dtype=np.float32) for r in rows]) if rows else np.zeros((0, embedder.dim))
    return chunks, vectors
