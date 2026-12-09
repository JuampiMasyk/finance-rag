import sqlite3

import pytest

from finance_rag.embeddings import HashingEmbedder
from finance_rag.store import IndexMismatch, build_index, load_index


def test_index_round_trip(workdir, tmp_path):
    emb = HashingEmbedder(128)
    count = build_index(workdir / "corpus", tmp_path / "i.db", emb)
    chunks, vectors = load_index(tmp_path / "i.db", emb)
    assert len(chunks) == count == vectors.shape[0]
    assert vectors.shape[1] == 128


def test_rebuilding_replaces_the_index_instead_of_appending(workdir, tmp_path):
    emb = HashingEmbedder(64)
    first = build_index(workdir / "corpus", tmp_path / "i.db", emb)
    second = build_index(workdir / "corpus", tmp_path / "i.db", emb)
    assert first == second == len(load_index(tmp_path / "i.db", emb)[0])


def test_loading_with_a_different_embedder_fails_loudly(workdir, tmp_path):
    build_index(workdir / "corpus", tmp_path / "i.db", HashingEmbedder(64))
    with pytest.raises(IndexMismatch):
        load_index(tmp_path / "i.db", HashingEmbedder(128))


def test_missing_index_and_empty_corpus_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_index(tmp_path / "nope.db", HashingEmbedder())
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        build_index(tmp_path / "empty", tmp_path / "i.db", HashingEmbedder())


def test_index_is_plain_sql(workdir, tmp_path):
    build_index(workdir / "corpus", tmp_path / "i.db", HashingEmbedder(64))
    con = sqlite3.connect(tmp_path / "i.db")
    docs = con.execute("SELECT COUNT(DISTINCT doc_id) FROM chunks").fetchone()[0]
    con.close()
    assert docs == 8
