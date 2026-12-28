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


def _copy_corpus(workdir, tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for file in (workdir / "corpus").glob("*.md"):
        (corpus / file.name).write_text(file.read_text(encoding="utf-8"), encoding="utf-8")
    return corpus


def test_index_is_current_until_a_document_changes(workdir, tmp_path):
    from finance_rag.store import index_is_current

    corpus, db = _copy_corpus(workdir, tmp_path), tmp_path / "i.db"
    build_index(corpus, db, HashingEmbedder(64))
    assert index_is_current(corpus, db)

    policy = corpus / "travel_expense_policy.md"
    policy.write_text(policy.read_text(encoding="utf-8").replace("USD 75", "USD 90"), encoding="utf-8")
    assert not index_is_current(corpus, db)


def test_an_index_shipped_without_documents_is_used_as_it_is(workdir, tmp_path):
    from finance_rag.store import index_is_current

    build_index(workdir / "corpus", tmp_path / "i.db", HashingEmbedder(64))
    assert index_is_current(tmp_path / "no_documents_here", tmp_path / "i.db")


def test_pipeline_answers_from_the_edited_document_after_a_restart(workdir, tmp_path):
    from finance_rag.generator import ExtractiveGenerator
    from finance_rag.pipeline import Pipeline

    corpus, db = _copy_corpus(workdir, tmp_path), tmp_path / "i.db"
    question = "What is the daily meal allowance?"
    before = Pipeline.from_paths(corpus, db, HashingEmbedder(), ExtractiveGenerator()).ask(question)
    assert "USD 75" in before.answer

    policy = corpus / "travel_expense_policy.md"
    policy.write_text(policy.read_text(encoding="utf-8").replace("USD 75", "USD 90"), encoding="utf-8")
    after = Pipeline.from_paths(corpus, db, HashingEmbedder(), ExtractiveGenerator()).ask(question)
    assert "USD 90" in after.answer and "USD 75" not in after.answer
