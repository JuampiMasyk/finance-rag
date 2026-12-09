import numpy as np
import pytest

from finance_rag.bm25 import BM25
from finance_rag.embeddings import HashingEmbedder
from finance_rag.retriever import reciprocal_rank_fusion


def test_bm25_prefers_the_document_with_the_rare_term():
    bm = BM25([["cash", "buffer"], ["cash", "hedge"], ["cash", "bank"]])
    scores = bm.scores(["cash", "hedge"])
    assert scores.index(max(scores)) == 1


def test_bm25_unknown_term_scores_zero_but_weighs_the_most():
    bm = BM25([["cash"], ["debt"]])
    assert bm.scores(["dividend"]) == [0.0, 0.0]
    assert bm.term_weight("dividend") > bm.term_weight("cash")


def test_embeddings_are_unit_vectors_and_deterministic():
    emb = HashingEmbedder(256)
    a, b = emb.embed(["early payment discount"]), emb.embed(["early payment discount"])
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a[0]), 1.0)


def test_embedding_similarity_follows_word_overlap():
    emb = HashingEmbedder()
    q, close, far = emb.embed(["reimbursement of hotel expenses", "hotel expenses are reimbursed", "fuel supply"])
    assert q @ close > q @ far


def test_empty_text_embeds_to_zero_without_dividing_by_zero():
    assert not HashingEmbedder(64).embed([""]).any()


def test_rrf_rewards_agreement_between_rankings():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]])
    assert fused[1] == fused[2] > fused[3] > 0
    assert sorted(fused, key=fused.get, reverse=True)[:2] in ([1, 2], [2, 1])


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_every_mode_finds_the_per_diem_section(pipeline, mode):
    hits = pipeline.retriever.search("daily meal allowance", k=3, mode=mode)
    assert hits[0].chunk.section == "Per diem"
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_search_rejects_unknown_mode(pipeline):
    with pytest.raises(ValueError):
        pipeline.retriever.search("cash", mode="magic")


def test_blank_query_returns_nothing(pipeline):
    assert pipeline.retriever.search("   ") == []


def test_satisfies_checks_years_and_names(pipeline):
    q3 = next(c for c in pipeline.retriever.chunks if c.doc_id == "q3_2025_report")
    assert pipeline.retriever.satisfies("revenue in 2025", q3)
    assert not pipeline.retriever.satisfies("revenue in 2023", q3)


def test_coverage_is_lower_when_the_topic_is_missing(pipeline):
    chunk = next(c for c in pipeline.retriever.chunks if c.section == "Per diem")
    on_topic = pipeline.retriever.coverage("daily meal allowance", chunk)
    off_topic = pipeline.retriever.coverage("daily parking allowance for trucks", chunk)
    assert on_topic == 1.0 and off_topic < on_topic
