import pytest
from fastapi.testclient import TestClient

from finance_rag.api import create_app


@pytest.fixture(scope="module")
def client(pipeline):
    with TestClient(create_app(pipeline)) as c:
        yield c


def test_health_reports_index_size(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] > 0 and body["generator"] == "extractive"


def test_documents_endpoint(client):
    assert {d["doc_id"] for d in client.get("/documents").json()} >= {"treasury_policy", "q1_2025_report"}


def test_ask_returns_answer_with_citations(client):
    body = client.post("/ask", json={"question": "What share of foreign currency exposure is hedged?"}).json()
    assert body["grounded"] is True and "percent" in body["answer"]
    assert body["citations"][0]["section"] == "FX hedging"


def test_ask_refusal_is_a_normal_200(client):
    r = client.post("/ask", json={"question": "What is the parental leave allowance?"})
    assert r.status_code == 200 and r.json()["grounded"] is False


def test_search_respects_k_and_mode(client):
    body = client.post("/search", json={"query": "cash buffer", "k": 2, "mode": "bm25"}).json()
    assert len(body["results"]) == 2 and body["results"][0]["section"] == "Cash buffer"


@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "ok?", "k": 0}, {"question": "valid question", "mode": "magic"}, {}],
)
def test_ask_validates_input(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_home_serves_the_demo_page_with_a_strict_policy(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "finance-rag" in r.text and 'id="question"' in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]


def test_demo_page_loads_nothing_from_other_sites(client):
    page = client.get("/").text
    assert "<script src" not in page and "<link" not in page and "innerHTML" not in page


def test_examples_cover_answers_and_refusals(client):
    examples = client.get("/examples").json()
    grounded = [client.post("/ask", json={"question": q}).json()["grounded"] for q in examples]
    assert any(grounded) and not all(grounded)
