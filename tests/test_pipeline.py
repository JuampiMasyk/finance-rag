import json

import httpx
import pytest

from finance_rag.generator import NOT_FOUND, ChatGenerator, ExtractiveGenerator, build_prompt
from finance_rag.pipeline import Pipeline
from finance_rag.seed import generate


def expected(question_start: str) -> dict:
    return next(g for g in generate()[1] if g["question"].startswith(question_start))


def test_answer_contains_the_figure_and_cites_the_right_section(pipeline):
    g = expected("How much did the company sell in Q3 2025")
    r = pipeline.ask(g["question"])
    assert r.grounded and g["expected"][0] in r.answer
    assert r.citations[0].section == "Summary" and "third quarter" in r.citations[0].document


def test_same_question_different_quarter_gets_a_different_answer(pipeline):
    q1 = pipeline.ask("What was the profit in the first quarter of 2025?")
    q4 = pipeline.ask("What was the profit in the fourth quarter of 2025?")
    assert q1.answer != q4.answer
    assert expected("What was the profit in the first")["expected"][0] in q1.answer


@pytest.mark.parametrize(
    "question",
    [
        "How much did the company sell in Q1 2023?",  # right topic, wrong year
        "What are the payment terms agreed with Atlantic Cranes?",  # vendor that does not exist
        "Who is the chief executive of the company?",  # topic not covered
    ],
)
def test_refuses_what_the_documents_do_not_cover(pipeline, question):
    r = pipeline.ask(question)
    assert not r.grounded and r.answer == NOT_FOUND and r.citations == []


def test_vendor_question_is_answered_from_that_vendor(pipeline):
    r = pipeline.ask("What is the yearly spending limit with Rio Software?")
    assert r.citations[0].section == "Rio Software"
    assert expected("What is the yearly spending limit with Rio Software")["expected"][0] in r.answer


def test_extractive_answer_is_copied_from_the_source(pipeline):
    r = pipeline.ask("What is the daily meal allowance on a work trip?")
    assert r.answer.removesuffix(" [1]") in r.citations[0].text


def test_extractive_generator_without_hits_refuses():
    assert ExtractiveGenerator().generate("anything", []).grounded is False


def test_documents_lists_every_file_once(pipeline):
    docs = pipeline.documents()
    assert len(docs) == 8 and sum(d["chunks"] for d in docs) == len(pipeline.retriever.chunks)


def test_golden_set_is_reproducible():
    assert generate(7) == generate(7)
    assert generate(7)[1] != generate(8)[1]


# The LLM generator is tested against a fake HTTP server: no key, no network.


def fake_llm(reply: str, seen: list):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def chat_pipeline(pipeline, reply, seen):
    gen = ChatGenerator("http://llm.test/v1", "test-model", "secret", client=fake_llm(reply, seen))
    return Pipeline(pipeline.retriever, gen)


def test_chat_generator_sends_passages_and_keeps_valid_citations(pipeline):
    seen = []
    r = chat_pipeline(pipeline, "The allowance is USD 85 per day [1].", seen).ask("What is the daily meal allowance?")
    body = json.loads(seen[0].content)
    assert seen[0].url == "http://llm.test/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer secret"
    assert body["temperature"] == 0 and "Per diem" in body["messages"][1]["content"]
    assert r.grounded and [c.rank for c in r.citations] == [1]


def test_chat_answer_without_citations_is_not_grounded(pipeline):
    r = chat_pipeline(pipeline, "It is probably around USD 100.", []).ask("What is the daily meal allowance?")
    assert not r.grounded and r.citations == []


def test_chat_citations_to_passages_we_never_sent_are_ignored(pipeline):
    r = chat_pipeline(pipeline, "USD 85 [1] [9].", []).ask("What is the daily meal allowance?")
    assert [c.rank for c in r.citations] == [1]


def test_chat_not_found_becomes_a_refusal(pipeline):
    r = chat_pipeline(pipeline, "NOT_FOUND", []).ask("What is the daily meal allowance?")
    assert r.answer == NOT_FOUND and not r.grounded


def test_llm_is_not_called_when_the_gate_refuses(pipeline):
    seen = []
    chat_pipeline(pipeline, "anything [1]", seen).ask("Who is the chief executive of the company?")
    assert seen == []


def test_prompt_numbers_passages_in_rank_order(pipeline):
    hits, _ = pipeline.retrieve("What is the daily meal allowance?")
    prompt = build_prompt("q?", hits)
    assert prompt.index("[1]") < prompt.index("[2]") and prompt.endswith("Question: q?")
