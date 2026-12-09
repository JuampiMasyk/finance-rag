import pytest

from finance_rag.chunking import chunk_document, parse_markdown, window

DOC = """# Policy

## First
One sentence here. Another sentence here.

## Second
Only one.
"""


def test_parse_markdown_returns_title_and_sections():
    title, sections = parse_markdown("policy", DOC)
    assert title == "Policy"
    assert [h for h, _ in sections] == ["First", "Second"]


def test_document_without_headings_gets_a_default_section():
    title, sections = parse_markdown("notes", "Just some text.")
    assert title == "notes"
    assert sections == [("Overview", "Just some text.")]


def test_chunks_have_stable_ids_and_heading_context():
    chunks = chunk_document("policy", DOC)
    assert [c.chunk_id for c in chunks] == ["policy#0", "policy#1"]
    assert chunks[1].search_text == "Policy. Second. Only one."


def test_long_sections_are_split_with_overlap():
    sentences = [f"Sentence number {i} has six words." for i in range(10)]
    pieces = window(sentences, max_words=18, overlap=1)
    assert len(pieces) > 1
    assert pieces[1].startswith(sentences[2])  # last sentence of the first window is repeated


def test_window_never_loses_a_sentence():
    sentences = [f"Item {i}." for i in range(25)]
    joined = " ".join(window(sentences, max_words=7, overlap=0))
    assert all(s in joined for s in sentences)


def test_window_rejects_bad_settings():
    with pytest.raises(ValueError):
        window(["a."], max_words=0, overlap=0)
