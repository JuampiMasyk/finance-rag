"""Split markdown documents into chunks that keep their heading context."""

from __future__ import annotations

from dataclasses import dataclass

from .text import split_sentences


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    section: str
    text: str
    position: int

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#{self.position}"

    @property
    def search_text(self) -> str:
        """Text used for retrieval: the body prefixed with where it comes from.

        A section that says "Total revenue was USD 4.8 million" is useless on its own.
        Prefixing the document title and the heading tells the retriever which quarter it is.
        """
        return f"{self.title}. {self.section}. {self.text}"


def parse_markdown(doc_id: str, markdown: str) -> tuple[str, list[tuple[str, str]]]:
    """Return the document title and its (section heading, body) pairs."""
    title, sections, heading, body = doc_id, [], "Overview", []
    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if body and " ".join(body).strip():
                sections.append((heading, " ".join(body).strip()))
            heading, body = line[3:].strip(), []
        elif line.strip():
            body.append(line.strip())
    if body and " ".join(body).strip():
        sections.append((heading, " ".join(body).strip()))
    return title, sections


def window(sentences: list[str], max_words: int, overlap: int) -> list[str]:
    """Greedy sentence packing with a sentence overlap between consecutive windows."""
    if overlap < 0 or max_words <= 0:
        raise ValueError("max_words must be positive and overlap cannot be negative")
    out, current, count = [], [], 0
    for sentence in sentences:
        words = len(sentence.split())
        if current and count + words > max_words:
            out.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            count = sum(len(s.split()) for s in current)
        current.append(sentence)
        count += words
    if current:
        out.append(" ".join(current))
    return out


def chunk_document(doc_id: str, markdown: str, max_words: int = 90, overlap: int = 1) -> list[Chunk]:
    title, sections = parse_markdown(doc_id, markdown)
    chunks: list[Chunk] = []
    for heading, body in sections:
        for piece in window(split_sentences(body), max_words, overlap):
            chunks.append(Chunk(doc_id, title, heading, piece, len(chunks)))
    return chunks
