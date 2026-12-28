"""Answer generation: an offline extractive generator and an optional LLM one."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol

import httpx

from .retriever import Hit
from .text import asks_why, query_terms, reason_sentences, split_sentences, tokenize

NOT_FOUND = "I could not find that in the indexed documents."


@dataclass(frozen=True)
class Answer:
    text: str
    used: list[int]  # ranks (1 based) of the hits the answer relies on
    grounded: bool


class Generator(Protocol):
    name: str

    def generate(self, question: str, hits: list[Hit]) -> Answer: ...


class ExtractiveGenerator:
    """Returns the sentence that best matches the question, copied from the top passages.

    No model involved, so it cannot invent a number: every word of the answer is in a source.
    """

    name = "extractive"

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def generate(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(NOT_FOUND, [], False)
        top = hits[0]
        # Terms already in the heading pick the passage, not the sentence, so they are left out here.
        heading_text = f"{top.chunk.title} {top.chunk.section}"
        heading = set(tokenize(heading_text))
        terms = {t: alt for t, alt in query_terms(question).items() if not alt & heading}
        sentences = split_sentences(top.chunk.text)
        if asks_why(question):
            # A figure does not answer "why": quote only sentences that give a reason.
            sentences = reason_sentences(question, top.chunk.text, heading_text) or sentences
        scored = []
        for position, sentence in enumerate(sentences):
            present = set(tokenize(sentence))
            overlap = sum(1 for alternatives in terms.values() if alternatives & present)
            has_figure = 0.5 if re.search(r"\d", sentence) else 0.0
            scored.append((overlap + has_figure, -position, sentence))
        scored.sort(reverse=True)
        best = [s for i, s in enumerate(scored[: self.max_sentences]) if i == 0 or s[0] >= max(1.0, scored[0][0])]
        best.sort(key=lambda s: -s[1])  # back to document order
        return Answer(" ".join(s[2] for s in best) + " [1]", [1], True)


SYSTEM_PROMPT = (
    "You answer questions about a company's financial documents. Use only the numbered passages. "
    "Cite the passages you used as [1], [2]. Keep figures exactly as written. "
    "If the passages do not contain the answer, reply with exactly NOT_FOUND."
)


def build_prompt(question: str, hits: list[Hit]) -> str:
    passages = "\n\n".join(f"[{h.rank}] {h.chunk.title} > {h.chunk.section}\n{h.chunk.text}" for h in hits)
    return f"Passages:\n{passages}\n\nQuestion: {question}"


class ChatGenerator:
    """Calls any chat completions endpoint that follows the OpenAI format (OpenAI, Groq, Ollama, etc)."""

    name = "chat"

    def __init__(self, base_url: str, model: str, api_key: str = "", client: httpx.Client | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key = model, api_key
        self.client = client or httpx.Client(timeout=60)

    @classmethod
    def from_env(cls) -> ChatGenerator:
        return cls(os.environ["LLM_BASE_URL"], os.environ["LLM_MODEL"], os.environ.get("LLM_API_KEY", ""))

    def generate(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(NOT_FOUND, [], False)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, hits)},
            ],
        }
        response = self.client.post(self.url, json=payload, headers=headers)
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"].strip()
        if "NOT_FOUND" in text:
            return Answer(NOT_FOUND, [], False)
        valid = {h.rank for h in hits}
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)} & valid)
        # An answer that cites nothing we gave it is not grounded, whatever it says.
        return Answer(text, used, bool(used))


def generator_from_env() -> Generator:
    return ChatGenerator.from_env() if os.environ.get("LLM_BASE_URL") else ExtractiveGenerator()
