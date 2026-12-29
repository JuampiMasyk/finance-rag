# finance-rag

Question answering over a company's financial documents (quarterly reports, policies, vendor contracts) with retrieval augmented generation. Every answer comes with the passage it was taken from, and questions the documents cannot answer are refused instead of guessed.

It runs fully offline with no API key, so the whole thing, evals included, runs in CI. Point it at any OpenAI compatible endpoint (OpenAI, Groq, a local Ollama) to have an LLM write the answers.

## Demo

**Live demo: https://finance-rag-ft0n.onrender.com** (free hosting: if nobody used it in the last 15 minutes, the first visit takes about a minute to wake it up).

`finrag-api` also serves a small web page at `/` where you can ask questions and see the cited passages, with one click examples that include three questions it refuses and one "why" question.

![Demo page answering an invoice approval question with its source](docs/demo.png)

The page is one static HTML file with no external requests, served with a strict Content Security Policy. Text from the server is inserted as text, never as HTML.

## Why

A finance team asks the same kind of question all day: what did we sell last quarter, who has to approve this invoice, what are the terms with this vendor. The answers are in documents nobody wants to search. An LLM alone will answer confidently and get the number wrong, which in finance is worse than no answer. So this project is built around three rules:

- **Answers are grounded.** Each answer cites the passage it came from. An LLM answer that cites nothing is marked as not grounded.
- **Wrong year, wrong vendor, no answer.** "Revenue in 2023" and "revenue in 2025" differ by one token. Passages that do not mention the numbers and names in the question are dropped before generation.
- **A quarter is not the year.** The reports are quarterly, so "net income in 2025" is refused with a hint to ask for a quarter instead of quoting one quarter as the annual figure. This case was found while trying the demo page and is now covered by tests and by the golden set.
- **A figure is not a reason.** "Why did revenue grow in Q3?" is answered only with a sentence that gives a reason and mentions the subject of the question. If the documents state the number but not the cause, it says so instead of quoting the number.
- **No stale answers.** The index keeps a hash of the documents. If a document is edited, added or removed, the index is rebuilt on the next start instead of answering from the old text.
- **Quality is measured.** A golden set of 70 questions scores retrieval, answers, refusals and citations, and CI fails if any of them drops.

## How it works

```
question
   |
   v
normalise  ->  "Q3" becomes "third quarter", "sales" also searches "revenue"
   |
   v
retrieve   ->  BM25 (keywords) + vector similarity, merged with reciprocal rank fusion
   |
   v
filter     ->  drop passages that lack the numbers and proper names in the question
   |
   v
rerank     ->  order by coverage: how much of the question the passage really contains
   |
   v
gate       ->  coverage below 0.52? refuse here, the generator is never called
   |
   v
generate   ->  extractive (offline) or LLM, always with citations
```

| Piece | File | Notes |
|-------|------|-------|
| Chunking | `chunking.py` | Splits by heading, packs sentences up to 90 words, prefixes each chunk with document title and heading |
| Keyword search | `bm25.py` | Okapi BM25 written from scratch |
| Vectors | `embeddings.py` | Hashing embedder (words, word pairs, character trigrams), no model download |
| Index | `store.py` | One SQLite file with chunks and vectors, opened read only by the API. It stores a hash of the documents and is rebuilt on start when they change |
| Retrieval | `retriever.py` | `bm25`, `vector` and `hybrid` modes, coverage score |
| Generation | `generator.py` | `ExtractiveGenerator` and `ChatGenerator` behind one interface |
| Pipeline | `pipeline.py` | Filter, rerank, gate, generate |
| API | `api.py` | FastAPI: `/ask`, `/search`, `/documents`, `/examples`, `/health`, and the demo page at `/` |
| Demo page | `web/index.html` | Static page, no build step and no dependencies |

## Quick start

```bash
pip install -e ".[dev]"
finrag-index                 # builds data/index.db from data/corpus
finrag-ask "How much did the company sell in Q3 2025?"
finrag-api                   # demo page at http://127.0.0.1:8000, API docs at /docs
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Who approves an invoice above the top limit?"}'
```

```json
{
  "answer": "Invoices above USD 3,000 and up to USD 10,000 need the finance controller. Any invoice above USD 10,000 must be approved by the CFO before payment. [1]",
  "grounded": true,
  "coverage": 0.655,
  "citations": [
    {
      "rank": 1,
      "chunk_id": "accounts_payable_policy#1",
      "document": "Andina Logistics: accounts payable policy",
      "section": "Approval limits"
    }
  ]
}
```

A question outside the documents returns `"grounded": false` and no citations:

```bash
finrag-ask "How much did the company sell in Q1 2023?"
# I could not find that in the indexed documents.
```

### Use an LLM for the answers

Set three variables and restart. Retrieval, filtering and the refusal gate stay the same; only the last step changes.

```bash
export LLM_BASE_URL=http://localhost:11434/v1   # Ollama, or https://api.openai.com/v1
export LLM_MODEL=llama3.1
export LLM_API_KEY=...                          # not needed for Ollama
```

The model is told to answer only from the numbered passages, cite them, and reply `NOT_FOUND` otherwise. Citations to passages that were never sent are discarded.

### Docker

```bash
docker build -t finance-rag .
docker run -p 8000:8000 finance-rag
```

## Evals

```bash
python evals/run_evals.py            # add --verbose to list every failed question
```

```
Golden set: 52 answerable, 10 unanswerable

retrieval         hit@1   hit@3     mrr
bm25               0.91    1.00    0.94
vector             0.82    0.96    0.90
hybrid             0.84    1.00    0.92
hybrid+rerank      1.00    1.00    1.00

answers (hybrid retrieval with rerank, extractive generator)
  answer_match  0.96
  citation      0.98
  false_refusal 0.02
  refusal       1.00
```

| Metric | Meaning | CI threshold |
|--------|---------|--------------|
| `hit@3` | The expected section is among the first three passages | 0.90 or more |
| `answer_match` | The answer contains every expected value | 0.80 or more |
| `citation` | The first citation is the expected section | 0.85 or more |
| `refusal` | Unanswerable questions that were refused | 0.90 or more |
| `false_refusal` | Answerable questions refused by mistake | 0.10 or less |

### What the numbers do and do not say

- The corpus is small (8 documents, 42 chunks) and synthetic. These scores show the pipeline works end to end, not how it would do on thousands of real filings.
- The questions are paraphrased on purpose ("how much did the company sell" for a document that says "total revenue"), and fourteen of them have no answer in the corpus, including near misses such as the right metric for a year that is not covered.
- The coverage threshold (0.52) and the synonym list were tuned on this same golden set, so the refusal numbers are optimistic. The margin is thin: the lowest answerable question scores 0.54 and the highest unrelated one 0.50, and adding four passages to the corpus was enough to move one across the old threshold of 0.5. On new documents, expect to retune both.
- Raw retrieval hit@1 is lower than it looks useful: for a "why" question plain search ranks the passage with the figure above the passage with the reason. The rerank step puts the passage that explains first.
- Plain hybrid retrieval scores below BM25 here. The hashing embedder matches word forms, not meaning, so on a corpus full of exact figures and names it adds little. The filter and rerank steps are what bring hit@1 to 1.00. A neural embedder plugs into the same `Embedder` interface.

The corpus and the golden set are generated by the same seeded script (`finrag-seed`), so the expected answers are correct by construction and CI checks that the committed files match the generator.

## Tests

```bash
pytest -q        # 77 tests
ruff check . && ruff format --check .
```

The LLM generator is tested against a fake HTTP server, so the suite needs no key and no network. Among other things the tests check that an answer without citations is not treated as grounded, and that the LLM is never called when the gate refuses.

## Project layout

```
src/finance_rag/   library, API and command line tools
data/corpus/       the synthetic documents (markdown)
evals/             golden set and eval runner
tests/             unit, pipeline and API tests
```

## How this was built

Built with AI assisted development (Claude Code). I defined the scope, the evaluation criteria and the quality gates, and reviewed and tested every change.

## License

MIT
