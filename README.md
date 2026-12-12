# Dalil — evidence-grounded Arabic/English RAG

[![CI](https://github.com/MuaazEid/dalil/actions/workflows/ci.yml/badge.svg)](https://github.com/MuaazEid/dalil/actions/workflows/ci.yml)

Dalil (دليل, Arabic for "guide" and "evidence") is a local retrieval-augmented generation system for
Arabic and English documents. It answers only from a pinned corpus, cites the
exact chunk behind every claim, verifies those claims before showing them, and
ships with a gold-labeled evaluation harness so quality is measured rather than
asserted.

Python standard library + SQLite FTS5. Runs fully local with Ollama (`bge-m3` for
embeddings, `qwen2.5:7b` for generation), or with no GPU at all through any
OpenAI-compatible API (see "Run without a GPU").

## Try it in 60 seconds (no GPU, no API key)

```bash
git clone https://github.com/MuaazEid/dalil && cd dalil
python -m venv .venv && source .venv/bin/activate
pip install -e ".[pdf]"
dalil --embedder hashing ingest --reset
dalil --embedder hashing --backend extractive serve
```

Open http://127.0.0.1:8000 and ask a question. This demo copies the best-matching sentence
from the sources, so it shows the interface and the verification, not model quality.
Plug in a real model with `--backend groq`, `--backend openrouter` or Ollama (below).

![Dalil web UI answering a question with its source](docs/ui-answered.png)

## The problem

Arabic RAG demos usually fail in quiet ways:

- Normalization is skipped, so `محطة` does not match `محطه`, `أ` does not match
  `ا`, and diacritics split tokens. Retrieval looks fine in English and silently
  degrades in Arabic.
- The model is trusted to quote sources. A 7B model will happily turn "six
  lines" into "seven lines" while citing the correct chunk.
- There is no evaluation, so "it works" means three cherry-picked examples.

Dalil treats both retrieval and generation as measurable components: Arabic-aware
indexing on one side, sentence-level claim verification on the other, and a
50-question labeled test set over the whole pipeline.

## Results (held-out test split)

> These numbers were measured on the first Wikipedia snapshot (585 chunks) and before
> the stricter rule that withholds an answer when any sentence is unsupported. A re-run
> on the committed snapshot (584 chunks) is pending.

Corpus: 10 Wikipedia documents (6 Arabic, 4 English); the revision
each was materialized at is recorded in the manifest.
Generation: `qwen2.5:7b`, top-k 5. Full report:
[`reports/e2e-test-final.md`](reports/e2e-test-final.md).

### Retrieval

| mode | recall@5 | MRR | nDCG@5 | recall@10 |
|---|---|---|---|---|
| hybrid (BM25 + bge-m3, RRF) | **0.950** | **0.792** | **0.833** | **1.000** |
| lexical (BM25 only) | 0.900 | 0.664 | 0.722 | 0.900 |

### End-to-end answers (20 answerable + 5 unanswerable)

| metric | result |
|---|---|
| answer accuracy (gold fact present) | **0.950** (19/20) |
| false abstention on answerable questions | 0.050 (1/20) |
| answers fully grounded in their citations | 0.950 |
| abstention on unanswerable questions | **1.000** (5/5) |
| citation validity among answered questions | **1.000** |
| latency p50 / p95 | 8.14 s / 9.10 s |

The single failure is a retrieval miss, not a hallucination: the question asks
for Khartoum's area (`مساحة`), while the source chunk says `مساحتها` ("its
area"). Arabic morphology defeats the lexical index at k=5; the model
correctly abstains instead of guessing, and hybrid recall@10 is 1.000.

An earlier run, before the citation parser understood grouped markers such as
`[S1, S2]`, scored 0.500 accuracy while every answer was actually supported.
That report is kept as
[`reports/e2e-test-before-citation-fix.md`](reports/e2e-test-before-citation-fix.md);
fixing the parser and re-running the same test split produced 0.950.

## Architecture

```
question
   │
   ▼
┌──────────────────────────────────────────────────────────────┐
│ Hybrid retrieval                                             │
│  BM25 (SQLite FTS5, Arabic-folded) ─┐                        │
│  dense (bge-m3, 1024-d cosine) ─────┴─► RRF (k=60) ─► top-k │
└──────────────────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────────────────┐
│ Grounded generation (qwen2.5:7b, temperature 0)              │
│  strict prompt: numbered sources, [S#] after every claim,    │
│  exact numbers, INSUFFICIENT_EVIDENCE when unsupported       │
└──────────────────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────────────────┐
│ Verification — the model is an untrusted writer              │
│  citation IDs exist?                                         │
│  sentence content overlaps the chunk it cites?               │
│  every number in the claim appears in that chunk?            │
│  trailing citation-only sentences attached to their claim?   │
└──────────────────────────────────────────────────────────────┘
   │                  │                         │
   ▼                  ▼                         ▼
ANSWERED          one repair round         UNGROUNDED / INSUFFICIENT
(citations)       (same checks)            (answer withheld)
```

Key decisions:

- **Arabic normalization before indexing**: NFKC, harakat and tatweel removal,
  alef/yaa/taa-marbuta folding, Arabic-Indic digits, Arabic punctuation.
  The original text is stored untouched for display and citation.
- **Heading-aware chunking** with sentence overlap, stable IDs
  (`doc_id:NNNN`), dedupe, and size limits.
- **RRF instead of score blending**: BM25 and cosine scores live on different
  scales; rank fusion needs no per-corpus calibration and degrades cleanly when
  one signal is missing.
- **Numeric consistency check**: lexical overlap alone accepts "seven lines"
  when the source says "six"; digits and Arabic/English number words are
  compared against the cited chunk.
- **Abstention is a first-class status** (`INSUFFICIENT`, `UNGROUNDED`), not a
  sentence appended to a confident answer.
- **One repair round**: if verification fails, the model is shown the rejection
  reason and asked once to rewrite. The repaired answer must pass the same
  checks; otherwise the original rejection stands.
- **Deterministic offline embedder** (`HashingEmbedder`) for unit tests: every
  test runs without Ollama. Live-model behavior is tested separately.

## Corpus and evaluation design

`dalil/examples/corpus/` holds 10 Wikipedia articles fetched by
[`scripts/fetch_corpus.py`](scripts/fetch_corpus.py); each document's URL,
revision, timestamp and CC BY-SA 4.0 license are recorded in
[`dalil/examples/corpus/manifest.json`](dalil/examples/corpus/manifest.json). The article text is not
committed (it is CC BY-SA data, not code); the fetch script materializes it.
The manifest records the revision each document was materialized at, so the
committed reports stay pinned to a known snapshot. The TextExtracts API serves
current plaintext even for an explicit revision id, so the script cannot
re-download old text; instead it prints a `DRIFT` line when a recorded revision
has moved, which is the signal to re-run `dalil validate` before trusting the
gold labels.

[`dalil/examples/eval/questions.jsonl`](dalil/examples/eval/questions.jsonl) contains 50 hand-written
questions: 40 answerable across Arabic and English, 10 unanswerable (the
corpus genuinely lacks the fact). Every answerable question carries one or more
verbatim evidence quotes. The dataset is validated against the corpus before
any evaluation runs:

```bash
dalil validate
# dataset OK: 50 questions (dev 25, test 25), 10 unanswerable
```

Labels are split 25 dev / 25 test; all numbers above are from the untouched
test split. Metrics: recall@k, MRR, nDCG@k, evidence coverage, answer accuracy
(normalized gold containment, date-order aware), false abstention, full
grounding, unanswerable abstention, citation validity, and latency.

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) with:
  - `ollama pull bge-m3` (multilingual embeddings)
  - `ollama pull qwen2.5:7b` (generation)
- ~6 GB VRAM recommended; it also runs on CPU, slower.

No Python runtime dependencies.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"

ollama pull bge-m3
ollama pull qwen2.5:7b

dalil ingest                     # build data/dalil.db from the committed corpus snapshot
dalil ask "كم عدد محطات مترو الرياض؟" -k 5 --show-sources
dalil eval --split test -k 5 --generate \
    --json-out reports/e2e-test-final.json \
    --md-out  reports/e2e-test-final.md
```

Tests:

```bash
pytest -m "not live"           # 121 tests, no Ollama needed
DALIL_LIVE=1 pytest -m live    # 1 end-to-end test against the real models
```

## Usage

```bash
dalil ingest [--force] [--reset] [--max-chars 900]
dalil search "Riyadh Metro opening" -k 5 [--lang en] [--mode hybrid|lexical] [--json]
dalil ask "متى افتتح مترو الرياض؟" -k 5 [--show-sources] [--json]
dalil validate
dalil eval --split test|dev|all -k 5 [--modes hybrid,lexical] [--generate] \
    [--support-threshold 0.6] [--json-out FILE] [--md-out FILE]
dalil stats
```

Exit codes: `0` success, `3` no hits / abstained, `1` invalid dataset.

Example — the verifier refusing a wrong number instead of presenting it:

```
$ dalil ask "كم عدد محطات مترو الرياض؟" -k 5
[UNGROUNDED] يضم مترو الرياض 85 محطة، منها 8 محطات رئيسة تربط الخطوط السبعة بعضها [S1].
grounding: 0.00 (0/1 sentences)
exit code 3
```

The model copied 85 and 8 but invented "seven lines" where the source says
"six"; the numeric check rejects the whole sentence. This is the intended
behavior, and it is covered by a live test that asserts the pipeline invariant:
an answer is either verified as grounded or withheld.

A grounded run:

```
$ dalil ask "ما إجمالي طول شبكة مترو الرياض؟" -k 5
[ANSWERED] إجمالي طول شبكة مترو الرياض يبلغ 176 كيلومتراً [S1, S2, S3, S4].
grounding: 1.00 (1/1 sentences)
```

## Layout

| Path | Role |
|---|---|
| `dalil/text.py` | Arabic/English normalization, tokenization, chunking |
| `dalil/store.py` | SQLite schema, FTS5 index, vectors, ingest/search |
| `dalil/embed.py` | Ollama and deterministic hashing embedders |
| `dalil/retrieve.py` | BM25 + dense + RRF hybrid retrieval |
| `dalil/generate.py` | prompt construction, citation parsing, claim verification |
| `dalil/pipeline.py` | retrieve → generate → verify → repair/abstain |
| `dalil/evaluate.py` | dataset validation, metrics, report rendering |
| `dalil/engine.py` | `Engine` Python API, backend selection |
| `dalil/loaders.py` | TXT, MD, DOCX, PDF readers for `dalil ingest <folder>` |
| `dalil/web.py`, `dalil/ui.html` | web UI (`dalil serve`) |
| `dalil/cli.py` | `dalil` command line |
| `scripts/fetch_corpus.py` | Wikipedia corpus fetch with revision recording |
| `dalil/examples/eval/questions.jsonl` | 50 gold-labeled questions |
| `reports/` | measured evaluation reports |
| `tests/` | 122 tests (121 offline + 1 live) |

## Known limitations

- **Corpus is small and encyclopedic.** Ten documents are enough to measure the
  mechanics honestly, not to claim open-domain coverage. Numbers will change on
  a different corpus; the harness is the reusable part.
- **One retrieval miss at k=5** (`مساحة` vs `مساحتها`). No Arabic stemmer or
  reranker is applied yet; recall@10 is 1.000, and the pipeline abstains rather
  than hallucinating when the evidence is missing.
- **Lexical verification, not entailment.** The support check is content-word
  overlap plus numeric consistency. It catches wrong numbers and unrelated
  citations, but it can reject a valid paraphrase or accept a claim that
  reuses the source's words incorrectly. A cross-encoder entailment check is
  the natural next step.
- **Answer accuracy is strict containment** of a gold fact, with date-order
  normalization. "22.5 billion" and "$22.5B" match; a correct answer phrased
  around the fact may not.
- **Latency is local-model latency**: p50 ~8 s per question on a 6 GB RTX 4050.
  Ingestion took 8.2 s warm and 188 s on a cold model load for 585 chunks.
- **Live test is a contract test.** It asserts "verified or withheld", not that
  a 7B model is always right; accuracy is measured by `dalil eval`.
- **The web UI does not stream.** It shows the full verified answer at once, because
  an answer is only shown after verification passes.

## License

Code: MIT. Corpus files: CC BY-SA 4.0, attribution in `dalil/examples/corpus/manifest.json`.


## Run without a GPU

Dalil talks to any OpenAI-compatible chat endpoint. Retrieval uses the built-in
hashing embedder, so nothing needs to run locally.

```bash
export GROQ_API_KEY=...            # or OPENROUTER_API_KEY
dalil --embedder hashing ingest --reset
dalil --embedder hashing --backend groq ask "How many lines does the Riyadh Metro have?" --show-sources
```

Backends: `ollama` (default), `groq`, `openrouter`, `local` (llama.cpp / vLLM / LM Studio
at `http://localhost:8080/v1`, pass `--model`), and `openai` with `--api-base` and
`--api-key-env`. Answers still pass through citation and number verification, whatever
the model.

## Use your own documents

Index a folder of `.txt`, `.md`, `.docx` and `.pdf` files (PDF needs `pip install dalil[pdf]`;
scanned PDFs without a text layer are skipped with a message):

```bash
dalil --embedder hashing ingest ./my_docs
dalil --embedder hashing --backend groq ask "ما مدة فترة الإشعار؟" --show-sources
```

Or from Python:

```python
from dalil import Engine

with Engine("my.db", embedder="hashing", backend="groq") as eng:
    eng.add_folder("./my_docs")
    result = eng.ask("What is the notice period?")
    print(result.status.value, result.answer)
```

## Install and run with Docker

```bash
docker build -t dalil .
docker run --rm -v dalil-data:/data dalil ingest --reset
docker run --rm -v dalil-data:/data -e GROQ_API_KEY dalil --backend groq ask "How many lines does the Riyadh Metro have?"
```

The image uses the built-in hashing embedder, so it needs no GPU and no Ollama. The
evaluation numbers above come from Ollama runs (`bge-m3` + `qwen2.5:7b`) on a local machine.
The wheel includes the demo corpus and gold set. Dalil stores its default SQLite database at `data/dalil.db` relative to the current working directory; use `--db` to pick a different path.

## Web UI

```bash
dalil --embedder hashing ingest --reset
dalil --embedder hashing --backend extractive serve   # offline demo, no model needed
# or with a real model: dalil --backend groq serve  /  dalil serve  (Ollama)
```

Open http://127.0.0.1:8000. You get the answer with clickable `[S1]` chips that open the exact
source passage with the matching words highlighted, a status badge (ANSWERED, ABSTAINED,
REJECTED) and a per-sentence verification list. Arabic is rendered right-to-left automatically.
Links like `/?q=your+question` run the question on load.

When a model writes a wrong number, Dalil withholds the answer and shows why:

![A wrong number is rejected](docs/ui-rejected.png)

![Arabic question, answered from the source](docs/ui-arabic.png)

The `extractive` backend only copies the best-matching sentence from the sources. It exists so
the demo runs offline; use a real model for natural answers.
