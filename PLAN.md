# Technical Implementation Plan

## Step 0 — Data Access Check (done)
HF dataset access confirmed. `officeqa_full.csv` has 246 rows spanning 1939–2025.
Treasury Bulletins are **quarterly** (Mar/Jun/Sep/Dec), not monthly.

## Year Window Decision (done)
A strict 2022–2025 filter (all of a question's source docs inside that range)
yields only **3** questions — one retrieval miss swings Hit Rate by 33%, too
noisy to demonstrate anything. Many questions in this benchmark are explicit
cross-year comparisons, so the eligible-question count grows with the window:

| Window | Questions (all source docs in range) | Distinct bulletins needed |
|---|---|---|
| 2022–2025 | 3 | 3 |
| 2015–2025 | 17 | 22 |
| 2010–2025 | 40 | 40 |

**Decision: 2010–2025, 40 questions, 40 distinct bulletins.** Embedding 40 docs
locally is trivial; the real cost is 2x more Claude generation/judge calls than
the 17-question option, judged an acceptable tradeoff for materially more
stable metrics. This also satisfies the assignment's "explore more years →
production grade" suggestion.

## Step 1 — Data Acquisition & Answer Key
- `src/download_data.py` pulls `officeqa_full.csv` and, given a list of
  filenames, the corresponding `.txt` bulletins from
  `huggingface.co/datasets/databricks/officeqa`.
- `scripts/build_answer_key.py` filters `officeqa_full.csv` to rows whose
  **every** `source_files` entry is a bulletin from 2010–2025 →
  `data/officeqa_filtered.csv`, then downloads exactly the distinct bulletins
  those 40 rows reference into `data/raw/<year>/`. A filtering bug here
  silently invalidates every downstream metric — verify row/file counts
  before moving on.

## Step 2 — Chunking Strategy
- **Baseline**: fixed-size chunks (512 tokens, no overlap), no metadata beyond
  a raw doc ID.
- **Engineered**: 512-token chunks with ~50–100 token overlap, boundaries
  adjusted to avoid splitting mid-table, each chunk tagged `year`/`month`
  parsed from the `treasury_bulletin_{YEAR}_{MONTH_NUM}` filename.
- Document the exact parameters used in the final writeup — the assignment
  asks for this explicitly.

## Step 3 — Vector Store (ChromaDB)
- Two collections: `treasury_baseline` (metadata present but unused at query
  time) and `treasury_engineered` (metadata-filtered).
- Same embedding model for both (`sentence-transformers/all-MiniLM-L6-v2`),
  so chunking/metadata — not embedding choice — is the variable under test.

## Step 4 — Retrieval
- Baseline: plain `top_k=5` similarity search, no filters.
- Engineered: parse `Year`/`Month` from the question or its answer-key row,
  pass as a Chroma `where` filter, `top_k=5`.

## Step 5 — Generation
- Claude answers strictly from the retrieved top-5 chunks, prompted to cite
  which chunk backs each claim (needed for groundedness scoring in Step 6).
- Identical generation logic for both systems — only the retrieved context
  differs between them.

## Step 6 — Evaluation Harness
- **Hit Rate@5**: gold source doc present in top-5 retrieved / total queries.
- **MRR**: mean of `1 / rank_of_first_correct_doc` across queries.
- **Recall**: relevant snippets retrieved / total relevant snippets known for
  that question.
- **Groundedness**: Claude-as-judge splits the generated answer into claims,
  checks each against the retrieved context → supported / total claims.
- **Factual Accuracy**: reuse `external/officeqa/reward.py`'s fuzzy numeric
  matcher (±1% tolerance) against the `answer` column in the filtered CSV —
  don't write a new comparator.
- **Hallucination Rate**: fabricated (unsupported) claims / total claims.
- `src/evaluate.py` writes `results/baseline_metrics.json` and
  `results/engineered_metrics.json`.

## Step 7 — Scorecard & Reflection
Scorecard table and three reflection questions, written directly into the
course Discussion Board post from the two metrics JSON files (not kept as a
repo file).

## Step 8 — Publish
`coursGenAI` is not currently a git repo. Before pushing, confirm with the
user whether to `git init` just `financial-rag-challenge/` as its own repo or
the whole `coursGenAI` tree — pushing is a shared/hard-to-reverse action, so
this is a separate confirmation, not an automatic step. Once pushed, include
the repo link in the Discussion Board post (posting itself is a manual action
for the user).
