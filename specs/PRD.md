# Assignment Brief — Self Discovery Lab: The Financial RAG Challenge

Data source: [Databricks OfficeQA GitHub](https://github.com/databricks/officeqa) /
[Hugging Face dataset](https://huggingface.co/datasets/databricks/officeqa)

## 1. The Goal
Build a system that searches through U.S. Treasury records to answer financial
questions. Start with a Baseline (simple, unoptimized) and then an Engineered
version, to see how technical choices improve the metrics.

## 2. Setup
- **Data format**: `.txt` (Markdown) files — chosen for a faster start.
- **Timeframe**: minimum 4 recent years suggested (e.g. 2022–2025); actually using
  2010–2025 because a strict 2022–2025 filter only yields 3 answerable questions
  in `officeqa_full.csv` (too few for stable metrics) — see `PLAN.md`.
- **Answer key**: `officeqa_full.csv`, filtered to the chosen years.

## 3. The Technical Stack
- Vector Database: ChromaDB.
- Metadata (required): tag chunks with Year and Month; describe how these tags
  are used to filter search.
- Chunking Strategy: describe how the text is split (e.g. "512-token overlap").

## 4. Success Metrics & Formulas (K=5, report for both Baseline and Engineered)

### Set A: Search Metrics (the Retriever)
| Metric | Formula | Meaning |
|---|---|---|
| Hit Rate@5 | (Correct docs found in Top 5) / (Total Queries) | Did the search find the right page? |
| MRR | Average of (1 / Rank of first correct doc) | Did the best answer appear at the top? |
| Recall | (Relevant snippets found) / (Total relevant snippets in DB) | Did you find all necessary info? |

### Set B: Answer Metrics (the Generator)
| Metric | Formula | Meaning |
|---|---|---|
| Groundedness | (Claims supported by source) / (Total claims made by AI) | Did the AI stick to the text? |
| Factual Accuracy | (Correct answers) / (Total questions) | Does it match the CSV (±1%)? |
| Hallucination Rate | (Fabricated claims) / (Total claims) | Did the AI make up numbers? |

## 5. Discussion Board Submission
Name, Recent Years Used, GitHub link to the work, Part 1 scorecard table
(Baseline vs Engineered), Part 2 reflection:
1. The Bottleneck — retriever or generator failure, and which metric shows it.
2. The Metadata Fix — how Year/Month metadata changed retrieval vs generation scores.
3. Scaling Insight — first pipeline component to break scaling from 4 years to
   the full 1939–2025 archive.

## Learning Objectives
- Smart organizing: chunking strategy matters as much as model choice.
- The "Librarian" vs "the Student": distinguishing retrieval failures from
  generation failures.
- Data integrity: metadata keeps the AI on track.
- The power of a baseline: can't claim "good" without a comparison point.
- Thinking at scale: what works for 4 years may break at 80 years.
