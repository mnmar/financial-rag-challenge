# Financial RAG Challenge

Self-discovery lab: build a RAG system that answers questions about U.S. Treasury
Bulletins, first as a naive **Baseline**, then as an **Engineered** version, and
prove the improvement with retrieval and generation metrics.

## What's expected

1. **Get the data**: `.txt` (Markdown) Treasury Bulletins and the `officeqa_full.csv`
   answer key from the [OfficeQA dataset](https://huggingface.co/datasets/databricks/officeqa)
   ([code repo](https://github.com/databricks/officeqa)), filtered to 2010–2025.
2. **Build an answer key**: filter `officeqa_full.csv` to only the questions whose
   *every* source document falls in 2010–2025 — this is the ground truth for every
   metric below. (A strict 2022–2025 filter only yields 3 questions — too few for
   any metric to be meaningful; 2010–2025 yields 40, still a small student-project
   scale but statistically usable. See `PLAN.md` for the full reasoning.)
3. **Build two RAG systems** over the same data:
   - **Baseline**: naive fixed-size chunking, no metadata, plain top-5 similarity search.
   - **Engineered**: table-aware chunking, chunks tagged with `Year`/`Month` metadata,
     retrieval filtered by that metadata.
4. **Score both systems at K=5**:
   - Retriever: Hit Rate@5, MRR, Recall.
   - Generator: Groundedness, Factual Accuracy (±1%), Hallucination Rate.
5. **Publish the work**: push this repo to GitHub, then post the scorecard, repo
   link, and reflection answers to the course Discussion Board — **that post is
   the actual deliverable**, not the code.

See [`PLAN.md`](./PLAN.md) for the step-by-step technical plan and
[`specs/PRD.md`](./specs/PRD.md) for the full assignment brief.

## Status

Pipeline complete and run end-to-end (Steps 0-7 of `PLAN.md`). Results:

| Metric | Baseline | Engineered |
|---|---|---|
| Hit Rate (K=5) | 23% | 57% |
| MRR | 0.12 | 0.26 |
| Recall | 15% | 42% |
| Groundedness | 100% | 100% |
| Factual Accuracy | 3% | 3% |
| Hallucination Rate | 0% | 0% |

Remaining: push to GitHub and post the scorecard + reflection to the Discussion Board.
