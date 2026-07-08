"""Compute Hit Rate@5, MRR, Recall, Groundedness, Factual Accuracy (via reward.py), Hallucination Rate; write results/*.json."""
import json
import sys
from pathlib import Path
from typing import Callable

import pandas as pd

from src.generation import generate_answer
from src.judge import judge_groundedness

_REWARD_DIR = Path(__file__).resolve().parent.parent / "external" / "officeqa"
sys.path.insert(0, str(_REWARD_DIR))
from reward import score_answer  # noqa: E402 -- vendored from databricks/officeqa, not a package

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
TOLERANCE = 0.01


def _gold_files(source_files: str) -> list[str]:
    return [f.strip() for f in str(source_files).split(";") if f.strip()]


def retrieval_metrics(retrieved: list[dict], gold_files: list[str]) -> dict:
    retrieved_files = [h["source_file"] for h in retrieved]
    gold_set = set(gold_files)

    hit = 1.0 if any(f in gold_set for f in retrieved_files) else 0.0

    rr = 0.0
    for rank, f in enumerate(retrieved_files, start=1):
        if f in gold_set:
            rr = 1.0 / rank
            break

    found = len(gold_set & set(retrieved_files))
    recall = found / len(gold_set) if gold_set else 0.0

    return {"hit": hit, "rr": rr, "recall": recall}


def evaluate_system(df: pd.DataFrame, retrieve_fn: Callable[[str], list[dict]], system_name: str) -> dict:
    """retrieve_fn(question_text) -> list of retrieved chunk hits (each a dict with at least 'source_file' and 'text')."""
    per_question = []
    for _, row in df.iterrows():
        gold_files = _gold_files(row["source_files"])
        retrieved = retrieve_fn(row["question"])
        rmetrics = retrieval_metrics(retrieved, gold_files)

        gen = generate_answer(row["question"], retrieved)
        jr = judge_groundedness(gen)
        accuracy = score_answer(str(row["answer"]), gen.answer, tolerance=TOLERANCE)

        per_question.append({
            "uid": row["uid"],
            "difficulty": row["difficulty"],
            **rmetrics,
            "groundedness": jr.groundedness,
            "hallucination_rate": jr.hallucination_rate,
            "factual_accuracy": accuracy,
            "generated_answer": gen.answer,
            "gold_answer": row["answer"],
        })

    n = len(per_question)
    summary = {
        "system": system_name,
        "n_questions": n,
        "hit_rate_at_5": sum(p["hit"] for p in per_question) / n,
        "mrr": sum(p["rr"] for p in per_question) / n,
        "recall": sum(p["recall"] for p in per_question) / n,
        "groundedness": sum(p["groundedness"] for p in per_question) / n,
        "factual_accuracy": sum(p["factual_accuracy"] for p in per_question) / n,
        "hallucination_rate": sum(p["hallucination_rate"] for p in per_question) / n,
        "per_question": per_question,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{system_name}_metrics.json"
    out_path.write_text(json.dumps(summary, indent=2))
    return summary
