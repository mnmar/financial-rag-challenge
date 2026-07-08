"""End-to-end Engineered run: chunk with metadata, index, filter+retrieve, generate, evaluate."""
from pathlib import Path

import pandas as pd

from src.chunking import chunk_engineered, load_bulletin_text
from src.evaluate import evaluate_system
from src.query_parsing import extract_years
from src.vectorstore import build_collection, get_client, query_engineered

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    df = pd.read_csv(DATA_DIR / "officeqa_filtered.csv")

    files = sorted((DATA_DIR / "raw").glob("*/*.txt"))
    chunks = []
    for f in files:
        text = load_bulletin_text(f)
        chunks.extend(chunk_engineered(text, f.name))

    client = get_client()
    collection = build_collection(client, "treasury_engineered", chunks)

    def retrieve_fn(question: str):
        years = extract_years(question)
        return query_engineered(collection, question, years=years, top_k=5)

    summary = evaluate_system(df, retrieve_fn, "engineered")
    print(
        f"Engineered: Hit Rate@5={summary['hit_rate_at_5']:.2f} MRR={summary['mrr']:.2f} "
        f"Recall={summary['recall']:.2f} Groundedness={summary['groundedness']:.2f} "
        f"Factual Accuracy={summary['factual_accuracy']:.2f} "
        f"Hallucination={summary['hallucination_rate']:.2f}"
    )


if __name__ == "__main__":
    main()
