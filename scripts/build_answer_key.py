"""Filter officeqa_full.csv to questions whose every source doc is a 2010-2025 bulletin, download those bulletins."""
import re
from pathlib import Path

import pandas as pd

from src.download_data import DATA_DIR, download_bulletins, download_officeqa_csv

YEAR_MIN, YEAR_MAX = 2010, 2025


def _parse_files(source_files: str) -> list[str]:
    return [f.strip() for f in re.split(r"[\r\n]+", source_files) if f.strip()]


def _years_of(files: list[str]) -> list[int]:
    return sorted(int(re.search(r"_(\d{4})_", f).group(1)) for f in files)


def build_answer_key() -> pd.DataFrame:
    csv_path = download_officeqa_csv()
    df = pd.read_csv(csv_path)

    df["files"] = df["source_files"].apply(_parse_files)
    df["years"] = df["files"].apply(_years_of)

    in_range = df["years"].apply(
        lambda ys: len(ys) > 0 and all(YEAR_MIN <= y <= YEAR_MAX for y in ys)
    )
    filtered = df[in_range].copy()
    filtered["source_files"] = filtered["files"].apply(lambda fs: ";".join(fs))
    filtered["years"] = filtered["years"].apply(lambda ys: ",".join(str(y) for y in ys))
    filtered = filtered.drop(columns=["files"])

    out_path = DATA_DIR / "officeqa_filtered.csv"
    filtered.to_csv(out_path, index=False)

    all_files = sorted({f for fs in df.loc[in_range, "files"] for f in fs})
    download_bulletins(all_files)

    print(f"Filtered questions: {len(filtered)} (window {YEAR_MIN}-{YEAR_MAX})")
    print(f"Distinct bulletins downloaded: {len(all_files)}")
    print(f"Answer key written to: {out_path}")
    return filtered


if __name__ == "__main__":
    build_answer_key()
