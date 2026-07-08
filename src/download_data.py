"""Pull officeqa_full.csv and specific Treasury Bulletin .txt files from the Hugging Face OfficeQA dataset."""
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

REPO_ID = "databricks/officeqa"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"

load_dotenv()


def _token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set in .env")
    return token


def download_officeqa_csv() -> Path:
    """Download officeqa_full.csv, return the local path under data/."""
    cached = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename="officeqa_full.csv",
        token=_token(),
    )
    dest = DATA_DIR / "officeqa_full.csv"
    shutil.copy(cached, dest)
    return dest


def download_bulletin(filename: str) -> Path:
    """Download one treasury_bulletin_{YEAR}_{MONTH}.txt, return its local path under data/raw/<year>/."""
    year = filename.split("_")[2]
    cached = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=f"treasury_bulletins_parsed/transformed/{filename}",
        token=_token(),
    )
    dest_dir = RAW_DIR / year
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    shutil.copy(cached, dest)
    return dest


def download_bulletins(filenames: list[str]) -> list[Path]:
    """Download a list of bulletin filenames, skipping ones already present locally."""
    paths = []
    for name in sorted(set(filenames)):
        year = name.split("_")[2]
        dest = RAW_DIR / year / name
        if dest.exists():
            paths.append(dest)
            continue
        paths.append(download_bulletin(name))
    return paths
