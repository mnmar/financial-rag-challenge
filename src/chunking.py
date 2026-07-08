"""Baseline (fixed-size, no metadata) and Engineered (overlap + Year/Month tagged) chunking strategies.

Both use the all-MiniLM-L6-v2 tokenizer to measure/window by real token count (via
offset_mapping), then slice the ORIGINAL text by character offsets rather than
decoding token ids back to text -- decoding through a BERT WordPiece tokenizer is
lossy (lowercases, mangles punctuation/table formatting), which would corrupt the
chunk text handed to the generator.

Chunk size is 256 tokens, not 512: all-MiniLM-L6-v2's max_seq_length is 256, so a
512-token chunk would be silently truncated in half at embedding time regardless
of chunking strategy. 256 is the largest chunk size the embedding model actually
sees in full.
"""
import bisect
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from transformers import AutoTokenizer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_TOKENS = 256
OVERLAP_TOKENS = 40

_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
_FILENAME_RE = re.compile(r"treasury_bulletin_(\d{4})_(\d{2})")
_BLANK_LINE_RE = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    text: str
    source_file: str
    chunk_index: int
    year: Optional[int] = None
    month: Optional[int] = None


def load_bulletin_text(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def year_month_from_filename(filename: str) -> tuple[int, int]:
    m = _FILENAME_RE.search(filename)
    if not m:
        raise ValueError(f"filename does not match treasury_bulletin_YYYY_MM pattern: {filename}")
    return int(m.group(1)), int(m.group(2))


def _offsets(text: str) -> list[tuple[int, int]]:
    encoding = _tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    return encoding["offset_mapping"]


def chunk_baseline(text: str, source_file: str) -> list[Chunk]:
    """Fixed 256-token windows, no overlap, no metadata beyond source_file -- may cut a table mid-row."""
    offsets = _offsets(text)
    chunks = []
    for i, start in enumerate(range(0, len(offsets), CHUNK_TOKENS)):
        window = offsets[start:start + CHUNK_TOKENS]
        if not window:
            break
        chunk_text = text[window[0][0]:window[-1][1]]
        chunks.append(Chunk(text=chunk_text, source_file=source_file, chunk_index=i))
    return chunks


def _blocks(text: str) -> list[tuple[int, int]]:
    """Split text on blank lines into (start_char, end_char) blocks, so a chunk boundary never falls inside a paragraph/table."""
    bounds = [0] + [m.start() for m in _BLANK_LINE_RE.finditer(text)] + [len(text)]
    blocks = []
    for a, b in zip(bounds, bounds[1:]):
        if text[a:b].strip():
            blocks.append((a, b))
    return blocks or [(0, len(text))]


def _block_token_counts(offsets: list[tuple[int, int]], blocks: list[tuple[int, int]]) -> list[int]:
    """Count tokens per block via bisect on token start offsets -- O(blocks * log tokens), not O(blocks * tokens)."""
    starts = [a for a, _ in offsets]
    counts = []
    for start, end in blocks:
        lo = bisect.bisect_left(starts, start)
        hi = bisect.bisect_left(starts, end)
        counts.append(hi - lo)
    return counts


def chunk_engineered(text: str, source_file: str) -> list[Chunk]:
    """256-token chunks, ~40-token overlap, boundaries snapped to blank lines, tagged year/month."""
    year, month = year_month_from_filename(source_file)
    offsets = _offsets(text)
    blocks = _blocks(text)
    block_tokens = _block_token_counts(offsets, blocks)

    chunks = []
    i = 0
    idx = 0
    while i < len(blocks):
        chunk_blocks = [i]
        tokens = block_tokens[i]
        j = i + 1
        while j < len(blocks) and tokens + block_tokens[j] <= CHUNK_TOKENS:
            chunk_blocks.append(j)
            tokens += block_tokens[j]
            j += 1

        start_char = blocks[chunk_blocks[0]][0]
        end_char = blocks[chunk_blocks[-1]][1]
        chunks.append(Chunk(
            text=text[start_char:end_char],
            source_file=source_file,
            chunk_index=idx,
            year=year,
            month=month,
        ))
        idx += 1

        if j >= len(blocks):
            break

        # seed next chunk with trailing blocks worth ~OVERLAP_TOKENS, so it doesn't start mid-table either
        overlap_start = j - 1
        overlap_tokens = block_tokens[overlap_start]
        while overlap_start > chunk_blocks[0] and overlap_tokens < OVERLAP_TOKENS:
            overlap_start -= 1
            overlap_tokens += block_tokens[overlap_start]
        if overlap_start <= chunk_blocks[0]:
            # single oversized block (e.g. a big table with no blank lines) -- no room to
            # overlap without re-emitting the same block forever, so just move on
            overlap_start = j
        i = overlap_start

    return chunks
