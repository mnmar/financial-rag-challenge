"""Claude-based answer generation over retrieved context, with per-claim chunk citation.

Output is structured JSON (not free text) so evaluate.py/judge.py can reliably pull
apart the final answer (for Factual Accuracy) from the individual claims + their
cited chunk (for Groundedness/Hallucination Rate) without re-parsing prose.
"""
import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-sonnet-4-5-20250929"

SYSTEM_PROMPT = """You are a financial analyst answering questions using ONLY the provided Treasury Bulletin excerpts.

Respond with ONLY valid JSON (no markdown fences, no commentary) matching this schema:
{
  "answer": "<final answer, as concise as possible, in the units/format the question asks for>",
  "claims": [
    {"text": "<one factual or numeric claim used to derive the answer>", "chunk": <1-indexed chunk number this claim is supported by, or null if not grounded in any chunk>}
  ]
}

Rules:
- Use ONLY the numbered context chunks below. Do not use outside knowledge, do not guess.
- If the context is insufficient to answer, set "answer" to "INSUFFICIENT_CONTEXT" and add one claim explaining what's missing, with "chunk": null.
- Every numeric value in "answer" must be traceable to at least one claim citing a real chunk number.
"""


@dataclass
class Claim:
    text: str
    chunk: Optional[int]


@dataclass
class GenerationResult:
    question: str
    answer: str
    claims: list[Claim]
    chunks: list[dict] = field(repr=False)


def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def build_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"[{i}] (source: {c['source_file']}, year={c.get('year')}, month={c.get('month')})\n{c['text']}")
    return "\n\n".join(parts)


def generate_answer(question: str, chunks: list[dict], client: Optional[anthropic.Anthropic] = None) -> GenerationResult:
    client = client or _client()
    context = build_context(chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {question}"

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    raw_text = response.content[0].text
    json_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())

    try:
        parsed = json.loads(json_text)
        answer = str(parsed.get("answer", ""))
        claims = [Claim(text=c.get("text", ""), chunk=c.get("chunk")) for c in parsed.get("claims", [])]
    except (json.JSONDecodeError, AttributeError):
        answer = raw_text
        claims = []

    return GenerationResult(question=question, answer=answer, claims=claims, chunks=chunks)
