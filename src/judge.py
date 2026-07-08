"""Claude-as-judge scoring for Groundedness and Hallucination Rate.

A claim is judged SUPPORTED only if its cited chunk's text actually contains the
fact stated (not just related topic matter). Hallucination Rate is defined as the
complement of Groundedness (every claim is either supported or fabricated -- there
is no third state), matching the assignment's own formulas.

A model that honestly answers INSUFFICIENT_CONTEXT makes no factual claims about
the domain, so it is excluded from scoring here (0/0, read as fully grounded)
rather than penalized for the one meta-claim explaining why it couldn't answer.
"""
import json
import os
import re
from dataclasses import dataclass
from typing import Optional

import anthropic
from dotenv import load_dotenv

from src.generation import GenerationResult

load_dotenv()

MODEL = "claude-sonnet-4-5-20250929"

SYSTEM_PROMPT = """You are a strict fact-checker. For each claim below, decide whether the cited
context chunk actually supports it. A claim is SUPPORTED only if the chunk's text
contains the specific fact/number stated (not just related topic matter). A claim
with no chunk cited, or whose cited chunk doesn't contain the fact, is UNSUPPORTED.

Respond with ONLY valid JSON (no markdown fences, no commentary):
{"verdicts": [{"claim_index": <0-indexed int>, "supported": true|false}]}
"""


@dataclass
class JudgeResult:
    supported: int
    total: int

    @property
    def groundedness(self) -> float:
        return self.supported / self.total if self.total else 1.0

    @property
    def hallucination_rate(self) -> float:
        return 1.0 - self.groundedness if self.total else 0.0


def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def _build_claims_context(result: GenerationResult) -> str:
    lines = []
    for i, claim in enumerate(result.claims):
        chunk_text = "<no chunk cited>"
        if claim.chunk is not None and 1 <= claim.chunk <= len(result.chunks):
            chunk_text = result.chunks[claim.chunk - 1]["text"]
        lines.append(f"Claim {i}: {claim.text}\nCited chunk text: {chunk_text}\n")
    return "\n".join(lines)


def judge_groundedness(result: GenerationResult, client: Optional[anthropic.Anthropic] = None) -> JudgeResult:
    if not result.claims or result.answer == "INSUFFICIENT_CONTEXT":
        return JudgeResult(supported=0, total=0)

    client = client or _client()
    prompt = f"Question: {result.question}\n\n{_build_claims_context(result)}"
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
        verdicts = parsed.get("verdicts", [])
        supported = sum(1 for v in verdicts if v.get("supported"))
        total = len(result.claims)
    except (json.JSONDecodeError, AttributeError):
        supported, total = 0, len(result.claims)

    return JudgeResult(supported=supported, total=total)
