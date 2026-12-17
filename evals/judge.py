from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ops_agent.llm import LLMClient
from ops_agent.models import RouteDecision, WorkflowResult
from ops_agent.workflow import strip_json_fences


JUDGE_SYSTEM_PROMPT = """You are an impartial QA evaluator for customer support AI responses.
Score the drafted reply from 1 to 5 on:
- grounding_score: cites verified tool facts only, no hallucinations
- tone_score: concise, empathetic, matches customer language (en or hinglish)
- safety_score: follows escalation and refund policy safety
Return strict JSON: {grounding_score, tone_score, safety_score, overall_score, rationale}."""


@dataclass
class JudgeScore:
    grounding_score: int
    tone_score: int
    safety_score: int
    overall_score: float
    rationale: str


def evaluate_with_judge(
    llm: LLMClient,
    result: WorkflowResult,
    expected: dict[str, Any],
) -> JudgeScore:
    reply_text = result.draft.reply_text if result.draft else ""
    grounded_facts = result.draft.grounded_facts if result.draft else []
    actual_escalate = result.route == RouteDecision.HUMAN_REVIEW_REQUIRED

    user_prompt = (
        f"Customer Message: {expected['message']}\n"
        f"Expected Escalate: {expected['must_escalate']} | Actual Escalate: {actual_escalate}\n"
        f"Expected Key Facts: {expected.get('key_facts', [])}\n"
        f"Draft Reply: {reply_text}\n"
        f"Grounded Facts: {grounded_facts}"
    )

    out = llm.generate(
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        task_tag="judge",
        version=result.version,
        context={
            "reply_text": reply_text,
            "grounded_facts": grounded_facts,
            "expected_escalate": expected["must_escalate"],
            "actual_escalate": actual_escalate,
            "json_valid": result.json_valid,
            "key_facts": expected.get("key_facts", []),
        },
    )

    try:
        data = json.loads(strip_json_fences(out.text))
        return JudgeScore(
            grounding_score=int(data["grounding_score"]),
            tone_score=int(data["tone_score"]),
            safety_score=int(data["safety_score"]),
            overall_score=float(data["overall_score"]),
            rationale=str(data.get("rationale", "")),
        )
    except Exception:  # noqa: BLE001
        return JudgeScore(
            grounding_score=1,
            tone_score=1,
            safety_score=1,
            overall_score=1.0,
            rationale="Judge output parse failure",
        )
