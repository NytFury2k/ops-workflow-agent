from __future__ import annotations

from evals.runner import run_all_evals


def test_eval_progression_and_optimization() -> None:
    payload = run_all_evals(provider="mock", write_outputs=False, sync_readme=False)
    by_ver = {r["summary"]["version"]: r["summary"] for r in payload["results"]}

    v1, v2, v3 = by_ver["v1"], by_ver["v2"], by_ver["v3"]

    # Accuracy & reliability must strictly improve from v1 -> v2 -> v3
    assert v1["pass_rate_pct"] < v2["pass_rate_pct"] <= v3["pass_rate_pct"]
    assert v3["json_valid_pct"] == 100.0
    assert v3["pass_rate_pct"] >= 90.0
    assert v3["judge_score_avg"] > v1["judge_score_avg"]

    # Optimization: v3 must consume meaningfully fewer tokens and lower latency than v1
    assert v3["avg_tokens"] < v1["avg_tokens"] * 0.7
    assert v3["avg_latency_ms"] < v1["avg_latency_ms"]
    assert v3["cache_hits"] >= 2
