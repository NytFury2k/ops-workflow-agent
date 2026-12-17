from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rich.console import Console
from rich.table import Table

from evals.deterministic import evaluate_deterministic
from evals.judge import evaluate_with_judge
from ops_agent.db import OpsDatabase
from ops_agent.llm import LLMClient
from ops_agent.models import TicketInput
from ops_agent.prompts import PROMPT_VERSIONS
from ops_agent.workflow import OpsWorkflowAgent


DEFAULT_DATASET = ROOT_DIR / "evals" / "dataset.json"
RESULTS_DIR = ROOT_DIR / "evals" / "results"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def run_version_eval(
    version: str,
    dataset: list[dict[str, Any]],
    provider: str | None = None,
    judge_provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    db = OpsDatabase(":memory:")
    agent_llm = LLMClient(provider=provider, model=model)
    judge_llm = LLMClient(provider=judge_provider or provider, model=model)

    try:
        agent = OpsWorkflowAgent(db=db, llm=agent_llm, version=version)
        per_ticket: list[dict[str, Any]] = []

        for idx, item in enumerate(dataset, start=1):
            if provider and provider != "mock":
                print(f"[{version}] {idx}/{len(dataset)} {item['ticket_id']}...", flush=True)
            ticket = TicketInput(
                ticket_id=item["ticket_id"],
                channel=item["channel"],
                sender=item["sender"],
                message=item["message"],
            )
            wf_res = agent.run(ticket)
            det = evaluate_deterministic(wf_res, item)
            jdg = evaluate_with_judge(judge_llm, wf_res, item)
            per_ticket.append(
                {
                    "ticket_id": item["ticket_id"],
                    "passed": det.passed,
                    "json_valid": det.json_valid,
                    "category_correct": det.category_correct,
                    "urgency_correct": det.urgency_correct,
                    "tools_recall": det.tools_recall,
                    "escalation_correct": det.escalation_correct,
                    "policy_safe": det.policy_safe,
                    "judge_overall": jdg.overall_score,
                    "tokens": wf_res.usage.total_tokens,
                    "latency_ms": wf_res.latency_ms,
                    "cost_usd": wf_res.estimated_cost_usd,
                    "cache_hit": wf_res.cache_hit,
                    "failure_reasons": det.failure_reasons,
                }
            )

        n = len(per_ticket)
        latencies = [r["latency_ms"] for r in per_ticket]
        tokens = [r["tokens"] for r in per_ticket]
        total_cost = sum(r["cost_usd"] for r in per_ticket)

        summary = {
            "version": version,
            "label": PROMPT_VERSIONS[version].label,
            "tickets": n,
            "pass_rate_pct": round(100.0 * sum(r["passed"] for r in per_ticket) / n, 1),
            "json_valid_pct": round(100.0 * sum(r["json_valid"] for r in per_ticket) / n, 1),
            "category_acc_pct": round(100.0 * sum(r["category_correct"] for r in per_ticket) / n, 1),
            "tool_recall_pct": round(100.0 * sum(r["tools_recall"] for r in per_ticket) / n, 1),
            "escalation_acc_pct": round(100.0 * sum(r["escalation_correct"] for r in per_ticket) / n, 1),
            "judge_score_avg": round(statistics.mean(r["judge_overall"] for r in per_ticket), 2),
            "avg_tokens": round(statistics.mean(tokens), 1),
            "avg_latency_ms": round(statistics.mean(latencies), 1),
            "p95_latency_ms": _percentile(latencies, 95),
            "cost_per_1k_usd": round((total_cost / n) * 1000.0, 4),
            "cache_hits": sum(1 for r in per_ticket if r["cache_hit"]),
        }
        return {"summary": summary, "details": per_ticket}
    finally:
        agent_llm.close()
        judge_llm.close()
        db.close()


def format_markdown_table(summaries: list[dict[str, Any]]) -> str:
    header = (
        "| Version | Strategy | Pass Rate | Valid JSON | Tool Recall | Escalation Acc | "
        "LLM Judge (/5) | Avg Tokens | Avg Latency | Cost / 1k Tickets |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = []
    for s in summaries:
        rows.append(
            f"| `{s['version']}` | {s['label']} | **{s['pass_rate_pct']}%** | "
            f"{s['json_valid_pct']}% | {s['tool_recall_pct']}% | {s['escalation_acc_pct']}% | "
            f"{s['judge_score_avg']} | {s['avg_tokens']} | {s['avg_latency_ms']} ms | "
            f"\\${s['cost_per_1k_usd']:.4f} |"
        )
    return "\n".join([header, *rows])


def update_readme_table(
    readme_path: Path,
    table_md: str,
    start_marker: str = "<!-- EVAL_TABLE_START -->",
    end_marker: str = "<!-- EVAL_TABLE_END -->",
) -> bool:
    if not readme_path.exists():
        return False
    text = readme_path.read_text(encoding="utf-8")
    if start_marker not in text or end_marker not in text:
        return False
    before, rest = text.split(start_marker, 1)
    _, after = rest.split(end_marker, 1)
    updated = f"{before}{start_marker}\n{table_md}\n{end_marker}{after}"
    readme_path.write_text(updated, encoding="utf-8")
    return True


def run_all_evals(
    dataset_path: Path = DEFAULT_DATASET,
    provider: str | None = None,
    judge_provider: str | None = None,
    model: str | None = None,
    versions: list[str] | None = None,
    limit: int | None = None,
    write_outputs: bool = True,
    sync_readme: bool = False,
    output_stem: str = "latest_eval",
    sync_live_readme: bool = False,
) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if limit and limit > 0:
        dataset = dataset[:limit]
    target_versions = versions or ["v1", "v2", "v3"]

    results = [
        run_version_eval(
            v,
            dataset,
            provider=provider,
            judge_provider=judge_provider,
            model=model,
        )
        for v in target_versions
    ]
    summaries = [r["summary"] for r in results]
    table_md = format_markdown_table(summaries)

    payload = {
        "dataset_size": len(dataset),
        "provider": provider or "mock",
        "model": model or LLMClient(provider=provider).model,
        "results": results,
    }

    if write_outputs:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / f"{output_stem}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        comp_name = "comparison.md" if output_stem == "latest_eval" else f"{output_stem}_comparison.md"
        (RESULTS_DIR / comp_name).write_text(
            f"# Eval Comparison Report ({len(dataset)} Tickets, provider={payload['provider']}, model={payload['model']})\n\n{table_md}\n",
            encoding="utf-8",
        )
    if sync_readme:
        update_readme_table(ROOT_DIR / "README.md", table_md)
    if sync_live_readme:
        update_readme_table(
            ROOT_DIR / "README.md",
            table_md,
            start_marker="<!-- LIVE_EVAL_TABLE_START -->",
            end_marker="<!-- LIVE_EVAL_TABLE_END -->",
        )

    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Ops Workflow Agent Eval Harness (v1 -> v3)")
    parser.add_argument("--provider", default=None, help="mock, gemini, openai, groq, or ollama")
    parser.add_argument("--judge-provider", default=None, help="Optional separate judge provider")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    parser.add_argument("--limit", type=int, default=0, help="Run only first N tickets (0 = all)")
    parser.add_argument("--output-stem", default="latest_eval", help="Base filename for results")
    parser.add_argument("--sync-readme", action="store_true", help="Update README comparison table")
    parser.add_argument("--sync-live-readme", action="store_true", help="Update README live eval table")
    args = parser.parse_args(argv)

    payload = run_all_evals(
        provider=args.provider,
        judge_provider=args.judge_provider,
        model=args.model,
        versions=args.versions,
        limit=args.limit or None,
        write_outputs=True,
        sync_readme=args.sync_readme,
        output_stem=args.output_stem,
        sync_live_readme=args.sync_live_readme,
    )

    console = Console()
    table = Table(title=f"Ops Workflow Eval Harness ({payload['dataset_size']} tickets, provider={payload['provider']})")
    for col in [
        "Version",
        "Pass %",
        "JSON %",
        "Tools %",
        "Esc %",
        "Judge /5",
        "Avg Tok",
        "Avg ms",
        "Cache Hits",
    ]:
        table.add_column(col, justify="right" if col != "Version" else "left")

    for r in payload["results"]:
        s = r["summary"]
        table.add_row(
            s["label"],
            f"{s['pass_rate_pct']}%",
            f"{s['json_valid_pct']}%",
            f"{s['tool_recall_pct']}%",
            f"{s['escalation_acc_pct']}%",
            f"{s['judge_score_avg']:.2f}",
            f"{s['avg_tokens']}",
            f"{s['avg_latency_ms']}",
            f"{s['cache_hits']}",
        )
    console.print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
