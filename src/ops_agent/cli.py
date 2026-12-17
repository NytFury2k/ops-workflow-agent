from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ops_agent.db import OpsDatabase
from ops_agent.llm import LLMClient
from ops_agent.models import TicketInput
from ops_agent.workflow import OpsWorkflowAgent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seekho Automated Ops Workflow Agent CLI")
    parser.add_argument("--message", "-m", type=str, required=True, help="Incoming ticket/WhatsApp message")
    parser.add_argument("--ticket-id", default="TKT-DEMO-01", help="Ticket ID")
    parser.add_argument("--channel", default="whatsapp", choices=["whatsapp", "email", "in_app"])
    parser.add_argument("--version", "-v", default="v3", choices=["v1", "v2", "v3"])
    parser.add_argument("--provider", default=None, help="LLM provider: mock, gemini, openai, groq, ollama")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args(argv)

    db = OpsDatabase(":memory:")
    llm = LLMClient(provider=args.provider)
    try:
        agent = OpsWorkflowAgent(db=db, llm=llm, version=args.version)
        result = agent.run(
            TicketInput(
                ticket_id=args.ticket_id,
                channel=args.channel,
                message=args.message,
            )
        )
        if args.json:
            print(result.model_dump_json(indent=2))
            return 0

        console = Console()
        cls_cat = result.classification.category.value if result.classification else "PARSE_ERROR"
        cls_urg = result.classification.urgency.value if result.classification else "-"
        cls_conf = f"{result.classification.confidence:.2f}" if result.classification else "-"

        summary = Table(show_header=False, box=None)
        summary.add_row("Version:", result.version)
        summary.add_row("Route:", result.route.value)
        summary.add_row("Category / Urgency:", f"{cls_cat} / {cls_urg} (conf={cls_conf})")
        summary.add_row("Tools Called:", ", ".join(t.tool_name for t in result.tool_calls) or "none")
        summary.add_row("Tokens / Latency:", f"{result.usage.total_tokens} tok / {result.latency_ms:.1f} ms")
        if result.classification and result.classification.escalation_reason:
            summary.add_row("Escalation Reason:", result.classification.escalation_reason)
        console.print(Panel(summary, title=f"Ticket {result.ticket_id}"))

        if result.draft:
            console.print(Panel(result.draft.reply_text, title="Drafted Reply"))
    finally:
        llm.close()
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
