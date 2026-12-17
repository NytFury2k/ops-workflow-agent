from __future__ import annotations

import time
from typing import Any

from ops_agent.db import OpsDatabase
from ops_agent.models import ToolCallRecord


class OpsToolkit:
    """Typed tool registry backed by OpsDatabase."""

    def __init__(self, db: OpsDatabase) -> None:
        self.db = db

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolCallRecord:
        start = time.perf_counter()
        try:
            handler = getattr(self, f"_tool_{tool_name}", None)
            if handler is None:
                raise ValueError(f"Unknown tool: {tool_name}")
            result = handler(**arguments)
            elapsed = (time.perf_counter() - start) * 1000.0
            return ToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                result=result,
                success=True,
                latency_ms=round(elapsed, 3),
            )
        except Exception as exc:  # noqa: BLE001
            elapsed = (time.perf_counter() - start) * 1000.0
            return ToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                result={"error": str(exc)},
                success=False,
                latency_ms=round(elapsed, 3),
            )

    def _tool_lookup_user(self, identifier: str) -> dict[str, Any]:
        user = self.db.lookup_user(identifier)
        if not user:
            return {"found": False, "identifier": identifier}
        return {"found": True, "user": user}

    def _tool_get_subscription_status(self, user_id: str) -> dict[str, Any]:
        sub = self.db.get_subscription(user_id)
        if not sub:
            return {"found": False, "user_id": user_id}
        return {"found": True, "subscription": sub}

    def _tool_check_payment_ledger(self, identifier: str) -> dict[str, Any]:
        txns = self.db.get_payments(identifier)
        return {"found": len(txns) > 0, "transactions": txns}

    def _tool_check_creator_payout(self, identifier: str) -> dict[str, Any]:
        payouts = self.db.get_creator_payouts(identifier)
        return {"found": len(payouts) > 0, "payouts": payouts}

    def _tool_create_ticket_record(
        self,
        ticket_id: str,
        category: str,
        urgency: str,
        status: str,
        assignee: str,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        record = self.db.upsert_ticket(
            ticket_id=ticket_id,
            user_id=user_id,
            category=category,
            urgency=urgency,
            status=status,
            assignee=assignee,
        )
        return {"saved": True, "ticket": record}

    def _tool_flag_for_human_review(
        self,
        ticket_id: str,
        reason: str,
        draft_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        queued = self.db.enqueue_human_review(
            ticket_id=ticket_id,
            reason=reason,
            draft_payload=draft_payload or {},
        )
        return {"queued": True, **queued}
