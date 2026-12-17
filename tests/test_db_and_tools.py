from __future__ import annotations

from ops_agent.db import OpsDatabase
from ops_agent.tools import OpsToolkit


def test_db_lookup_and_ledger() -> None:
    db = OpsDatabase(":memory:")
    toolkit = OpsToolkit(db)
    try:
        u = toolkit.execute("lookup_user", {"identifier": "aarav@example.com"})
        assert u.success is True
        assert u.result["found"] is True
        assert u.result["user"]["user_id"] == "USR-1001"

        ledger = toolkit.execute("check_payment_ledger", {"identifier": "TXN-8813"})
        assert ledger.success is True
        assert ledger.result["found"] is True
        assert ledger.result["transactions"][0]["status"] == "duplicate_pending_refund"

        sub = toolkit.execute("get_subscription_status", {"user_id": "USR-1003"})
        assert sub.success is True
        assert sub.result["subscription"]["entitlement_synced"] is False
    finally:
        db.close()


def test_human_review_queue_and_unknown_tool() -> None:
    db = OpsDatabase(":memory:")
    toolkit = OpsToolkit(db)
    try:
        q = toolkit.execute(
            "flag_for_human_review",
            {
                "ticket_id": "TKT-99",
                "reason": "High-value dispute",
                "draft_payload": {"reply_text": "Escalated"},
            },
        )
        assert q.success is True
        assert q.result["queued"] is True
        rows = db.list_human_review_queue()
        assert len(rows) == 1
        assert rows[0]["ticket_id"] == "TKT-99"

        bad = toolkit.execute("nonexistent_tool", {})
        assert bad.success is False
        assert "Unknown tool" in bad.result["error"]
    finally:
        db.close()
