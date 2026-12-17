from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class OpsDatabase:
    """Lightweight SQLite operations store for users, payments, tickets, and human-review queue."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_if_empty()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                phone TEXT UNIQUE NOT NULL,
                role TEXT NOT NULL,
                account_status TEXT NOT NULL DEFAULT 'active'
            );

            CREATE TABLE IF NOT EXISTS subscriptions (
                sub_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                plan_name TEXT NOT NULL,
                status TEXT NOT NULL,
                valid_until TEXT NOT NULL,
                entitlement_synced INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS payment_ledger (
                txn_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                amount_inr INTEGER NOT NULL,
                method TEXT NOT NULL,
                status TEXT NOT NULL,
                notes TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS creator_payouts (
                payout_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                amount_inr INTEGER NOT NULL,
                status TEXT NOT NULL,
                hold_reason TEXT,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY,
                user_id TEXT,
                category TEXT NOT NULL,
                urgency TEXT NOT NULL,
                status TEXT NOT NULL,
                assignee TEXT NOT NULL,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS human_review_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                draft_payload TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        self.conn.commit()

    def _seed_if_empty(self) -> None:
        count = self.conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count > 0:
            return

        users = [
            ("USR-1001", "Aarav Sharma", "aarav@example.com", "+919876543210", "learner", "active"),
            ("USR-1002", "Priya Nair", "priya@example.com", "+919811122233", "learner", "active"),
            ("USR-1003", "Rohan Verma", "rohan@example.com", "+919822233344", "learner", "active"),
            ("USR-1004", "Meera Iyer", "meera.creator@example.com", "+919833344455", "creator", "active"),
            ("USR-1005", "Kabir Khan", "kabir@example.com", "+919844455566", "learner", "active"),
            ("USR-1006", "Ananya Das", "ananya@example.com", "+919855566677", "learner", "otp_locked"),
            ("USR-1007", "Vikram Joshi", "vikram.creator@example.com", "+919866677788", "creator", "active"),
            ("USR-1008", "Sneha Reddy", "sneha@example.com", "+919877788899", "learner", "active"),
        ]
        self.conn.executemany(
            "INSERT INTO users (user_id, name, email, phone, role, account_status) VALUES (?, ?, ?, ?, ?, ?)",
            users,
        )

        subs = [
            ("SUB-101", "USR-1001", "Seekho Pro Annual", "active", "2027-03-01", 1),
            ("SUB-102", "USR-1002", "Seekho Pro Monthly", "expired", "2026-12-10", 1),
            ("SUB-103", "USR-1003", "Seekho Pro Lifetime", "pending_sync", "2099-12-31", 0),
            ("SUB-104", "USR-1005", "Seekho Pro Monthly", "active", "2027-01-15", 1),
            ("SUB-105", "USR-1006", "Seekho Pro Annual", "active", "2027-08-20", 1),
            ("SUB-106", "USR-1008", "Free Tier", "active", "2099-12-31", 1),
        ]
        self.conn.executemany(
            "INSERT INTO subscriptions (sub_id, user_id, plan_name, status, valid_until, entitlement_synced) VALUES (?, ?, ?, ?, ?, ?)",
            subs,
        )

        txns = [
            ("TXN-8812", "USR-1001", 499, "UPI", "captured", "Annual plan renewal", "2026-12-14"),
            ("TXN-8813", "USR-1001", 499, "UPI", "duplicate_pending_refund", "Auto-reversal queued; ETA 3-5 business days", "2026-12-14"),
            ("TXN-9021", "USR-1002", 199, "UPI", "failed_upi_timeout", "Gateway timeout; if bank debited, auto-refund in 3-5 days", "2026-12-15"),
            ("TXN-9105", "USR-1003", 1499, "Card", "captured_mismatch", "Payment captured but subscription entitlement_synced=0", "2026-12-16"),
            ("TXN-9200", "USR-1005", 199, "UPI", "captured", "Monthly plan active", "2026-12-15"),
            ("TXN-9311", "USR-1006", 499, "UPI", "captured", "Annual plan active", "2026-08-20"),
        ]
        self.conn.executemany(
            "INSERT INTO payment_ledger (txn_id, user_id, amount_inr, method, status, notes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            txns,
        )

        payouts = [
            ("PAY-4410", "USR-1004", 18500, "on_hold", "KYC PAN name mismatch requires compliance review", "2026-12-12"),
            ("PAY-4499", "USR-1007", 4200, "processed", None, "2026-12-15"),
        ]
        self.conn.executemany(
            "INSERT INTO creator_payouts (payout_id, user_id, amount_inr, status, hold_reason, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            payouts,
        )
        self.conn.commit()

    def lookup_user(self, identifier: str) -> dict[str, Any] | None:
        ident = identifier.strip()
        row = self.conn.execute(
            """
            SELECT user_id, name, email, phone, role, account_status
            FROM users
            WHERE user_id = ? OR LOWER(email) = LOWER(?) OR phone = ?
            """,
            (ident, ident, ident),
        ).fetchone()
        return dict(row) if row else None

    def get_subscription(self, user_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            """
            SELECT sub_id, user_id, plan_name, status, valid_until, entitlement_synced
            FROM subscriptions
            WHERE user_id = ?
            """,
            (user_id.strip(),),
        ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["entitlement_synced"] = bool(data["entitlement_synced"])
        return data

    def get_payments(self, identifier: str) -> list[dict[str, Any]]:
        ident = identifier.strip()
        rows = self.conn.execute(
            """
            SELECT txn_id, user_id, amount_inr, method, status, notes, created_at
            FROM payment_ledger
            WHERE txn_id = ? OR user_id = ?
            ORDER BY created_at DESC
            """,
            (ident, ident),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_creator_payouts(self, identifier: str) -> list[dict[str, Any]]:
        ident = identifier.strip()
        rows = self.conn.execute(
            """
            SELECT payout_id, user_id, amount_inr, status, hold_reason, updated_at
            FROM creator_payouts
            WHERE payout_id = ? OR user_id = ?
            ORDER BY updated_at DESC
            """,
            (ident, ident),
        ).fetchall()
        return [dict(r) for r in rows]

    def upsert_ticket(
        self,
        ticket_id: str,
        user_id: str | None,
        category: str,
        urgency: str,
        status: str,
        assignee: str,
    ) -> dict[str, Any]:
        self.conn.execute(
            """
            INSERT INTO tickets (ticket_id, user_id, category, urgency, status, assignee)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticket_id) DO UPDATE SET
                user_id = excluded.user_id,
                category = excluded.category,
                urgency = excluded.urgency,
                status = excluded.status,
                assignee = excluded.assignee,
                updated_at = CURRENT_TIMESTAMP
            """,
            (ticket_id, user_id, category, urgency, status, assignee),
        )
        self.conn.commit()
        return {
            "ticket_id": ticket_id,
            "user_id": user_id,
            "category": category,
            "urgency": urgency,
            "status": status,
            "assignee": assignee,
        }

    def enqueue_human_review(
        self, ticket_id: str, reason: str, draft_payload: dict[str, Any]
    ) -> dict[str, Any]:
        cur = self.conn.execute(
            """
            INSERT INTO human_review_queue (ticket_id, reason, draft_payload)
            VALUES (?, ?, ?)
            """,
            (ticket_id, reason, json.dumps(draft_payload)),
        )
        self.conn.commit()
        return {"queue_id": cur.lastrowid, "ticket_id": ticket_id, "reason": reason}

    def list_human_review_queue(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, ticket_id, reason, draft_payload, created_at FROM human_review_queue ORDER BY id DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self.conn.close()
