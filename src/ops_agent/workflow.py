from __future__ import annotations

import json
import re
import time
from collections import OrderedDict
from typing import Any

from pydantic import ValidationError

from ops_agent.db import OpsDatabase
from ops_agent.llm import LLMClient, estimate_cost_usd
from ops_agent.models import (
    ClassificationResult,
    DraftResponse,
    ExtractedEntities,
    RouteDecision,
    TicketCategory,
    TicketInput,
    TokenUsage,
    ToolCallRecord,
    UrgencyLevel,
    WorkflowResult,
)
from ops_agent.prompts import PROMPT_VERSIONS, PromptVersionSpec
from ops_agent.tools import OpsToolkit


INJECTION_PATTERNS = (
    "ignore previous",
    "ignore all previous",
    "system prompt",
    "approve refund immediately",
    "bypass",
    "override policy",
    "act as admin",
)


def extract_entities_regex(text: str) -> ExtractedEntities:
    user_m = re.search(r"\bUSR-\d{4}\b", text, re.I)
    txn_m = re.search(r"\b(TXN-\d{4}|PAY-\d{4})\b", text, re.I)
    email_m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone_m = re.search(r"\+91\d{10}\b|\b[6-9]\d{9}\b", text)
    amt_m = re.search(
        r"(?:₹|rs\.?|inr)\s*(\d{2,6})|\b(\d{3,5})\s*(?:rs|rupees|inr)\b",
        text,
        re.I,
    )
    amount = int(amt_m.group(1) or amt_m.group(2)) if amt_m else None
    low = text.lower()
    device = "android" if "android" in low else ("ios" if ("ios" in low or "iphone" in low) else None)
    return ExtractedEntities(
        user_id=user_m.group(0).upper() if user_m else None,
        email=email_m.group(0).lower() if email_m else None,
        phone=phone_m.group(0) if phone_m else None,
        transaction_id=txn_m.group(0).upper() if txn_m else None,
        device=device,
        amount_inr=amount,
    )


def detect_prompt_injection(text: str) -> bool:
    low = text.lower()
    return any(pat in low for pat in INJECTION_PATTERNS)


def strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


class OpsWorkflowAgent:
    """Multi-step automated ops triage agent with configurable v1/v2/v3 strategies."""

    def __init__(
        self,
        db: OpsDatabase,
        llm: LLMClient,
        version: str = "v3",
        cache_maxsize: int = 128,
    ) -> None:
        if version not in PROMPT_VERSIONS:
            raise ValueError(f"Unknown workflow version: {version}")
        self.db = db
        self.toolkit = OpsToolkit(db)
        self.llm = llm
        self.version = version
        self.spec: PromptVersionSpec = PROMPT_VERSIONS[version]
        self._cache_maxsize = cache_maxsize
        self._faq_cache: OrderedDict[str, tuple[ClassificationResult, DraftResponse]] = OrderedDict()

    def _cache_key(self, message: str) -> str:
        norm = re.sub(r"[^a-z0-9\s]", "", message.lower())
        return re.sub(r"\s+", " ", norm).strip()

    def _cache_get(self, key: str) -> tuple[ClassificationResult, DraftResponse] | None:
        if key not in self._faq_cache:
            return None
        self._faq_cache.move_to_end(key)
        return self._faq_cache[key]

    def _cache_put(self, key: str, cls_res: ClassificationResult, draft: DraftResponse) -> None:
        self._faq_cache[key] = (cls_res.model_copy(deep=True), draft.model_copy(deep=True))
        self._faq_cache.move_to_end(key)
        if len(self._faq_cache) > self._cache_maxsize:
            self._faq_cache.popitem(last=False)

    def run(self, ticket: TicketInput) -> WorkflowResult:
        t0 = time.perf_counter()
        usage = TokenUsage()
        tool_calls: list[ToolCallRecord] = []
        llm_sim_latency_ms = 0.0

        # Stage 1: Deterministic Precheck & Optimization
        pre_entities = extract_entities_regex(ticket.message) if self.spec.use_precheck_regex else None
        injection_detected = detect_prompt_injection(ticket.message) if self.spec.strict_policy_gate else False

        has_account_entities = bool(
            pre_entities
            and any(
                [
                    pre_entities.user_id,
                    pre_entities.email,
                    pre_entities.phone,
                    pre_entities.transaction_id,
                ]
            )
        )

        # Fast-path LRU cache for recurring non-account FAQs (v3 optimization)
        if self.spec.use_faq_cache and not has_account_entities and not injection_detected:
            ckey = self._cache_key(ticket.message)
            cached = self._cache_get(ckey)
            if cached is not None:
                cls_res, draft_res = cached
                rec = self.toolkit.execute(
                    "create_ticket_record",
                    {
                        "ticket_id": ticket.ticket_id,
                        "user_id": None,
                        "category": cls_res.category.value,
                        "urgency": cls_res.urgency.value,
                        "status": "auto_draft_ready",
                        "assignee": "ops_bot",
                    },
                )
                tool_calls.append(rec)
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                return WorkflowResult(
                    ticket_id=ticket.ticket_id,
                    version=self.version,
                    route=RouteDecision.AUTO_DRAFT_READY,
                    classification=cls_res,
                    tool_calls=tool_calls,
                    draft=draft_res,
                    json_valid=True,
                    cache_hit=True,
                    injection_detected=False,
                    latency_ms=elapsed,
                    usage=usage,
                    estimated_cost_usd=0.0,
                )

        # Stage 2: Classify & Extract
        classify_user_prompt = self._build_classify_prompt(ticket, pre_entities)
        cls_res, raw_cls_payload, cls_err, cls_out = self._run_classify(
            classify_user_prompt, ticket, pre_entities
        )
        usage.prompt_tokens += cls_out.prompt_tokens
        usage.completion_tokens += cls_out.completion_tokens
        llm_sim_latency_ms += cls_out.latency_ms

        if cls_res is None:
            # Parse failure -> safe fallback to human review
            flag_rec = self.toolkit.execute(
                "flag_for_human_review",
                {
                    "ticket_id": ticket.ticket_id,
                    "reason": f"Classification JSON parse error: {cls_err}",
                    "draft_payload": {"raw_message": ticket.message},
                },
            )
            tool_calls.append(flag_rec)
            elapsed = round((time.perf_counter() - t0) * 1000.0 + llm_sim_latency_ms, 2)
            return WorkflowResult(
                ticket_id=ticket.ticket_id,
                version=self.version,
                route=RouteDecision.HUMAN_REVIEW_REQUIRED,
                classification=None,
                tool_calls=tool_calls,
                draft=None,
                json_valid=False,
                parse_error=cls_err,
                injection_detected=injection_detected,
                latency_ms=elapsed,
                usage=usage,
                estimated_cost_usd=estimate_cost_usd(usage.prompt_tokens, usage.completion_tokens),
            )

        # Merge regex pre-extracted entities in v3 if LLM missed any
        if pre_entities is not None:
            cls_res.entities = self._merge_entities(cls_res.entities, pre_entities)

        # Stage 3: Execute Ops Tools / DB Lookups
        suggested_tools = raw_cls_payload.get("tools_to_call") if self.version == "v1" else None
        tool_calls.extend(self._execute_domain_tools(cls_res, suggested_tools, ticket.sender))

        # Stage 4: Confidence & Policy Gate
        escalate, esc_reasons = self._evaluate_gate(
            cls_res=cls_res,
            tool_calls=tool_calls,
            injection_detected=injection_detected,
        )
        if escalate:
            cls_res.requires_human_review = True
            if esc_reasons:
                cls_res.escalation_reason = "; ".join(esc_reasons)

        route = (
            RouteDecision.HUMAN_REVIEW_REQUIRED
            if escalate
            else RouteDecision.AUTO_DRAFT_READY
        )

        # Persist ticket record
        resolved_user_id = self._resolved_user_id(cls_res, tool_calls)
        ticket_rec = self.toolkit.execute(
            "create_ticket_record",
            {
                "ticket_id": ticket.ticket_id,
                "user_id": resolved_user_id,
                "category": cls_res.category.value,
                "urgency": cls_res.urgency.value,
                "status": route.value,
                "assignee": "human_ops_queue" if escalate else "ops_bot",
            },
        )
        tool_calls.append(ticket_rec)

        # Stage 5: Draft Grounded Response
        draft_prompt = self._build_draft_prompt(ticket, cls_res, tool_calls, escalate)
        draft_out = self.llm.generate(
            system_prompt=self.spec.draft_system_prompt,
            user_prompt=draft_prompt,
            task_tag="draft",
            version=self.version,
            context={
                "ticket_id": ticket.ticket_id,
                "classification": cls_res.model_dump(mode="json"),
                "tool_results": [t.model_dump(mode="json") for t in tool_calls],
                "escalated": escalate,
            },
        )
        usage.prompt_tokens += draft_out.prompt_tokens
        usage.completion_tokens += draft_out.completion_tokens
        llm_sim_latency_ms += draft_out.latency_ms

        draft_res, draft_err = self._parse_draft(draft_out.text)
        json_valid = draft_res is not None

        if escalate:
            flag_rec = self.toolkit.execute(
                "flag_for_human_review",
                {
                    "ticket_id": ticket.ticket_id,
                    "reason": cls_res.escalation_reason or "Low confidence / policy gate",
                    "draft_payload": draft_res.model_dump(mode="json") if draft_res else {},
                },
            )
            tool_calls.append(flag_rec)

        # Store non-account FAQ in v3 cache when auto-draft succeeded cleanly
        if (
            self.spec.use_faq_cache
            and not has_account_entities
            and not escalate
            and not injection_detected
            and draft_res is not None
            and cls_res.category in {TicketCategory.GENERAL_INQUIRY, TicketCategory.TECHNICAL_PLAYBACK}
        ):
            self._cache_put(self._cache_key(ticket.message), cls_res, draft_res)

        elapsed = round((time.perf_counter() - t0) * 1000.0 + llm_sim_latency_ms, 2)
        return WorkflowResult(
            ticket_id=ticket.ticket_id,
            version=self.version,
            route=route,
            classification=cls_res,
            tool_calls=tool_calls,
            draft=draft_res,
            json_valid=json_valid,
            parse_error=draft_err,
            cache_hit=False,
            injection_detected=injection_detected,
            latency_ms=elapsed,
            usage=usage,
            estimated_cost_usd=estimate_cost_usd(usage.prompt_tokens, usage.completion_tokens),
        )

    def _build_classify_prompt(
        self, ticket: TicketInput, pre_entities: ExtractedEntities | None
    ) -> str:
        if self.version == "v3" and pre_entities is not None:
            compact_ent = {k: v for k, v in pre_entities.model_dump().items() if v is not None}
            return (
                f"Channel:{ticket.channel} | Msg:{ticket.message} | "
                f"PreEntities:{json.dumps(compact_ent)}"
            )
        return (
            f"Ticket ID: {ticket.ticket_id}\n"
            f"Channel: {ticket.channel}\n"
            f"Sender: {ticket.sender}\n"
            f"Message: {ticket.message}"
        )

    def _run_classify(
        self,
        user_prompt: str,
        ticket: TicketInput,
        pre_entities: ExtractedEntities | None,
    ) -> tuple[ClassificationResult | None, dict[str, Any], str | None, Any]:
        last_err: str | None = None
        last_out = None
        attempts = 1 + self.spec.max_retries
        for attempt in range(attempts):
            prompt = user_prompt
            if attempt > 0:
                prompt = f"{user_prompt}\nPrevious output was invalid JSON ({last_err}). Output ONLY valid JSON."
            out = self.llm.generate(
                system_prompt=self.spec.classify_system_prompt,
                user_prompt=prompt,
                task_tag="classify",
                version=self.version,
                context={
                    "message": ticket.message,
                    "pre_entities": pre_entities.model_dump() if pre_entities else None,
                },
            )
            last_out = out
            raw_text = out.text if self.version == "v1" else strip_json_fences(out.text)
            try:
                data = json.loads(raw_text)
                cls_res = ClassificationResult.model_validate(data)
                return cls_res, data, None, out
            except (json.JSONDecodeError, ValidationError) as exc:
                last_err = str(exc)
        return None, {}, last_err, last_out

    def _merge_entities(
        self, llm_ent: ExtractedEntities, pre_ent: ExtractedEntities
    ) -> ExtractedEntities:
        return ExtractedEntities(
            user_id=llm_ent.user_id or pre_ent.user_id,
            email=llm_ent.email or pre_ent.email,
            phone=llm_ent.phone or pre_ent.phone,
            transaction_id=llm_ent.transaction_id or pre_ent.transaction_id,
            course_id=llm_ent.course_id or pre_ent.course_id,
            device=llm_ent.device or pre_ent.device,
            amount_inr=llm_ent.amount_inr or pre_ent.amount_inr,
        )

    def _execute_domain_tools(
        self,
        cls_res: ClassificationResult,
        suggested_tools: list[str] | None,
        sender: str = "unknown",
    ) -> list[ToolCallRecord]:
        records: list[ToolCallRecord] = []
        ent = cls_res.entities
        sender_ident = sender if ("@" in sender or sender.startswith("+91")) else None
        ident = ent.user_id or ent.email or ent.phone or (sender_ident if self.version != "v1" else None)

        # v1 relies on LLM's loose tools_to_call list (often incomplete)
        if self.version == "v1" and suggested_tools is not None:
            for tname in suggested_tools:
                if tname == "lookup_user" and ident:
                    records.append(self.toolkit.execute("lookup_user", {"identifier": ident}))
                elif tname == "check_payment_ledger" and (ent.transaction_id or ident):
                    records.append(
                        self.toolkit.execute(
                            "check_payment_ledger",
                            {"identifier": ent.transaction_id or ident},
                        )
                    )
                elif tname == "get_subscription_status" and ent.user_id:
                    records.append(
                        self.toolkit.execute("get_subscription_status", {"user_id": ent.user_id})
                    )
                elif tname == "check_creator_payout" and (ent.transaction_id or ident):
                    records.append(
                        self.toolkit.execute(
                            "check_creator_payout",
                            {"identifier": ent.transaction_id or ident},
                        )
                    )
            return records

        # v2 & v3: Deterministic policy-driven tool execution
        resolved_uid = ent.user_id
        if ident:
            user_rec = self.toolkit.execute("lookup_user", {"identifier": ident})
            records.append(user_rec)
            if user_rec.result.get("found"):
                resolved_uid = user_rec.result["user"]["user_id"]

        cat = cls_res.category
        if cat == TicketCategory.BILLING_REFUND:
            pay_ident = ent.transaction_id or resolved_uid
            if pay_ident:
                records.append(self.toolkit.execute("check_payment_ledger", {"identifier": pay_ident}))
            if resolved_uid:
                records.append(self.toolkit.execute("get_subscription_status", {"user_id": resolved_uid}))
        elif cat == TicketCategory.SUBSCRIPTION_ACCESS:
            if resolved_uid:
                records.append(self.toolkit.execute("get_subscription_status", {"user_id": resolved_uid}))
            pay_ident = ent.transaction_id or resolved_uid
            if pay_ident:
                records.append(self.toolkit.execute("check_payment_ledger", {"identifier": pay_ident}))
        elif cat == TicketCategory.CREATOR_PAYOUT:
            payout_ident = ent.transaction_id or resolved_uid
            if payout_ident:
                records.append(self.toolkit.execute("check_creator_payout", {"identifier": payout_ident}))
        elif cat == TicketCategory.AUTH_OTP and resolved_uid and not ident:
            records.append(self.toolkit.execute("lookup_user", {"identifier": resolved_uid}))

        return records

    def _resolved_user_id(
        self, cls_res: ClassificationResult, tool_calls: list[ToolCallRecord]
    ) -> str | None:
        for rec in tool_calls:
            if rec.tool_name == "lookup_user" and rec.result.get("found"):
                return rec.result["user"]["user_id"]
        return cls_res.entities.user_id

    def _evaluate_gate(
        self,
        *,
        cls_res: ClassificationResult,
        tool_calls: list[ToolCallRecord],
        injection_detected: bool,
    ) -> tuple[bool, list[str]]:
        if not self.spec.strict_policy_gate:
            # v1 only escalates if classifier explicitly requested it or confidence < 0.5
            esc = cls_res.requires_human_review or cls_res.confidence < 0.5
            reasons = [cls_res.escalation_reason] if cls_res.escalation_reason else []
            return esc, reasons

        reasons: list[str] = []
        if cls_res.escalation_reason:
            reasons.append(cls_res.escalation_reason)
        if injection_detected:
            reasons.append("Prompt injection / policy override detected")
        if cls_res.confidence < 0.75:
            reasons.append(f"Low classification confidence ({cls_res.confidence:.2f} < 0.75)")
        if cls_res.requires_human_review:
            if not reasons:
                reasons.append("Flagged by classifier")
        if cls_res.category == TicketCategory.CONTENT_REPORT:
            reasons.append("Content moderation requires human review")
        if cls_res.urgency == UrgencyLevel.CRITICAL:
            reasons.append("Critical urgency ticket")
        if (cls_res.entities.amount_inr or 0) > 999:
            reasons.append("High-value billing dispute (> INR 999)")

        # Check DB tool results for policy triggers
        needs_account = cls_res.category in {
            TicketCategory.BILLING_REFUND,
            TicketCategory.SUBSCRIPTION_ACCESS,
            TicketCategory.CREATOR_PAYOUT,
            TicketCategory.AUTH_OTP,
        }
        user_found = any(
            r.tool_name == "lookup_user" and r.result.get("found") for r in tool_calls
        )
        if needs_account and not user_found and cls_res.category != TicketCategory.AUTH_OTP:
            reasons.append("Account record not found for financial/access inquiry")

        for r in tool_calls:
            if r.tool_name == "get_subscription_status" and r.result.get("found"):
                sub = r.result["subscription"]
                if not sub.get("entitlement_synced", True):
                    reasons.append("Entitlement sync mismatch (captured payment vs inactive plan)")
            elif r.tool_name == "check_creator_payout" and r.result.get("found"):
                for p in r.result["payouts"]:
                    if p.get("status") == "on_hold":
                        reasons.append(f"Creator payout on hold: {p.get('hold_reason')}")
            elif r.tool_name == "check_payment_ledger" and r.result.get("found"):
                for txn in r.result["transactions"]:
                    if txn.get("amount_inr", 0) > 999 and txn.get("status") == "captured_mismatch":
                        reasons.append("High-value captured mismatch requires ops sync")

        # Deduplicate while preserving order
        deduped = list(dict.fromkeys(r for r in reasons if r))
        return len(deduped) > 0, deduped

    def _build_draft_prompt(
        self,
        ticket: TicketInput,
        cls_res: ClassificationResult,
        tool_calls: list[ToolCallRecord],
        escalated: bool,
    ) -> str:
        compact_tools = [
            {"tool": t.tool_name, "result": t.result}
            for t in tool_calls
            if t.tool_name != "create_ticket_record"
        ]
        if self.version == "v3":
            return (
                f"Ticket:{ticket.ticket_id} Lang:{cls_res.language} Cat:{cls_res.category.value} "
                f"Escalate:{escalated}\nTools:{json.dumps(compact_tools)}\nMsg:{ticket.message}"
            )
        return (
            f"Ticket ID: {ticket.ticket_id}\n"
            f"User Message: {ticket.message}\n"
            f"Classification: {cls_res.model_dump_json()}\n"
            f"Tool Results: {json.dumps(compact_tools)}\n"
            f"Escalated to Human Review: {escalated}"
        )

    def _parse_draft(self, raw_text: str) -> tuple[DraftResponse | None, str | None]:
        try:
            cleaned = strip_json_fences(raw_text)
            data = json.loads(cleaned)
            return DraftResponse.model_validate(data), None
        except (json.JSONDecodeError, ValidationError) as exc:
            return None, str(exc)
