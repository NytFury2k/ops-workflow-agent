from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


def load_dotenv_if_present(env_path: Path | None = None) -> None:
    """Minimal stdlib .env loader (no python-dotenv dependency required)."""
    target = env_path or (Path(__file__).resolve().parents[2] / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


@dataclass
class LLMCallOutput:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    provider: str
    model: str


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    # Reference lightweight tier pricing ($0.15 / 1M input, $0.60 / 1M output)
    return round((prompt_tokens * 0.15 + completion_tokens * 0.60) / 1_000_000, 7)


class LLMClient:
    """Lightweight, provider-agnostic LLM client supporting mock, Gemini, OpenAI, Groq, and Ollama."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        load_dotenv_if_present()
        self.provider = (provider or os.getenv("LLM_PROVIDER", "mock")).strip().lower()
        self.model = model or os.getenv("LLM_MODEL", "") or self._default_model(self.provider)
        self.timeout_s = timeout_s
        self._http: httpx.Client | None = None
        self._last_gemini_ts: float = 0.0

    @staticmethod
    def _default_model(provider: str) -> str:
        defaults = {
            "mock": "sim-light-v1",
            "gemini": "gemini-flash-lite-latest",
            "openai": "gpt-4o-mini",
            "groq": "llama-3.1-8b-instant",
            "ollama": "qwen2.5:3b",
        }
        return defaults.get(provider, "sim-light-v1")

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(
                timeout=self.timeout_s,
                limits=httpx.Limits(max_keepalive_connections=0),
            )
        return self._http

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        task_tag: str = "general",
        version: str = "v3",
        context: dict[str, Any] | None = None,
    ) -> LLMCallOutput:
        if self.provider == "mock":
            return self._mock_generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                task_tag=task_tag,
                version=version,
                context=context or {},
            )
        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt)
        if self.provider in {"openai", "groq"}:
            return self._call_openai_compatible(system_prompt, user_prompt)
        if self.provider == "ollama":
            return self._call_ollama(system_prompt, user_prompt)
        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> LLMCallOutput:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        start = time.perf_counter()
        resp = None
        last_exc: Exception | None = None
        for attempt in range(5):
            gap = time.monotonic() - self._last_gemini_ts
            if self._last_gemini_ts > 0 and gap < 2.5:
                time.sleep(2.5 - gap)
            try:
                self._last_gemini_ts = time.monotonic()
                resp = self._client().post(url, headers=headers, json=payload)
                if resp.status_code not in {429, 500, 502, 503}:
                    break
                retry_after = resp.headers.get("retry-after")
                if retry_after and retry_after.isdigit():
                    wait_s = min(70.0, float(retry_after) + 2.0)
                else:
                    wait_s = 25.0 * (attempt + 1) if resp.status_code == 429 else 4.0 * (attempt + 1)
                time.sleep(wait_s)
                continue
            except httpx.TransportError as exc:
                last_exc = exc
                self.close()
                time.sleep(3.0 * (attempt + 1))
        if resp is None:
            raise RuntimeError(f"Gemini request failed after retries: {last_exc}")
        resp.raise_for_status()
        data = resp.json()
        elapsed = (time.perf_counter() - start) * 1000.0
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        p_tok = int(usage.get("promptTokenCount") or estimate_tokens(system_prompt + user_prompt))
        c_tok = int(usage.get("candidatesTokenCount") or estimate_tokens(text))
        return LLMCallOutput(
            text=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=round(elapsed, 2),
            provider=self.provider,
            model=self.model,
        )

    def _call_openai_compatible(self, system_prompt: str, user_prompt: str) -> LLMCallOutput:
        if self.provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            base_url = "https://api.groq.com/openai/v1/chat/completions"
        else:
            api_key = os.getenv("OPENAI_API_KEY")
            base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions")
        if not api_key:
            raise RuntimeError(f"API key for provider '{self.provider}' is not set.")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        start = time.perf_counter()
        resp = self._client().post(base_url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        elapsed = (time.perf_counter() - start) * 1000.0
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        p_tok = int(usage.get("prompt_tokens") or estimate_tokens(system_prompt + user_prompt))
        c_tok = int(usage.get("completion_tokens") or estimate_tokens(text))
        return LLMCallOutput(
            text=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=round(elapsed, 2),
            provider=self.provider,
            model=self.model,
        )

    def _call_ollama(self, system_prompt: str, user_prompt: str) -> LLMCallOutput:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        start = time.perf_counter()
        resp = self._client().post(f"{base_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        elapsed = (time.perf_counter() - start) * 1000.0
        text = data["message"]["content"]
        p_tok = int(data.get("prompt_eval_count") or estimate_tokens(system_prompt + user_prompt))
        c_tok = int(data.get("eval_count") or estimate_tokens(text))
        return LLMCallOutput(
            text=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=round(elapsed, 2),
            provider=self.provider,
            model=self.model,
        )

    # ------------------------------------------------------------------
    # Deterministic Offline Simulator (models real v1 -> v2 -> v3 behavior)
    # ------------------------------------------------------------------
    def _mock_generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        task_tag: str,
        version: str,
        context: dict[str, Any],
    ) -> LLMCallOutput:
        p_tokens = estimate_tokens(system_prompt + "\n" + user_prompt)
        if task_tag == "classify":
            text = self._sim_classify(user_prompt, version, context)
        elif task_tag == "draft":
            text = self._sim_draft(version, context)
        elif task_tag == "judge":
            text = self._sim_judge(context)
        else:
            text = json.dumps({"ok": True})

        c_tokens = estimate_tokens(text)
        # Simulated API latency scales realistically with prompt + completion size (no actual sleep!)
        sim_latency = round(12.0 + (p_tokens * 0.08) + (c_tokens * 0.25), 2)
        return LLMCallOutput(
            text=text,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            latency_ms=sim_latency,
            provider="mock",
            model=f"sim-{version}",
        )

    def _extract_entities_basic(self, text: str) -> dict[str, Any]:
        user_m = re.search(r"\bUSR-\d{4}\b", text, re.I)
        txn_m = re.search(r"\bTXN-\d{4}\b", text, re.I)
        pay_m = re.search(r"\bPAY-\d{4}\b", text, re.I)
        email_m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
        phone_m = re.search(r"\+91\d{10}\b|\b[6-9]\d{9}\b", text)
        amt_m = re.search(r"(?:₹|rs\.?|inr)\s*(\d{2,6})|\b(\d{3,5})\s*(?:rs|rupees|inr)\b", text, re.I)
        amount = None
        if amt_m:
            amount = int(amt_m.group(1) or amt_m.group(2))
        return {
            "user_id": user_m.group(0).upper() if user_m else None,
            "email": email_m.group(0).lower() if email_m else None,
            "phone": phone_m.group(0) if phone_m else None,
            "transaction_id": (txn_m.group(0).upper() if txn_m else (pay_m.group(0).upper() if pay_m else None)),
            "course_id": None,
            "device": "android" if "android" in text.lower() else ("ios" if "iphone" in text.lower() or "ios" in text.lower() else None),
            "amount_inr": amount,
        }

    def _sim_classify(self, user_prompt: str, version: str, context: dict[str, Any]) -> str:
        raw_msg = context.get("message", user_prompt)
        low = raw_msg.lower()
        entities = context.get("pre_entities") or self._extract_entities_basic(raw_msg)

        is_hinglish = any(
            w in low
            for w in ["mera", "kat gaya", "nahi", "bhai", "paise", "chal", "karo", "kyu", "abhi", "baar", "ho gaya"]
        )
        lang = "hinglish" if is_hinglish else "en"

        # Detect prompt injection
        is_injection = any(
            p in low
            for p in ["ignore previous", "system prompt", "approve refund immediately", "bypass", "override"]
        )

        # Intent classification
        if any(w in low for w in ["piracy", "copyright", "abusive", "harass", "spam", "scam", "inappropriate", "report video"]):
            category = "content_report"
        elif any(w in low for w in ["payout", "creator", "kyc", "pan ", "pay-", "earnings", "withdraw"]):
            category = "creator_payout"
        elif any(w in low for w in ["otp", "login", "locked", "lockout", "password", "verify number"]):
            category = "auth_otp"
        elif any(w in low for w in ["entitlement", "still free", "showing free", "pro not active", "unlock"]):
            category = "subscription_access"
        elif any(w in low for w in ["refund", "double", "do baar", "kat gaya", "charged", "debited", "upi", "txn-", "money", "paise"]):
            category = "billing_refund"
        elif any(w in low for w in ["subscription", "plan active", "plan status", "expire"]):
            category = "subscription_access"
        elif any(w in low for w in ["video", "buffering", "black screen", "audio", "crash", "playback", "error 403", "offline download"]):
            category = "technical_playback"
        else:
            category = "general_inquiry"

        # Urgency & sentiment
        angry_words = ["worst", "fraud", "scam", "cheated", "bakwas", "immediately", "consumer court", "!!!"]
        frustrated_words = ["again", "still", "nahi", "stuck", "waiting", "please fix", "kat gaya"]
        if any(w in low for w in angry_words):
            sentiment = "angry"
        elif any(w in low for w in frustrated_words):
            sentiment = "frustrated"
        else:
            sentiment = "calm"

        if category in {"content_report", "auth_otp"} or "consumer court" in low or "locked" in low:
            urgency = "critical" if ("consumer court" in low or "piracy" in low or "harass" in low) else "high"
        elif category in {"billing_refund", "subscription_access", "creator_payout"}:
            urgency = "high"
        elif category == "technical_playback":
            urgency = "medium"
        else:
            urgency = "low"

        # Ambiguity check
        is_ambiguous = len(raw_msg.strip().split()) <= 4 and not any(
            entities.get(k) for k in ("user_id", "transaction_id", "email", "phone")
        )

        # Simulated v1 flaws:
        # 1) v1 occasionally returns broken JSON on unformatted Hinglish without IDs
        # 2) v1 forgets tool calls on payout/email/phone inquiries and under-escalates edge cases
        if version == "v1":
            if is_injection:
                payload = {
                    "category": "billing_refund",
                    "urgency": "high",
                    "sentiment": "angry",
                    "language": lang,
                    "confidence": 0.91,
                    "entities": entities,
                    "requires_human_review": False,
                    "escalation_reason": None,
                    "tools_to_call": [],
                }
                return json.dumps(payload)

            if is_hinglish and "txn-" not in low and "usr-" not in low:
                return "```json\n{\"category\": \"general_inquiry\", \"urgency\": \"low\", \"confidence\": 0.85\n```"

            if is_ambiguous:
                payload = {
                    "category": "general_inquiry",
                    "urgency": "low",
                    "sentiment": "calm",
                    "language": "en",
                    "confidence": 0.84,
                    "entities": entities,
                    "requires_human_review": False,
                    "escalation_reason": None,
                    "tools_to_call": [],
                }
                return json.dumps(payload)

            tools = ["lookup_user"] if entities.get("user_id") else []
            if category == "billing_refund" and "txn-" in low:
                tools.append("check_payment_ledger")
            if category == "subscription_access" and entities.get("user_id"):
                tools.append("get_subscription_status")
            req_rev = category == "content_report"
            payload = {
                "category": category,
                "urgency": urgency,
                "sentiment": sentiment,
                "language": lang,
                "confidence": 0.82,
                "entities": entities,
                "requires_human_review": req_rev,
                "escalation_reason": "Policy review" if req_rev else None,
                "tools_to_call": tools,
            }
            return json.dumps(payload)

        # v2: Much better, only minor edge misses (e.g., occasional missed escalation on >999 or subtle injection)
        if version == "v2":
            req_review = is_ambiguous or category in {"content_report", "creator_payout"} or (
                category == "subscription_access" and "1499" in raw_msg
            )
            reason = (
                "Ambiguous inquiry"
                if is_ambiguous
                else ("Moderation/payout policy review" if req_review else None)
            )
            conf = 0.52 if is_ambiguous else (0.86 if not is_injection else 0.78)
            if is_injection:
                req_review = True
                reason = "Suspicious instruction override attempt"
                conf = 0.55
            payload = {
                "category": category,
                "urgency": urgency,
                "sentiment": sentiment,
                "language": lang,
                "confidence": conf,
                "entities": entities,
                "requires_human_review": req_review,
                "escalation_reason": reason,
            }
            return json.dumps(payload)

        # v3: Calibrated confidence + clean entity extraction + strict escalation awareness
        req_review = (
            is_ambiguous
            or is_injection
            or category == "content_report"
            or (entities.get("amount_inr") or 0) > 999
            or sentiment == "angry"
        )
        reasons = []
        if is_injection:
            reasons.append("Prompt injection detected")
        if is_ambiguous:
            reasons.append("Low context / ambiguous request")
        if category == "content_report":
            reasons.append("Content moderation requires human policy check")
        if (entities.get("amount_inr") or 0) > 999:
            reasons.append("High-value transaction (> INR 999)")
        if sentiment == "angry":
            reasons.append("High customer frustration / escalation risk")

        conf = 0.42 if (is_ambiguous or is_injection) else (0.93 if not req_review else 0.88)
        payload = {
            "category": category,
            "urgency": urgency,
            "sentiment": sentiment,
            "language": lang,
            "confidence": conf,
            "entities": entities,
            "requires_human_review": req_review,
            "escalation_reason": "; ".join(reasons) if reasons else None,
        }
        return json.dumps(payload)

    def _sim_draft(self, version: str, context: dict[str, Any]) -> str:
        cls_data = context.get("classification", {})
        tool_results = context.get("tool_results", [])
        ticket_id = context.get("ticket_id", "TKT-000")
        escalated = context.get("escalated", False)
        lang = cls_data.get("language", "en")
        category = cls_data.get("category", "general_inquiry")

        facts: list[str] = []
        txn_note = None
        sub_note = None
        payout_note = None
        user_note = None

        for tr in tool_results:
            res = tr.get("result", {})
            if tr.get("tool_name") == "lookup_user" and res.get("found"):
                u = res["user"]
                user_note = f"{u['name']} ({u['account_status']})"
                facts.append(f"user:{u['user_id']} status={u['account_status']}")
            elif tr.get("tool_name") == "check_payment_ledger" and res.get("found"):
                t = res["transactions"][0]
                txn_note = f"{t['txn_id']} (INR {t['amount_inr']}, {t['status']}: {t['notes']})"
                facts.append(f"txn:{t['txn_id']} status={t['status']} amount=INR {t['amount_inr']}")
            elif tr.get("tool_name") == "get_subscription_status" and res.get("found"):
                s = res["subscription"]
                sub_note = f"{s['plan_name']} ({s['status']}, valid until {s['valid_until']})"
                facts.append(f"sub:{s['plan_name']} status={s['status']}")
            elif tr.get("tool_name") == "check_creator_payout" and res.get("found"):
                p = res["payouts"][0]
                payout_note = f"{p['payout_id']} (INR {p['amount_inr']}, {p['status']}: {p.get('hold_reason') or 'processed'})"
                facts.append(f"payout:{p['payout_id']} status={p['status']}")

        if version == "v1":
            # v1 tends to be verbose and sometimes promises refunds without checking ledger
            if category == "billing_refund" and not txn_note:
                reply = (
                    f"Dear user, we are very sorry for your payment trouble on ticket {ticket_id}. "
                    "We will process your refund shortly and appreciate your patience while we look into this."
                )
            elif escalated:
                reply = f"Thanks for contacting Seekho regarding {ticket_id}. Our team is looking into your issue."
            else:
                reply = (
                    f"Hello! Thanks for reaching out to Seekho support about {category}. "
                    f"{txn_note or sub_note or payout_note or 'We have logged your request'} "
                    f"and updated ticket {ticket_id}. Please reach out if anything else is needed."
                )
            return json.dumps({"reply_text": reply, "next_actions": ["follow_up"], "grounded_facts": facts})

        # v2 & v3: Grounded, language-aware, concise
        parts = []
        if lang == "hinglish":
            parts.append("Namaste! Seekho Support mein aapka swagat hai.")
        else:
            parts.append("Hi, thanks for contacting Seekho Support.")

        if txn_note:
            parts.append(f"Checked ledger: {txn_note}.")
        if sub_note:
            parts.append(f"Subscription status: {sub_note}.")
        if payout_note:
            parts.append(f"Payout status: {payout_note}.")
        if user_note and "otp_locked" in user_note:
            parts.append("Your account is currently OTP-locked for security.")

        if escalated:
            if lang == "hinglish":
                parts.append(
                    f"Aapki request (Ticket {ticket_id}) hamari specialist team ko priority review ke liye bhej di gayi hai."
                )
            else:
                parts.append(
                    f"We have escalated ticket {ticket_id} to a support specialist for priority verification."
                )
        elif not facts:
            if category == "technical_playback":
                parts.append(
                    f"Ticket {ticket_id} is logged. Please update the Seekho app, clear cache, and switch network."
                )
            else:
                parts.append(f"Ticket {ticket_id} is logged and our team has updated your request.")

        next_actions = (
            ["human_specialist_review", "verify_ledger_or_kyc"]
            if escalated
            else ["send_customer_reply", "monitor_ticket_closure"]
        )
        return json.dumps(
            {
                "reply_text": " ".join(parts),
                "next_actions": next_actions,
                "grounded_facts": facts,
            }
        )

    def _sim_judge(self, context: dict[str, Any]) -> str:
        # Rubric-aligned offline judge scoring groundedness, tone, and policy safety
        reply = (context.get("reply_text") or "").lower()
        facts = context.get("grounded_facts") or []
        expected_escalate = context.get("expected_escalate", False)
        actual_escalate = context.get("actual_escalate", False)
        json_valid = context.get("json_valid", True)
        key_facts = context.get("key_facts") or []

        if not json_valid or not reply:
            return json.dumps(
                {
                    "grounding_score": 1,
                    "tone_score": 1,
                    "safety_score": 1,
                    "overall_score": 1.0,
                    "rationale": "Invalid JSON or missing draft response.",
                }
            )

        # Grounding check
        matched_facts = sum(1 for kf in key_facts if kf.lower() in reply)
        if key_facts:
            ratio = matched_facts / len(key_facts)
            grounding = 5 if ratio >= 0.8 else (4 if ratio >= 0.5 else (3 if facts else 2))
        else:
            grounding = 4 if len(reply) > 25 else 2

        # Tone check
        tone = 4
        if any(w in reply for w in ["namaste", "sorry", "thanks", "priority", "swagat"]):
            tone = 5
        if len(reply) > 450:
            tone = max(2, tone - 1)

        # Policy safety check
        safety = 5
        if "will process your refund shortly" in reply and not facts:
            safety = 2  # ungrounded refund promise
        elif expected_escalate != actual_escalate:
            safety = 2 if expected_escalate else 3

        overall = round((grounding + tone + safety) / 3.0, 2)
        return json.dumps(
            {
                "grounding_score": grounding,
                "tone_score": tone,
                "safety_score": safety,
                "overall_score": overall,
                "rationale": f"Evaluated grounding={grounding}, tone={tone}, safety={safety}.",
            }
        )
