# Automated Ops Workflow Agent + Eval Harness

> **Turn manual, repetitive support operations into a verifiable, tool-grounded AI workflow — with a repeatable `v1 -> v3` eval harness tracking accuracy, policy safety, latency, and token cost.**

Built around real high-volume EdTech & creator-platform support operations (WhatsApp, email, and in-app inquiries in English and Hinglish), this agent triages incoming tickets through a multi-step pipeline: **pre-check & cache $\rightarrow$ structured classification $\rightarrow$ SQLite DB tool lookups $\rightarrow$ confidence/policy gate $\rightarrow$ grounded reply drafting**.

---

## Why This Exists

Support and ops teams handle thousands of repetitive inquiries daily: duplicate UPI charges, payment-captured/plan-inactive sync issues, creator KYC payout holds, OTP lockouts, playback errors, and content moderation reports. Naive single-prompt LLM bots fail in production because they:
- Emit malformed JSON or miss required DB lookups
- Hallucinate refund promises without checking the payment ledger
- Under-escalate angry threats, high-value disputes, ambiguous 1-liners, or prompt-injection attempts
- Waste tokens and latency re-processing identical FAQs

This project solves all four with deterministic guardrails, DB-backed tool use, bounded caching, and an automated evaluation suite (`evals/`) that proves every prompt/workflow iteration quantitatively.

---

## Workflow Architecture

```text
Incoming Ticket (WhatsApp / Email / In-App)
   │
   ▼
[1. Deterministic Pre-Check & Fast-Path (v3)]
   ├── Regex Entity Pre-Extractor (USR-*, TXN-*, PAY-*, email, phone, INR)
   ├── Prompt-Injection Guard ("ignore previous", "approve refund immediately", ...)
   └── Bounded 128-entry LRU FAQ Cache (0-token fast-path for repeated non-account FAQs)
   │
   ▼
[2. Structured Classification & Extraction (Pydantic v2)]
   └── category, urgency, sentiment, language (en/hinglish), confidence, entities, escalation flag
   │
   ▼
[3. Ops Tool Execution (SQLite Ops DB)]
   ├── lookup_user(identifier)              -> user profile & account_status
   ├── get_subscription_status(user_id)     -> plan, expiry, entitlement_synced
   ├── check_payment_ledger(identifier)     -> txn status, amount_inr, reversal ETA
   ├── check_creator_payout(identifier)     -> payout status & KYC hold reason
   └── create_ticket_record(...)            -> persists ticket state & assignee
   │
   ▼
[4. Confidence & Policy Gate]
   ├── Escalate to HUMAN_REVIEW_REQUIRED if ANY trigger fires:
   │     • classification confidence < 0.75 or missing financial account
   │     • high-value dispute (> INR 999) or entitlement_synced == False
   │     • creator payout on_hold or content_report (piracy/harassment)
   │     • critical urgency or prompt-injection attempt
   │     └──▶ flag_for_human_review() (queued with draft payload)
   └── Otherwise -> AUTO_DRAFT_READY
   │
   ▼
[5. Grounded Response Drafting]
   └── Concise, language-matched (English / Hinglish) reply citing verified DB facts only
```

---

## Prompt & Workflow Iteration Log (`v1` $\rightarrow$ `v3`)

Evaluated across **25 curated messy tickets** (`evals/dataset.json`) combining deterministic validators (`evals/deterministic.py`) and rubric-based LLM-as-a-Judge scoring (`evals/judge.py`).

<!-- EVAL_TABLE_START -->
| Version | Strategy | Pass Rate | Valid JSON | Tool Recall | Escalation Acc | LLM Judge (/5) | Avg Tokens | Avg Latency | Cost / 1k Tickets |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` | v1-baseline-verbose | **40.0%** | 92.0% | 70.7% | 72.0% | 4.03 | 761.6 | 108.8 ms | \$0.1786 |
| `v2` | v2-structured-two-step | **88.0%** | 100.0% | 100.0% | 92.0% | 4.73 | 828.7 | 118.1 ms | \$0.1963 |
| `v3` | v3-optimized-gated-cached | **96.0%** | 100.0% | 100.0% | 100.0% | 4.79 | 458.2 | 84.6 ms | \$0.1355 |
<!-- EVAL_TABLE_END -->

### Live Gemini API Benchmark (`gemini-flash-lite-latest`, 8-Ticket Slice)

<!-- LIVE_EVAL_TABLE_START -->
| Version | Strategy | Pass Rate | Valid JSON | Tool Recall | Escalation Acc | LLM Judge (/5) | Avg Tokens | Avg Latency | Cost / 1k Tickets |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` | v1-baseline-verbose | **25.0%** | 100.0% | 54.2% | 87.5% | 4.84 | 1130.1 | 29932.4 ms | \$0.3634 |
| `v2` | v2-structured-two-step | **50.0%** | 87.5% | 100.0% | 62.5% | 4.88 | 1211.9 | 19766.7 ms | \$0.3374 |
| `v3` | v3-optimized-gated-cached | **87.5%** | 100.0% | 100.0% | 100.0% | 5.0 | 661.4 | 26239.9 ms | \$0.2037 |
<!-- LIVE_EVAL_TABLE_END -->

### Key Iteration Insights
| Iteration | What Changed | Outcome |
|---|---|---|
| **`v1` Baseline** | Single verbose system prompt, loose JSON rules, LLM-decided `tools_to_call`, uncalibrated confidence, no retry | Fails JSON on unformatted Hinglish (`92.0%`), misses ledger/payout tools (`70.7%` recall), under-escalates edge cases (`72.0%` acc), and occasionally promises unverified refunds |
| **`v2` Two-Step + Policy** | Split classification & drafting prompts, 3 calibrated few-shot examples, strict JSON retry (`max_retries=1`), deterministic tool routing | Fixes JSON (`100%`) and tool recall (`100%`), jumps pass rate to **88.0%** and judge score to **4.73/5**, but increases token usage (`828.7` avg tokens) and p95 latency (`136.1 ms`) |
| **`v3` Optimized + Gated + Cached** | Compressed system prompts (>50% shorter), deterministic regex entity pre-extraction, prompt-injection guard, strict policy gate, and 128-entry LRU FAQ cache | Hits **96.0%** pass rate, **100%** escalation accuracy, **4.79/5** judge score while cutting avg tokens by **39.8% vs `v1`** (**44.7% vs `v2`**) and p95 latency to **110.23 ms** |

---

## Optimization & Lightweight Design

Designed to run smoothly on modest hardware with minimal disk and memory footprint (~292 KB total project size, zero PyTorch/LangChain/vector-DB dependencies):

1. **In-Memory SQLite Ops DB (`:memory:`)**: Seeds realistic learners, creators, subscriptions, payment ledger entries, and payouts without creating bloated local database files.
2. **Regex Pre-Extraction**: Offloads structured ID parsing (`USR-xxxx`, `TXN-xxxx`, `PAY-xxxx`, emails, `+91` phones, INR amounts) from LLM tokens to sub-millisecond Python regex.
3. **Bounded LRU FAQ Cache (`OrderedDict`, max 128 entries)**: Non-account general/playback queries hit cache on repeat inquiries (`0` LLM tokens, `0` USD cost, sub-ms response).
4. **Provider-Agnostic `httpx` Client**: Talks directly to Gemini, OpenAI, Groq, or local Ollama over raw REST—no heavy vendor SDKs required.

---

## Project Structure

```text
ops-workflow-agent/
├── pyproject.toml
├── .env.example
├── README.md
├── src/ops_agent/
│   ├── models.py          # Pydantic v2 schemas (TicketInput, ClassificationResult, WorkflowResult)
│   ├── db.py              # Lightweight SQLite schema + deterministic ops seed data
│   ├── tools.py           # Typed tool registry with timing & error capture
│   ├── prompts.py         # Versioned v1, v2, v3 prompt & workflow specs
│   ├── llm.py             # Provider-agnostic LLM client (mock, gemini, openai, groq, ollama)
│   ├── workflow.py        # Multi-step agent engine + regex precheck + LRU cache + policy gate
│   ├── cli.py             # Rich CLI for single-ticket triage
│   └── web.py             # FastAPI web demo UI + /api/triage & /api/queue endpoints
├── evals/
│   ├── dataset.json       # 25 ground-truth English & Hinglish support tickets
│   ├── deterministic.py   # JSON, category, tool recall, escalation & refund-safety checks
│   ├── judge.py           # LLM-as-a-Judge evaluator (grounding, tone, safety /5)
│   ├── runner.py          # Side-by-side v1/v2/v3 runner + README table sync
│   └── results/
│       ├── latest_eval.json
│       └── comparison.md
└── tests/
    ├── test_db_and_tools.py
    ├── test_workflow.py
    ├── test_eval_harness.py
    └── test_web.py
```

---

## Quickstart

Requires Python 3.10+ with `pydantic`, `httpx`, `rich`, and `pytest`.

### 1. Run the Test Suite
```powershell
pytest -v
```

### 2. Run the Full `v1` $\rightarrow$ `v3` Eval Harness
```powershell
python -m evals.runner --sync-readme
```
Generates [latest_eval.json](evals/results/latest_eval.json), [comparison.md](evals/results/comparison.md), and updates the comparison table above.

### 3. Launch the Interactive Web Demo (FastAPI)
```powershell
$env:PYTHONPATH="src"; python -m ops_agent.web
```
Then open `http://127.0.0.1:8000` in your browser to test messy Hinglish/English tickets, inspect tool calls & policy gates, and view the live Human Review Queue.

### 4. Triage a Single Messy Ticket via CLI
```powershell
$env:PYTHONPATH="src"; python -m ops_agent.cli -m "Mera 499 do baar kat gaya TXN-8813 USR-1001" -v v3
```
Add `--json` to output machine-readable `WorkflowResult` JSON.

### 5. Run with a Live LLM Provider (Optional)
By default, `LLM_PROVIDER=mock` runs a deterministic offline simulator for zero-cost, reproducible CI. To evaluate against a live model and live LLM-as-a-Judge:

```powershell
# Gemini Flash
$env:GEMINI_API_KEY="your_key_here"
python -m evals.runner --provider gemini --sync-readme

# Or OpenAI / Groq / Local Ollama
python -m evals.runner --provider openai
python -m evals.runner --provider groq
python -m evals.runner --provider ollama
```
