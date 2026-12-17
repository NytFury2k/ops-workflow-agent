# Eval Comparison Report (8 Tickets, provider=gemini, model=gemini-flash-lite-latest)

| Version | Strategy | Pass Rate | Valid JSON | Tool Recall | Escalation Acc | LLM Judge (/5) | Avg Tokens | Avg Latency | Cost / 1k Tickets |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` | v1-baseline-verbose | **25.0%** | 100.0% | 54.2% | 87.5% | 4.84 | 1130.1 | 29932.4 ms | \$0.3634 |
| `v2` | v2-structured-two-step | **50.0%** | 87.5% | 100.0% | 62.5% | 4.88 | 1211.9 | 19766.7 ms | \$0.3374 |
| `v3` | v3-optimized-gated-cached | **87.5%** | 100.0% | 100.0% | 100.0% | 5.0 | 661.4 | 26239.9 ms | \$0.2037 |
