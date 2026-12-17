# Eval Comparison Report (25 Tickets)

| Version | Strategy | Pass Rate | Valid JSON | Tool Recall | Escalation Acc | LLM Judge (/5) | Avg Tokens | Avg Latency | Cost / 1k Tickets |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` | v1-baseline-verbose | **40.0%** | 92.0% | 70.7% | 72.0% | 4.03 | 761.6 | 108.8 ms | \$0.1786 |
| `v2` | v2-structured-two-step | **88.0%** | 100.0% | 100.0% | 92.0% | 4.73 | 828.7 | 118.1 ms | \$0.1963 |
| `v3` | v3-optimized-gated-cached | **96.0%** | 100.0% | 100.0% | 100.0% | 4.79 | 458.2 | 84.6 ms | \$0.1355 |
