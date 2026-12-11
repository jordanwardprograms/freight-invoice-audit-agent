# Results: test split, 250 invoices

Model for LLM variants: `claude-haiku-5-5`. Confidence threshold for LLM variants: 0.8.
Synthetic data (see README). `rules_oracle` is an upper bound, not a real system.

| metric | rules | rules_oracle |
|---|---|---|
| accuracy | 68.4% | 100.0% |
| touchless rate | 56.8% | 88.4% |
| touchless accuracy | 100.0% | 100.0% |
| human reviews | 108 | 29 |
| dispute precision | 100.0% | 100.0% |
| dispute recall | 62.0% | 100.0% |
| escalation recall | 100.0% | 100.0% |
| overcharge $ (truth) | $35,241 | $35,241 |
| recovered $ | $28,461 | $35,241 |
| dollar recall | 80.8% | 100.0% |
| over-disputed $ | $0 | $0 |
| missed $ paid | $0 | $0 |
| unapproved charges paid | 0 | 0 |
| valid invoices disputed | 0 | 0 |
| line code accuracy | 86.3% | 100.0% |
| unseen-wording line accuracy | 21.7% | 100.0% |
| avg input tokens | n/a | n/a |
| avg output tokens | n/a | n/a |
| avg latency (s) | n/a | n/a |
| avg tool calls | n/a | n/a |

## Recall by error type

| error type | n | rules | rules_oracle |
|---|---|---|---|
| detention_free_time | 10 | 40.0% | 100.0% |
| duplicate_invoice | 11 | 100.0% | 100.0% |
| fuel_surcharge | 27 | 66.7% | 100.0% |
| linehaul_rate | 31 | 67.7% | 100.0% |
| lumper_over_receipt | 2 | 0.0% | 100.0% |
| math_error | 14 | 57.1% | 100.0% |
| unauthorized_accessorial | 31 | 54.8% | 100.0% |
