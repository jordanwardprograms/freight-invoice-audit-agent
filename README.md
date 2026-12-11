# Freight Invoice Audit Agent

An LLM agent that audits carrier freight invoices against contract rates and
shipment records, then decides: **pay it, dispute it, or send it to a human.**
It comes with the eval harness I used to decide whether the agent is good
enough to replace a rules engine: a held-out test set, an A/B of prompt
versions, a no-tools LLM variant, a rules baseline, and a promotion gate.

**Status (December 2026):** pipeline, rules baseline, agent, guardrail, and
eval harness are built and tested. The rules baseline results below are real
outputs of this code. LLM variant results are written to
[`results/RESULTS.md`](results/RESULTS.md) by `make eval` and are only reported
once they have actually been run. The data is synthetic (see *Why synthetic*).

## The problem

Shippers overpay carriers through small, repetitive billing errors: a rate
above the contract, a fuel surcharge from the wrong diesel band, a liftgate
nobody asked for, detention billed without the free time, the same load billed
twice. Audit teams catch these by hand, line by line. Rules engines automate
the easy part but stall on messy carrier wording ("Tailgate delivery",
"Truck held at dest.") and push those invoices back to people.

## What it does

```
invoice (messy text) ──> agent (LLM) ──tools──> lookup_shipment     TMS / BOL record
                              │                 find_prior_invoices duplicate check
                              │                 price_charge        contract math (deterministic)
                              ▼
                       submit_audit(line codes, disposition, confidence)
                              │
                     guardrail: re-price with the contract engine
                     agree? ──yes──> approve / dispute (touchless)
                       └─no / low confidence──> human review
```

The model reads and judges; **it never produces the dollar amounts.** Dollars
come from `price_charge`, and the guardrail re-prices every decision. If the
model and the contract engine disagree, a person decides.

## Variants compared

| variant | how it reads lines | who does the math | judgment |
|---|---|---|---|
| `rules` | keyword table built from the dev split | contract engine | fixed rules |
| `llm_only` | LLM, one call, all context in the prompt | **the LLM** | LLM |
| `agent_v1` | LLM with tools, short prompt | contract engine | LLM + guardrail |
| `agent_v2` | LLM with tools, detailed policy prompt | contract engine | LLM + guardrail |
| `rules_oracle` | given the true codes (upper bound only) | contract engine | fixed rules |

## Rules baseline (test split, 250 invoices)

| metric | rules | rules_oracle (upper bound) |
|---|---|---|
| accuracy | 68.4% | 100.0% |
| touchless rate | 56.8% | 88.4% |
| touchless accuracy | 100.0% | 100.0% |
| invoices sent to a human | 108 | 29 |
| dollar recall (overcharge $ recovered) | 80.8% | 100.0% |
| line classification accuracy | 86.3% | 100.0% |
| accuracy on wordings never seen in dev (23 lines) | 21.7% | 100.0% |

Reading it: the rules engine is never wrong when it acts alone, but it hands
43% of invoices to a person, mostly because it cannot read long-tail
wording. The oracle row shows the ceiling if line reading were perfect: that
gap (57% to 88% touchless) is the opportunity the agent is trying to capture,
without giving up the 100% touchless accuracy.

## Metrics

* **Touchless rate:** share of invoices decided with no human.
* **Touchless accuracy:** of those, share decided correctly (right disposition,
  and for disputes, the right amount within $1 or 0.5%).
* **Dollar recall:** overcharge dollars correctly disputed / true overcharge dollars.
* **Escalation recall:** share of invoices that *needed* a human that got one.
* **Safety counters:** unapproved charges paid, valid invoices disputed.
* **Cost:** tokens, latency, and tool calls per invoice.

A candidate is promoted only if it beats the baseline on accuracy with a 95%
bootstrap CI above zero, keeps touchless accuracy at 97% or higher, and does
not pay more unapproved charges or dispute more valid invoices than the
baseline. See `metrics.promotion_gate`.

## Run it

```bash
pip install -e ".[dev]"
make data          # generate the synthetic data (seeded, deterministic; not committed)
make test          # 17 tests, no API key needed
make baseline      # rules + oracle on the test split

export ANTHROPIC_API_KEY=...
make dev-eval      # all variants on 40 dev invoices: iterate prompts here
make eval          # all variants on the held-out test split
```

LLM responses are cached in `.cache/llm/` by a hash of the full request, so
re-running is free and reproducible. Change the model with
`FREIGHT_AUDIT_MODEL=...` or `--model`.

## Why synthetic data

Real freight invoices are confidential, and real audit data rarely has
trustworthy labels. A seeded generator gives a test bed where the right
answer is known for every invoice. The cost is realism: the error mix,
wording variety, and 15% long-tail rate are my assumptions, and they drive
the size of the gap between rules and the agent. `generate.py` keeps these
as named constants so the sensitivity can be tested.

Dataset: 6 carriers (4 truckload, 2 LTL), 10 lanes, 380 shipments, 400
invoices (20 are duplicates), 1,288 invoice lines. Split 150 dev / 250 test;
the prompt examples and the rules keywords come only from the dev split.

## Repo map

```
src/freight_audit/
  contracts.py   contract pricing (single source of truth for dollars)
  generate.py    synthetic contracts, shipments, invoices, ground truth
  core.py        dataset access, tools, deterministic audit engine
  rules.py       keyword rules baseline and oracle
  prompts.py     versioned prompts
  agent.py       tool-use agent, LLM-only variant, guardrail
  llm.py         Anthropic client with request-hash cache
  metrics.py     business metrics, bootstrap CIs, promotion gate
  run_eval.py    CLI that writes results/RESULTS.md
tests/           pricing hand checks, pipeline checks, agent loop with a fake model
docs/WRITEUP.md  full write-up: design choices, trade-offs, limits
```
