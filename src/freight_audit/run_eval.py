"""Run auditor variants on a split and write a results report.

Examples:
  python -m freight_audit.run_eval --variants rules,rules_oracle            # no API key needed
  python -m freight_audit.run_eval --variants rules,llm_only,agent_v1,agent_v2 --split dev --limit 30
  python -m freight_audit.run_eval --variants rules,llm_only,agent_v1,agent_v2 --split test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .core import Dataset
from .metrics import dev_wordings, paired_diff, promotion_gate, score
from .rules import audit_rules, audit_rules_oracle

LLM_VARIANTS = {"llm_only", "agent_v1", "agent_v2"}
THRESHOLDS = [None, 0.5, 0.7, 0.8, 0.9, 0.95]


def run_variant(name: str, ds: Dataset, ids: list[str], model: str, workers: int) -> dict[str, dict]:
    if name == "rules":
        return {i: audit_rules(ds, ds.invoices[i]) for i in ids}
    if name == "rules_oracle":
        return {i: audit_rules_oracle(ds, ds.invoices[i]) for i in ids}
    from .agent import audit_agent, audit_llm_only
    from .llm import LLM
    llm = LLM(model=model)

    def one(i):
        inv = ds.invoices[i]
        try:
            if name == "llm_only":
                return i, audit_llm_only(ds, inv, llm)
            return i, audit_agent(ds, inv, llm, prompt=name)
        except Exception as e:  # a failed call is a human review, and is counted
            return i, {"disposition": "review", "dispute_amount": 0.0, "findings": [], "confidence": 0.0,
                       "reason": f"error: {e}", "guardrail": "api_error"}

    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, (i, r) in enumerate(ex.map(one, ids), 1):
            out[i] = r
            if k % 25 == 0:
                print(f"  {name}: {k}/{len(ids)}", file=sys.stderr)
    return out


def fmt(x, pct=False, money=False):
    if isinstance(x, float) and x != x:
        return "n/a"
    if money:
        return f"${x:,.0f}"
    if pct:
        return f"{x:.1%}"
    return f"{x:,.1f}" if isinstance(x, float) else str(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="rules,rules_oracle,llm_only,agent_v1,agent_v2")
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=os.environ.get("FREIGHT_AUDIT_MODEL", "claude-haiku-5-5"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.8, help="confidence below this goes to a human")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)

    ds = Dataset(a.data)
    ids = ds.splits[a.split][: a.limit] if a.limit else ds.splits[a.split]
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    if any(v in LLM_VARIANTS for v in variants) and not os.environ.get("ANTHROPIC_API_KEY"):
        skipped = [v for v in variants if v in LLM_VARIANTS]
        print(f"ANTHROPIC_API_KEY not set; skipping {skipped}", file=sys.stderr)
        variants = [v for v in variants if v not in LLM_VARIANTS]

    out = Path(a.out)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    devw = dev_wordings(ds)
    preds, scores = {}, {}
    for v in variants:
        print(f"running {v} on {len(ids)} {a.split} invoices", file=sys.stderr)
        preds[v] = run_variant(v, ds, ids, a.model, a.workers)
        tag = v if v.startswith("rules") else f"{v}__{a.model}"
        with open(out / "preds" / f"{tag}__{a.split}.jsonl", "w") as f:
            for i in ids:
                f.write(json.dumps({"invoice_id": i} | preds[v][i]) + "\n")
        th = a.threshold if v in LLM_VARIANTS else None
        scores[v] = score(ds, preds[v], ids, threshold=th, dev_descriptions=devw)

    lines = [f"# Results: {a.split} split, {len(ids)} invoices",
             "",
             f"Model for LLM variants: `{a.model}`. Confidence threshold for LLM variants: {a.threshold}.",
             "Synthetic data (see README). `rules_oracle` is an upper bound, not a real system.",
             "",
             "| metric | " + " | ".join(variants) + " |",
             "|---|" + "---|" * len(variants)]
    rows = [("accuracy", "accuracy", "pct"), ("touchless rate", "touchless_rate", "pct"),
            ("touchless accuracy", "touchless_accuracy", "pct"), ("human reviews", "human_reviews", ""),
            ("dispute precision", "dispute_precision", "pct"), ("dispute recall", "dispute_recall", "pct"),
            ("escalation recall", "escalation_recall", "pct"), ("overcharge $ (truth)", "overcharge_dollars", "money"),
            ("recovered $", "recovered_dollars", "money"), ("dollar recall", "dollar_recall", "pct"),
            ("over-disputed $", "over_disputed_dollars", "money"), ("missed $ paid", "missed_dollars_paid", "money"),
            ("unapproved charges paid", "unapproved_charges_paid", ""),
            ("valid invoices disputed", "valid_invoices_disputed", ""),
            ("line code accuracy", "line_code_accuracy", "pct"),
            ("unseen-wording line accuracy", "unseen_wording_accuracy", "pct"),
            ("avg input tokens", "avg_input_tokens", ""), ("avg output tokens", "avg_output_tokens", ""),
            ("avg latency (s)", "avg_latency_s", ""), ("avg tool calls", "avg_tool_calls", "")]
    for label, key, kind in rows:
        cells = [fmt(scores[v].get(key, float("nan")), pct=kind == "pct", money=kind == "money") for v in variants]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines += ["", "## Recall by error type", "", "| error type | n | " + " | ".join(variants) + " |",
              "|---|---|" + "---|" * len(variants)]
    types = sorted({t for v in variants for t in scores[v]["recall_by_error_type"]})
    for t in types:
        n = next(scores[v]["recall_by_error_type"][t]["n"] for v in variants if t in scores[v]["recall_by_error_type"])
        cells = [fmt(scores[v]["recall_by_error_type"].get(t, {}).get("recall", float("nan")), pct=True) for v in variants]
        lines.append(f"| {t} | {n} | " + " | ".join(cells) + " |")

    summary = {"split": a.split, "n": len(ids), "model": a.model, "threshold": a.threshold,
               "scores": {v: {k: s[k] for k in s if not k.startswith("_")} for v, s in scores.items()}}
    if "rules" in scores and any(v not in ("rules", "rules_oracle") for v in variants):
        lines += ["", "## Each variant vs. the rules baseline (paired, bootstrap 95% CI)", ""]
        summary["vs_rules"] = {}
        for v in variants:
            if v in ("rules", "rules_oracle"):
                continue
            d = paired_diff(ids, scores["rules"]["_correct"], scores[v]["_correct"])
            gate = promotion_gate(scores[v], scores["rules"], d)
            summary["vs_rules"][v] = {"diff": d["diff"], "ci95": d["ci95"], "fixed": d["fixed"],
                                      "regressed": d["regressed"], "gate": gate}
            lines.append(f"**{v}**: accuracy {d['diff']:+.1%} (95% CI {d['ci95'][0]:+.1%} to {d['ci95'][1]:+.1%}); "
                         f"fixes {len(d['fixed'])} invoices, regresses {len(d['regressed'])}.")
            lines.append(f"Promotion gate: **{'PASS' if gate['promote'] else 'FAIL'}** "
                         + ", ".join(f"{k}={'yes' if ok else 'no'}" for k, ok in gate["checks"].items()))
            if d["regressed"]:
                lines.append(f"Regressions to inspect: {', '.join(d['regressed'][:10])}")
            lines.append("")

    llm_vs = [v for v in variants if v in LLM_VARIANTS]
    if llm_vs:
        lines += ["## Confidence threshold sweep (touchless rate / touchless accuracy)", "",
                  "| threshold | " + " | ".join(llm_vs) + " |", "|---|" + "---|" * len(llm_vs)]
        for th in THRESHOLDS:
            cells = []
            for v in llm_vs:
                s = score(ds, preds[v], ids, threshold=th)
                cells.append(f"{s['touchless_rate']:.0%} / {fmt(s['touchless_accuracy'], pct=True)}")
            lines.append(f"| {th if th is not None else 'none'} | " + " | ".join(cells) + " |")
        lines += ["", "Guardrail triggers: " + "; ".join(f"{v}: {scores[v]['guardrail_triggers'] or 'none'}" for v in llm_vs)]

    report = "\n".join(lines) + "\n"
    suffix = "" if a.split == "test" and not a.limit else f"_{a.split}{'_' + str(a.limit) if a.limit else ''}"
    (out / f"RESULTS{suffix}.md").write_text(report)
    (out / f"summary{suffix}.json").write_text(json.dumps(summary, indent=1, default=str))
    print(report)


if __name__ == "__main__":
    main()
