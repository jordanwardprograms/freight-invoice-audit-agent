"""Scoring: the business metrics an audit team reports, plus uncertainty.

An invoice is *correct* when the disposition matches ground truth and, for a
dispute, the disputed amount is within tolerance of the true overcharge.
"""
from __future__ import annotations

import random
import re

from .core import Dataset


def _base_desc(d: str) -> str:
    return re.sub(r"\s\(min.*|\s\d+(\.\d+)?%$", "", d)


def effective_disposition(pred: dict, threshold: float | None) -> str:
    if threshold is not None and pred["disposition"] != "review" and pred.get("confidence", 1.0) < threshold:
        return "review"
    return pred["disposition"]


def is_correct(pred_disp: str, pred_amt: float, truth: dict) -> bool:
    if pred_disp != truth["disposition"]:
        return False
    if pred_disp == "dispute":
        return abs(pred_amt - truth["overcharge"]) <= max(1.0, 0.005 * truth["overcharge"])
    return True


def score(ds: Dataset, preds: dict[str, dict], ids: list[str], threshold: float | None = None,
          dev_descriptions: set[str] | None = None) -> dict:
    n = len(ids)
    rows = []
    for iid in ids:
        t, p = ds.truth[iid], preds[iid]
        d = effective_disposition(p, threshold)
        amt = p.get("dispute_amount", 0.0) if d == "dispute" else 0.0
        rows.append((iid, t, p, d, amt, is_correct(d, amt, t)))

    touchless = [r for r in rows if r[3] != "review"]
    true_disp = [r for r in rows if r[1]["disposition"] == "dispute"]
    pred_disp = [r for r in rows if r[3] == "dispute"]
    true_rev = [r for r in rows if r[1]["disposition"] == "review"]

    recovered = sum(min(r[4], r[1]["overcharge"]) for r in pred_disp)
    total_over = sum(r[1]["overcharge"] for r in true_disp)
    over_disputed = sum(max(0.0, r[4] - r[1]["overcharge"]) for r in pred_disp)
    missed = sum(r[1]["overcharge"] for r in true_disp if r[3] == "approve")

    m = {
        "n": n,
        "accuracy": sum(r[5] for r in rows) / n,
        "touchless_rate": len(touchless) / n,
        "touchless_accuracy": (sum(r[5] for r in touchless) / len(touchless)) if touchless else float("nan"),
        "human_reviews": n - len(touchless),
        "dispute_precision": (sum(r[1]["disposition"] == "dispute" for r in pred_disp) / len(pred_disp)) if pred_disp else float("nan"),
        "dispute_recall": (sum(r[3] == "dispute" for r in true_disp) / len(true_disp)) if true_disp else float("nan"),
        "escalation_recall": (sum(r[3] == "review" for r in true_rev) / len(true_rev)) if true_rev else float("nan"),
        "overcharge_dollars": round(total_over, 2),
        "recovered_dollars": round(recovered, 2),
        "dollar_recall": recovered / total_over if total_over else float("nan"),
        "over_disputed_dollars": round(over_disputed, 2),
        "missed_dollars_paid": round(missed, 2),
        "unapproved_charges_paid": sum(r[3] == "approve" for r in true_rev),
        "valid_invoices_disputed": sum(r[1]["disposition"] == "approve" and r[3] == "dispute" for r in rows),
    }

    # Recall by error type: was an invoice with this error disputed?
    by_type: dict[str, list[int]] = {}
    for r in true_disp:
        for e in set(r[1]["error_types"]):
            by_type.setdefault(e, []).append(int(r[3] == "dispute"))
    m["recall_by_error_type"] = {k: {"n": len(v), "recall": sum(v) / len(v)} for k, v in sorted(by_type.items())}

    # Line classification accuracy, overall and on wordings never seen in dev.
    tot = ok = unseen_tot = unseen_ok = 0
    for iid, t, p, *_ in rows:
        codes = p.get("line_codes") or []
        for i, ln in enumerate(ds.invoices[iid]["lines"]):
            truth_code = t["line_codes"][i]
            hit = i < len(codes) and codes[i] == truth_code
            tot += 1
            ok += hit
            if dev_descriptions is not None and _base_desc(ln["description"]) not in dev_descriptions:
                unseen_tot += 1
                unseen_ok += hit
    m["line_code_accuracy"] = ok / tot if tot else float("nan")
    if dev_descriptions is not None:
        m["unseen_wording_lines"] = unseen_tot
        m["unseen_wording_accuracy"] = unseen_ok / unseen_tot if unseen_tot else float("nan")

    metas = [p.get("meta") for _, _, p, *_ in rows if p.get("meta")]
    if metas:
        m["avg_input_tokens"] = sum(x["usage"]["input_tokens"] for x in metas) / len(metas)
        m["avg_output_tokens"] = sum(x["usage"]["output_tokens"] for x in metas) / len(metas)
        m["avg_latency_s"] = sum(x["latency_s"] for x in metas) / len(metas)
        m["avg_tool_calls"] = sum(x["tool_calls"] for x in metas) / len(metas)
    g: dict[str, int] = {}
    for _, _, p, *_ in rows:
        if p.get("guardrail"):
            g[p["guardrail"]] = g.get(p["guardrail"], 0) + 1
    m["guardrail_triggers"] = g
    m["_correct"] = {r[0]: r[5] for r in rows}
    return m


def dev_wordings(ds: Dataset) -> set[str]:
    return {_base_desc(ln["description"]) for iid in ds.splits["dev"] for ln in ds.invoices[iid]["lines"]}


def bootstrap_ci(values: list[float], stat=lambda v: sum(v) / len(v), reps: int = 2000, seed: int = 0):
    rng = random.Random(seed)
    n = len(values)
    sims = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(reps))
    return sims[int(0.025 * reps)], sims[int(0.975 * reps) - 1]


def paired_diff(ids: list[str], a: dict[str, bool], b: dict[str, bool]) -> dict:
    """Accuracy of b minus a on the same invoices, with a bootstrap 95% CI."""
    diffs = [int(b[i]) - int(a[i]) for i in ids]
    lo, hi = bootstrap_ci(diffs)
    return {"diff": sum(diffs) / len(diffs), "ci95": (lo, hi),
            "fixed": [i for i in ids if b[i] and not a[i]], "regressed": [i for i in ids if a[i] and not b[i]]}


def promotion_gate(cand: dict, base: dict, diff: dict, min_touchless_acc: float = 0.97) -> dict:
    checks = {
        "accuracy_gain_significant": diff["ci95"][0] > 0,
        f"touchless_accuracy_at_least_{min_touchless_acc:.0%}": cand["touchless_accuracy"] >= min_touchless_acc,
        "no_more_unapproved_charges_paid": cand["unapproved_charges_paid"] <= base["unapproved_charges_paid"],
        "no_more_valid_invoices_disputed": cand["valid_invoices_disputed"] <= base["valid_invoices_disputed"],
    }
    return {"promote": all(checks.values()), "checks": checks}
