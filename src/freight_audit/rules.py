"""Baseline: a keyword rules engine, the way an audit team would first automate.

The keyword table below was written by looking only at the *dev* split's most
frequent descriptions. Anything it cannot classify goes to a human, which is
the safe behavior real rules engines use. `rules_oracle` is an upper bound
that is handed the true charge code for every line: it shows how much of any
gap is about reading descriptions versus everything else.
"""
from __future__ import annotations

import re

from .core import Dataset, audit_with_codes

# Ordered: first match wins. Patterns are matched against an upper-cased
# description with punctuation turned into spaces.
KEYWORDS: list[tuple[str, str]] = [
    (r"\bFUEL\b|\bFSC\b", "FUEL"),
    (r"LINE ?HAUL|FREIGHT CHARGE", "LINEHAUL"),
    (r"LIFT ?GATE", "LIFTGATE"),
    (r"RESIDEN", "RESIDENTIAL"),
    (r"INSIDE", "INSIDE_DELIVERY"),
    (r"DETENTION", "DETENTION"),
    (r"RE ?DELIVER", "REDELIVERY"),
    (r"LUMPER", "LUMPER"),
    (r"APPOINTMENT|\bAPPT\b", "APPOINTMENT"),
    (r"SORT", "SORT_SEGREGATE"),
    (r"HAZMAT", "HAZMAT"),
    (r"TARP", "TARP"),
    (r"STORAGE", "STORAGE"),
]

# A rule an analyst would add after seeing carriers cite off-BOL approvals.
APPROVAL_NOTE = re.compile(r"approv", re.I)


def classify(description: str) -> str:
    text = re.sub(r"[^A-Z0-9%]+", " ", description.upper())
    for pattern, code in KEYWORDS:
        if re.search(pattern, text):
            return code
    return "UNKNOWN"


def audit_rules(ds: Dataset, invoice: dict) -> dict:
    lk = ds.lookup_shipment(invoice["shipment_reference"], invoice["carrier_id"])
    sid = lk["shipment"]["shipment_id"] if lk["found"] else None
    codes = [classify(ln["description"]) for ln in invoice["lines"]]
    result = audit_with_codes(ds, invoice, sid, codes)
    if result["disposition"] == "dispute" and APPROVAL_NOTE.search(invoice.get("notes", "")) and \
            any(f["issue"] == "not_authorized" for f in result["findings"]):
        result = result | {"disposition": "review", "dispute_amount": 0.0,
                           "reason": "carrier cites an approval not on the BOL"}
    return result | {"line_codes": codes, "confidence": 1.0}


def audit_rules_oracle(ds: Dataset, invoice: dict) -> dict:
    t = ds.truth[invoice["invoice_id"]]
    lk = ds.lookup_shipment(invoice["shipment_reference"], invoice["carrier_id"])
    sid = lk["shipment"]["shipment_id"] if lk["found"] else None
    result = audit_with_codes(ds, invoice, sid, t["line_codes"])
    if result["disposition"] == "dispute" and APPROVAL_NOTE.search(invoice.get("notes", "")) and \
            any(f["issue"] == "not_authorized" for f in result["findings"]):
        result = result | {"disposition": "review", "dispute_amount": 0.0}
    return result | {"line_codes": t["line_codes"], "confidence": 1.0}
