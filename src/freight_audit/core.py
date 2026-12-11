"""Dataset access and the deterministic audit tools.

These functions are shared: the rules baseline calls them directly, and the
agent calls them as tools. Giving every variant the same tools keeps the
comparison fair: the only difference between variants is how they read the
invoice and decide, not what data they can see.
"""
from __future__ import annotations

import json
import re
from functools import cached_property
from pathlib import Path

from .contracts import CHARGE_CODES, expected_charge, within_tolerance


class Dataset:
    def __init__(self, data_dir: str | Path = "data"):
        d = Path(data_dir)
        self.contracts = {c["carrier_id"]: c for c in json.loads((d / "contracts.json").read_text())}
        self.shipments = {s["shipment_id"]: s for s in json.loads((d / "shipments.json").read_text())}
        self.invoices = {i["invoice_id"]: i for i in json.loads((d / "invoices.json").read_text())}
        self.truth = json.loads((d / "truth.json").read_text())
        self.splits = json.loads((d / "splits.json").read_text())

    # ---- tool: shipment lookup ---------------------------------------------
    def lookup_shipment(self, reference: str, carrier_id: str) -> dict:
        """Resolve a messy invoice reference ("BOL 4417", "SHP004417") to a shipment."""
        nums = {int(n) for n in re.findall(r"\d+", reference)}
        hits = [s for s in self.shipments.values()
                if s["carrier_id"] == carrier_id and int(s["shipment_id"].split("-")[1]) in nums]
        if len(hits) == 1:
            return {"found": True, "shipment": hits[0]}
        return {"found": False, "candidates": [h["shipment_id"] for h in hits],
                "message": "no unique shipment for this carrier and reference"}

    @cached_property
    def _invoice_shipment(self) -> dict[str, str | None]:
        out = {}
        for inv in self.invoices.values():
            r = self.lookup_shipment(inv["shipment_reference"], inv["carrier_id"])
            out[inv["invoice_id"]] = r["shipment"]["shipment_id"] if r["found"] else None
        return out

    # ---- tool: duplicate check ---------------------------------------------
    def find_prior_invoices(self, shipment_id: str, invoice_id: str) -> list[dict]:
        """Invoices received *before* this one that bill the same shipment."""
        cur = self.invoices[invoice_id]
        key = (cur["invoice_date"], invoice_id)
        out = []
        for iid, sid in self._invoice_shipment.items():
            if sid != shipment_id or iid == invoice_id:
                continue
            other = self.invoices[iid]
            if (other["invoice_date"], iid) < key:
                out.append({"invoice_id": iid, "carrier_invoice_number": other["carrier_invoice_number"],
                            "invoice_date": other["invoice_date"], "invoice_total": other["invoice_total"]})
        return out

    # ---- tool: contract pricing --------------------------------------------
    def price_charge(self, shipment_id: str, charge_code: str) -> dict:
        if charge_code not in CHARGE_CODES:
            return {"status": "error", "message": f"unknown charge code; use one of {CHARGE_CODES}"}
        s = self.shipments[shipment_id]
        return expected_charge(self.contracts[s["carrier_id"]], s, charge_code)

    def contract_summary(self, carrier_id: str) -> dict:
        c = self.contracts[carrier_id]
        return {k: c[k] for k in ("carrier_id", "carrier_name", "mode", "accessorials", "fuel_schedule")} | (
            {"discount_pct": c["discount_pct"]} if "discount_pct" in c else {})


def audit_with_codes(ds: Dataset, invoice: dict, shipment_id: str | None, line_codes: list[str]) -> dict:
    """Deterministic audit once every line has a charge code.

    Returns a result in the common output format (see README). This is the
    whole rules engine minus description parsing, and it is also the
    guardrail the agent's decisions are checked against.
    """
    if shipment_id is None:
        return {"disposition": "review", "dispute_amount": 0.0, "findings": [],
                "reason": "could not match invoice to a shipment"}
    prior = ds.find_prior_invoices(shipment_id, invoice["invoice_id"])
    if prior:
        return {"disposition": "dispute", "dispute_amount": invoice["invoice_total"],
                "findings": [{"line_index": None, "charge_code": None, "issue": "duplicate_invoice",
                              "billed": invoice["invoice_total"], "expected": 0.0,
                              "note": f"shipment already billed on {prior[0]['invoice_id']}"}],
                "reason": "duplicate invoice"}
    findings, review = [], []
    over = 0.0
    for i, (ln, code) in enumerate(zip(invoice["lines"], line_codes)):
        if code == "UNKNOWN":
            review.append(f"line {i} '{ln['description']}' could not be classified")
            continue
        p = ds.price_charge(shipment_id, code)
        if p["status"] == "not_in_contract":
            review.append(f"line {i} {code} not in contract")
            continue
        if not within_tolerance(ln["amount"], p["expected"]):
            delta = round(ln["amount"] - p["expected"], 2)
            over += delta
            issue = "not_authorized" if p["status"] == "not_authorized" else "overbilled"
            findings.append({"line_index": i, "charge_code": code, "issue": issue, "billed": ln["amount"],
                             "expected": p["expected"], "note": p["basis"]})
    if review:
        return {"disposition": "review", "dispute_amount": 0.0, "findings": findings, "reason": "; ".join(review)}
    over = round(over, 2)
    if over > 0:
        return {"disposition": "dispute", "dispute_amount": over, "findings": findings,
                "reason": f"{len(findings)} line(s) above contract"}
    return {"disposition": "approve", "dispute_amount": 0.0, "findings": [], "reason": "all lines match contract"}
