"""The LLM variants: a tool-using agent, and a single-call LLM-only auditor.

Agent design (the "hybrid"):
  * The model reads the invoice, calls tools, maps each line to a charge
    code, and proposes a disposition.
  * Dollars never come from the model. After submit_audit, the deterministic
    engine (core.audit_with_codes) re-prices the invoice using the model's
    line codes. If the model and the engine disagree, the invoice goes to a
    human. This guardrail is what makes it safe to let an LLM touch payments.
"""
from __future__ import annotations

import json

from .contracts import CHARGE_CODES
from .core import Dataset, audit_with_codes
from .llm import LLM, parse_json, text_of
from .prompts import PROMPTS

MAX_TURNS = 12

TOOLS = [
    {"name": "lookup_shipment",
     "description": "Find the shipment an invoice refers to. Pass the invoice's shipment_reference and carrier_id.",
     "input_schema": {"type": "object", "properties": {
         "reference": {"type": "string"}, "carrier_id": {"type": "string"}},
         "required": ["reference", "carrier_id"]}},
    {"name": "find_prior_invoices",
     "description": "List invoices received before this one that bill the same shipment (duplicate check).",
     "input_schema": {"type": "object", "properties": {"shipment_id": {"type": "string"}},
                      "required": ["shipment_id"]}},
    {"name": "price_charge",
     "description": "Contract amount for one charge code on a shipment. Returns status "
                    "(priced | not_authorized | not_in_contract), expected dollars, and the basis.",
     "input_schema": {"type": "object", "properties": {
         "shipment_id": {"type": "string"},
         "charge_code": {"type": "string", "enum": CHARGE_CODES}},
         "required": ["shipment_id", "charge_code"]}},
    {"name": "submit_audit",
     "description": "Submit the final audit. Call exactly once, after checking every line.",
     "input_schema": {"type": "object", "properties": {
         "shipment_id": {"type": "string", "description": "Shipment ID, or an empty string if none was found."},
         "line_codes": {"type": "array", "items": {"type": "string", "enum": CHARGE_CODES + ["UNKNOWN"]},
                        "description": "One charge code per invoice line, in order."},
         "disposition": {"type": "string", "enum": ["approve", "dispute", "review"]},
         "confidence": {"type": "number"},
         "reason": {"type": "string"}},
         "required": ["shipment_id", "line_codes", "disposition", "confidence", "reason"]}},
]


def _invoice_view(inv: dict) -> dict:
    """What the model sees: the invoice as a carrier sent it, without internal truth."""
    return {k: inv[k] for k in ("invoice_id", "carrier_invoice_number", "carrier_id", "carrier_name",
                                "invoice_date", "shipment_reference", "lines", "invoice_total", "notes")}


def _run_tool(ds: Dataset, inv: dict, name: str, args: dict) -> dict:
    if name == "lookup_shipment":
        return ds.lookup_shipment(args["reference"], args["carrier_id"])
    if name == "find_prior_invoices":
        if args["shipment_id"] not in ds.shipments:
            return {"error": "unknown shipment_id"}
        return {"prior_invoices": ds.find_prior_invoices(args["shipment_id"], inv["invoice_id"])}
    if name == "price_charge":
        if args["shipment_id"] not in ds.shipments:
            return {"error": "unknown shipment_id"}
        return ds.price_charge(args["shipment_id"], args["charge_code"])
    return {"error": f"unknown tool {name}"}


def reconcile(ds: Dataset, inv: dict, proposal: dict) -> dict:
    """Guardrail: price the model's line codes deterministically and compare."""
    codes = list(proposal.get("line_codes") or [])
    if len(codes) != len(inv["lines"]):
        return {"disposition": "review", "dispute_amount": 0.0, "findings": [], "line_codes": codes,
                "reason": f"guardrail: model returned {len(codes)} codes for {len(inv['lines'])} lines",
                "guardrail": "line_count"}
    sid = proposal.get("shipment_id")
    if sid not in ds.shipments:
        sid = None
    engine = audit_with_codes(ds, inv, sid, codes)
    model_disp = proposal.get("disposition")
    base = {"line_codes": codes, "confidence": float(proposal.get("confidence", 0) or 0),
            "model_disposition": model_disp, "model_reason": proposal.get("reason", "")}
    if model_disp == "review":
        # The model may escalate for reasons the engine cannot see (e.g. claimed approvals).
        return base | {"disposition": "review", "dispute_amount": 0.0, "findings": engine["findings"],
                       "reason": proposal.get("reason", ""), "guardrail": None}
    if engine["disposition"] != model_disp:
        return base | {"disposition": "review", "dispute_amount": 0.0, "findings": engine["findings"],
                       "reason": f"guardrail: model said {model_disp}, contract engine says "
                                 f"{engine['disposition']} ({engine['reason']})", "guardrail": "conflict"}
    return base | engine | {"guardrail": None}


def audit_agent(ds: Dataset, inv: dict, llm: LLM, prompt: str = "agent_v2") -> dict:
    system = PROMPTS[prompt]
    messages = [{"role": "user", "content": "Audit this invoice:\n" + json.dumps(_invoice_view(inv), indent=1)}]
    usage = {"input_tokens": 0, "output_tokens": 0}
    latency, tool_calls = 0.0, 0
    for _turn in range(MAX_TURNS):
        resp = llm.create(system, messages, TOOLS)
        usage["input_tokens"] += resp["usage"]["input_tokens"]
        usage["output_tokens"] += resp["usage"]["output_tokens"]
        latency += resp["latency_s"]
        messages.append({"role": "assistant", "content": resp["content"]})
        uses = [b for b in resp["content"] if b.get("type") == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": "Please finish by calling submit_audit."})
            continue
        results = []
        for u in uses:
            tool_calls += 1
            if u["name"] == "submit_audit":
                out = reconcile(ds, inv, u["input"])
                return out | {"meta": {"usage": usage, "latency_s": round(latency, 2), "turns": _turn + 1,
                                       "tool_calls": tool_calls, "model": llm.model, "prompt": prompt}}
            results.append({"type": "tool_result", "tool_use_id": u["id"],
                            "content": json.dumps(_run_tool(ds, inv, u["name"], u["input"]))})
        messages.append({"role": "user", "content": results})
    return {"disposition": "review", "dispute_amount": 0.0, "findings": [], "confidence": 0.0,
            "reason": "agent hit turn limit", "guardrail": "turn_limit",
            "meta": {"usage": usage, "latency_s": round(latency, 2), "turns": MAX_TURNS,
                     "tool_calls": tool_calls, "model": llm.model, "prompt": prompt}}


def audit_llm_only(ds: Dataset, inv: dict, llm: LLM, prompt: str = "llm_only_v1") -> dict:
    """Same information as the agent, pre-fetched into one prompt; the model does the math."""
    lk = ds.lookup_shipment(inv["shipment_reference"], inv["carrier_id"])
    ctx: dict = {"invoice": _invoice_view(inv)}
    if lk["found"]:
        s = lk["shipment"]
        c = ds.contracts[s["carrier_id"]]
        ctx["shipment"] = s
        ctx["contract"] = ds.contract_summary(s["carrier_id"]) | {"lane_terms": c["lanes"][s["lane"]]}
        ctx["prior_invoices_for_shipment"] = ds.find_prior_invoices(s["shipment_id"], inv["invoice_id"])
    else:
        ctx["shipment"] = None
    resp = llm.create(PROMPTS[prompt], [{"role": "user", "content": json.dumps(ctx, indent=1)}])
    meta = {"usage": resp["usage"], "latency_s": resp["latency_s"], "turns": 1, "tool_calls": 0,
            "model": llm.model, "prompt": prompt}
    try:
        out = parse_json(text_of(resp["content"]))
    except (ValueError, json.JSONDecodeError):
        return {"disposition": "review", "dispute_amount": 0.0, "findings": [], "confidence": 0.0,
                "reason": "unparseable model output", "guardrail": "parse", "meta": meta}
    disp = out.get("disposition") if out.get("disposition") in ("approve", "dispute", "review") else "review"
    return {"disposition": disp, "dispute_amount": float(out.get("dispute_amount") or 0) if disp == "dispute" else 0.0,
            "findings": [], "line_codes": out.get("line_codes", []), "confidence": float(out.get("confidence") or 0),
            "reason": out.get("reason", ""), "guardrail": None, "meta": meta}
