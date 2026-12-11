"""Exercise the agent loop and guardrail with a scripted fake model (no API calls)."""
from types import SimpleNamespace

from freight_audit.agent import audit_agent
from freight_audit.core import Dataset
from freight_audit.llm import LLM


class FakeBlock(dict):
    def model_dump(self):
        return dict(self)


class ScriptedClient:
    """Plays back a fixed sequence of model turns."""
    def __init__(self, turns):
        self.turns = list(turns)
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **req):
        blocks = self.turns.pop(0)
        return SimpleNamespace(content=[FakeBlock(b) for b in blocks], stop_reason="tool_use",
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))


def _tool(id_, name, inp):
    return {"type": "tool_use", "id": id_, "name": name, "input": inp}


def _pick(ds, disposition):
    return next(i for i in ds.splits["test"] if ds.truth[i]["disposition"] == disposition
                and "duplicate_invoice" not in ds.truth[i]["error_types"])


def test_agent_correct_dispute_passes_guardrail():
    ds = Dataset("data")
    iid = _pick(ds, "dispute")
    t, inv = ds.truth[iid], ds.invoices[iid]
    turns = [
        [_tool("t1", "lookup_shipment", {"reference": inv["shipment_reference"], "carrier_id": inv["carrier_id"]})],
        [_tool("t2", "price_charge", {"shipment_id": t["shipment_id"], "charge_code": "LINEHAUL"})],
        [_tool("t3", "submit_audit", {"shipment_id": t["shipment_id"], "line_codes": t["line_codes"],
                                      "disposition": "dispute", "confidence": 0.9, "reason": "x"})],
    ]
    llm = LLM(model="fake", client=ScriptedClient(turns), use_cache=False)
    r = audit_agent(ds, inv, llm)
    assert r["disposition"] == "dispute"
    assert abs(r["dispute_amount"] - t["overcharge"]) < 1.01  # dollars come from the engine
    assert r["meta"]["tool_calls"] == 3


def test_guardrail_blocks_wrong_approval():
    ds = Dataset("data")
    iid = _pick(ds, "dispute")
    t, inv = ds.truth[iid], ds.invoices[iid]
    turns = [[_tool("t1", "submit_audit", {"shipment_id": t["shipment_id"], "line_codes": t["line_codes"],
                                           "disposition": "approve", "confidence": 0.99, "reason": "looks fine"})]]
    r = audit_agent(ds, inv, LLM(model="fake", client=ScriptedClient(turns), use_cache=False))
    assert r["disposition"] == "review" and r["guardrail"] == "conflict"


def test_guardrail_catches_wrong_line_count():
    ds = Dataset("data")
    iid = _pick(ds, "approve")
    t, inv = ds.truth[iid], ds.invoices[iid]
    turns = [[_tool("t1", "submit_audit", {"shipment_id": t["shipment_id"], "line_codes": ["LINEHAUL"],
                                           "disposition": "approve", "confidence": 0.99, "reason": ""})]]
    r = audit_agent(ds, inv, LLM(model="fake", client=ScriptedClient(turns), use_cache=False))
    assert r["guardrail"] == "line_count"
