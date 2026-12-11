import json

from freight_audit.core import Dataset, audit_with_codes
from freight_audit.generate import main as generate
from freight_audit.rules import audit_rules, audit_rules_oracle, classify
from freight_audit.metrics import score


def test_generation_is_deterministic(tmp_path):
    generate(str(tmp_path / "a"))
    generate(str(tmp_path / "b"))
    for f in ["invoices.json", "truth.json", "splits.json"]:
        assert (tmp_path / "a" / f).read_text() == (tmp_path / "b" / f).read_text()


def test_splits_are_disjoint_and_complete():
    ds = Dataset("data")
    dev, test = set(ds.splits["dev"]), set(ds.splits["test"])
    assert not dev & test
    assert dev | test == set(ds.invoices)


def test_oracle_reproduces_ground_truth():
    """With the true charge codes, the engine must agree with the labels exactly."""
    ds = Dataset("data")
    preds = {i: audit_rules_oracle(ds, inv) for i, inv in ds.invoices.items()}
    assert score(ds, preds, list(ds.invoices))["accuracy"] == 1.0


def test_reference_lookup_handles_formats():
    ds = Dataset("data")
    for inv in ds.invoices.values():
        r = ds.lookup_shipment(inv["shipment_reference"], inv["carrier_id"])
        assert r["found"] and r["shipment"]["shipment_id"] == ds.truth[inv["invoice_id"]]["shipment_id"]


def test_rules_keywords():
    assert classify("FSC 27.0%") == "FUEL"
    assert classify("LIFTGATE SVC") == "LIFTGATE"
    assert classify("Re-delivery fee") == "REDELIVERY"
    assert classify("Tailgate delivery") == "UNKNOWN"  # long-tail wording: rules escalate


def test_rules_never_pay_or_dispute_wrongly_on_test():
    """The baseline is conservative: when it acts alone it is right."""
    ds = Dataset("data")
    ids = ds.splits["test"]
    m = score(ds, {i: audit_rules(ds, ds.invoices[i]) for i in ids}, ids)
    assert m["touchless_accuracy"] == 1.0


def test_duplicates_disputed_in_full():
    ds = Dataset("data")
    dups = [i for i, t in ds.truth.items() if "duplicate_invoice" in t["error_types"]]
    assert dups
    for i in dups:
        inv = ds.invoices[i]
        r = audit_with_codes(ds, inv, ds.truth[i]["shipment_id"], ds.truth[i]["line_codes"])
        assert r["disposition"] == "dispute" and r["dispute_amount"] == inv["invoice_total"]
