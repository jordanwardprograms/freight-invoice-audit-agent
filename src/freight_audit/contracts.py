"""Contract pricing: the single source of truth for what a charge *should* cost.

Every auditor variant (rules, LLM-only, agent) is graded against amounts
produced by this module, and the agent calls it as a tool. Keeping the money
math deterministic and in one place is a deliberate design choice: LLMs are
good at reading messy text, bad at reliable arithmetic.
"""
from __future__ import annotations

from datetime import datetime

# Canonical charge codes. Anything an auditor cannot map to one of these is
# "UNKNOWN" and must go to a human.
CHARGE_CODES = [
    "LINEHAUL",
    "FUEL",
    "LIFTGATE",
    "RESIDENTIAL",
    "INSIDE_DELIVERY",
    "DETENTION",
    "REDELIVERY",
    "LUMPER",
    "APPOINTMENT",
    "SORT_SEGREGATE",
    "HAZMAT",
    "TARP",
    "STORAGE",
]

ACCESSORIAL_CODES = [c for c in CHARGE_CODES if c not in ("LINEHAUL", "FUEL")]

# Tolerance used everywhere: differences at or under this are not disputed.
# Freight audit teams typically ignore pennies-level rounding noise.
TOLERANCE_ABS = 1.00
TOLERANCE_PCT = 0.005


def within_tolerance(billed: float, expected: float) -> bool:
    diff = billed - expected
    return diff <= max(TOLERANCE_ABS, TOLERANCE_PCT * max(expected, 0.0))


def fuel_pct(contract: dict, diesel_price: float) -> float:
    for band in contract["fuel_schedule"]:
        if band["diesel_min"] <= diesel_price < band["diesel_max"]:
            return band["pct"]
    raise ValueError(f"diesel price {diesel_price} outside fuel schedule")


def linehaul_expected(contract: dict, shipment: dict) -> float:
    lane = contract["lanes"].get(shipment["lane"])
    if lane is None:
        raise KeyError(f"lane {shipment['lane']} not in contract {contract['carrier_id']}")
    if contract["mode"] == "TL":
        raw = shipment["miles"] * lane["rate_per_mile"]
    else:  # LTL: base tariff per hundredweight, minus negotiated discount
        raw = shipment["weight_lb"] / 100 * lane["base_rate_per_cwt"] * (1 - contract["discount_pct"])
    return round(max(raw, lane["min_charge"]), 2)


def dwell_hours(shipment: dict) -> float:
    arr = datetime.fromisoformat(shipment["consignee_arrival"])
    dep = datetime.fromisoformat(shipment["consignee_departure"])
    return round((dep - arr).total_seconds() / 3600, 2)


def expected_charge(contract: dict, shipment: dict, code: str) -> dict:
    """Return what the contract says this charge should be for this shipment.

    Result keys:
      status:   "priced" | "not_authorized" | "not_in_contract"
      expected: dollars (0.0 when not authorized; None when not in contract)
      basis:    human-readable explanation (shown to analysts and to the agent)
    """
    if code == "LINEHAUL":
        exp = linehaul_expected(contract, shipment)
        lane = contract["lanes"][shipment["lane"]]
        if contract["mode"] == "TL":
            basis = f"{shipment['miles']} mi x ${lane['rate_per_mile']:.2f}/mi, min ${lane['min_charge']:.2f}"
        else:
            basis = (f"{shipment['weight_lb']} lb / 100 x ${lane['base_rate_per_cwt']:.2f}/cwt x "
                     f"(1 - {contract['discount_pct']:.0%} discount), min ${lane['min_charge']:.2f}")
        return {"status": "priced", "expected": exp, "basis": basis}

    if code == "FUEL":
        pct = fuel_pct(contract, shipment["diesel_price"])
        lh = linehaul_expected(contract, shipment)
        return {"status": "priced", "expected": round(lh * pct, 2),
                "basis": f"{pct:.1%} of contract linehaul ${lh:.2f} (diesel ${shipment['diesel_price']:.3f})"}

    terms = contract["accessorials"].get(code)
    if terms is None:
        return {"status": "not_in_contract", "expected": None,
                "basis": f"{code} is not priced in {contract['carrier_id']}'s contract; needs approval"}

    if code not in shipment["authorized_accessorials"]:
        return {"status": "not_authorized", "expected": 0.0,
                "basis": f"{code} is not recorded on the BOL/POD for {shipment['shipment_id']}"}

    if terms["type"] == "flat":
        return {"status": "priced", "expected": terms["amount"], "basis": f"flat ${terms['amount']:.2f}"}

    if terms["type"] == "hourly":
        dwell = dwell_hours(shipment)
        billable = min(max(0.0, dwell - terms["free_hours"]), terms["max_hours"])
        billable = int(billable * 4) / 4  # contracts bill in completed quarter hours
        return {"status": "priced", "expected": round(billable * terms["amount"], 2),
                "basis": (f"dwell {dwell:.2f} h - {terms['free_hours']} h free = {billable:.2f} billable h "
                          f"x ${terms['amount']:.2f}/h (cap {terms['max_hours']} h)")}

    if terms["type"] == "passthrough":
        receipt = shipment.get("lumper_receipt") or 0.0
        exp = min(receipt, terms["max"])
        return {"status": "priced", "expected": round(exp, 2),
                "basis": f"receipt ${receipt:.2f}, contract cap ${terms['max']:.2f}"}

    raise ValueError(f"unknown term type {terms['type']}")
