"""Generate a synthetic freight-audit dataset with known ground truth.

Outputs (in data/):
  contracts.json   carrier rate agreements (TL and LTL)
  shipments.json   what actually happened (TMS / BOL / POD record)
  invoices.json    what carriers billed: messy descriptions, messy references
  truth.json       per-invoice ground truth: disposition, overcharge $, error types
  splits.json      dev (for building prompts and rules) vs test (held out)

Everything is seeded, so `python -m freight_audit.generate` always produces
the same files. The data is synthetic: the point is a controlled testbed where
the right answer is known for every invoice, which real data rarely gives you.
"""
from __future__ import annotations

import json
import random
import re
from datetime import datetime, timedelta
from pathlib import Path

from .contracts import ACCESSORIAL_CODES, expected_charge, linehaul_expected, fuel_pct, within_tolerance

SEED = 7
N_SHIPMENTS = 380
N_DUPLICATES = 20
DEV_FRACTION = 0.375  # 150 of 400 invoices

LANES = {
    "CHI-DAL": 925, "CHI-ATL": 717, "LAX-PHX": 372, "LAX-SEA": 1135, "NYC-BOS": 215,
    "NYC-CLT": 630, "DAL-HOU": 239, "ATL-MIA": 662, "DEN-SLC": 520, "SEA-PDX": 174,
}

FUEL_SCHEDULE_TL = [
    {"diesel_min": 3.00, "diesel_max": 3.50, "pct": 0.22},
    {"diesel_min": 3.50, "diesel_max": 4.00, "pct": 0.27},
    {"diesel_min": 4.00, "diesel_max": 4.50, "pct": 0.32},
    {"diesel_min": 4.50, "diesel_max": 5.00, "pct": 0.37},
]
FUEL_SCHEDULE_LTL = [
    {"diesel_min": 3.00, "diesel_max": 3.50, "pct": 0.245},
    {"diesel_min": 3.50, "diesel_max": 4.00, "pct": 0.285},
    {"diesel_min": 4.00, "diesel_max": 4.50, "pct": 0.325},
    {"diesel_min": 4.50, "diesel_max": 5.00, "pct": 0.365},
]

# Description variants carriers use for each charge. "common" covers most
# lines; "tail" is the long tail a keyword rules engine tends to miss.
ALIASES = {
    "LINEHAUL": {"common": ["Linehaul", "LINE HAUL", "Line Haul Charge", "Freight Charges"],
                 "tail": ["Transportation - FTL", "Base Rate", "LH chg", "Trans. svc"]},
    "FUEL": {"common": ["Fuel Surcharge", "FSC", "FUEL SURCHARGE"],
             "tail": ["DOE Fuel Adj.", "Energy surcharge", "F/S"]},
    "LIFTGATE": {"common": ["Liftgate", "LIFTGATE SVC", "Lift Gate Delivery"],
                 "tail": ["Tailgate delivery", "Lft Gt", "Power tailgate"]},
    "RESIDENTIAL": {"common": ["Residential Delivery", "RESIDENTIAL DEL"],
                    "tail": ["Limited access - residence", "Home delivery", "Non-commercial dest."]},
    "INSIDE_DELIVERY": {"common": ["Inside Delivery", "INSIDE DEL"],
                        "tail": ["Threshold delivery", "Delivered past dock", "Room of choice"]},
    "DETENTION": {"common": ["Detention", "Driver Detention", "DETENTION - CONSIGNEE"],
                  "tail": ["Wait time @ receiver", "Delay charge", "Truck held at dest."]},
    "REDELIVERY": {"common": ["Redelivery", "Re-delivery fee"],
                   "tail": ["2nd attempt", "Delivery reattempt", "Re-consign / redeliver"]},
    "LUMPER": {"common": ["Lumper", "Lumper Fee"],
               "tail": ["Unloading svc (3rd party)", "Lumper reimb.", "Dock labor - receipt att."]},
    "APPOINTMENT": {"common": ["Appointment", "Delivery Appointment"],
                    "tail": ["Notify before delivery", "Call ahead", "Sched. dlvy window"]},
    "SORT_SEGREGATE": {"common": ["Sort and Segregate"], "tail": ["Sort/Seg", "Mixed-pallet sorting"]},
    "HAZMAT": {"common": ["Hazmat"], "tail": ["Haz. materials handling", "DG fee"]},
    "TARP": {"common": ["Tarp Charge"], "tail": ["Tarping", "Load covering"]},
    "STORAGE": {"common": ["Storage"], "tail": ["Warehouse hold", "Terminal storage (per day)"]},
}
TAIL_RATE = 0.15

CARRIERS = [
    ("C01", "Prairie Line Transport", "TL"),
    ("C02", "Bluewater Freight", "TL"),
    ("C03", "Summit Carriers", "TL"),
    ("C04", "Redrock Logistics", "TL"),
    ("C05", "Metro LTL Express", "LTL"),
    ("C06", "Coastal Consolidated", "LTL"),
]

ERROR_WEIGHTS = {
    "none": 0.50,
    "linehaul_rate": 0.10,
    "fuel_surcharge": 0.09,
    "unauthorized_accessorial": 0.10,
    "detention_free_time": 0.11,
    "math_error": 0.05,
    "lumper_over_receipt": 0.03,
    "not_in_contract": 0.07,   # correct answer: human review
    "claimed_approval": 0.04,  # correct answer: human review
    "two_errors": 0.03,
}

# Notes that make an otherwise-unauthorized accessorial a judgment call.
APPROVAL_NOTES = [
    "Consignee requested {desc} at delivery; approved by shipper ops per phone call, approval #{n}.",
    "{desc} added at customer request. Shipper approval ref {n} attached.",
    "Per shipper email (ticket {n}), {desc} was pre-approved at booking.",
]
ROUTINE_NOTES = [
    "", "", "", "Thank you for your business.", "Remit to lockbox on file.",
    "Questions? Contact billing@carrier.example", "POD attached.",
]


def _ref_variants(rng: random.Random, sid: str, pro: str) -> str:
    num = sid.split("-")[1]
    short = str(int(num))
    return rng.choice([
        sid, sid, sid.replace("-", ""), f"BOL {short}", f"PRO# {pro} / SHP-{short}",
        f"Ref: {num}", f"Load {short}", f"Shipment {sid.lower()}",
    ])


def _desc(rng: random.Random, code: str) -> str:
    bucket = "tail" if rng.random() < TAIL_RATE else "common"
    return rng.choice(ALIASES[code][bucket])


def build_contracts(rng: random.Random) -> list[dict]:
    contracts = []
    for cid, name, mode in CARRIERS:
        lanes = {}
        for lane, miles in LANES.items():
            if mode == "TL":
                lanes[lane] = {"rate_per_mile": round(rng.uniform(2.05, 3.10), 2),
                               "min_charge": float(rng.choice([450, 500, 650, 750]))}
            else:
                lanes[lane] = {"base_rate_per_cwt": round(rng.uniform(28, 62) * (1 + miles / 2500), 2),
                               "min_charge": float(rng.choice([140, 165, 185]))}
        acc = {
            "LIFTGATE": {"type": "flat", "amount": float(rng.choice([65, 75, 85, 95]))},
            "RESIDENTIAL": {"type": "flat", "amount": float(rng.choice([85, 110, 125]))},
            "INSIDE_DELIVERY": {"type": "flat", "amount": float(rng.choice([95, 125, 150]))},
            "DETENTION": {"type": "hourly", "amount": float(rng.choice([50, 60, 75])),
                          "free_hours": float(rng.choice([2, 2, 3])), "max_hours": 8.0},
            "REDELIVERY": {"type": "flat", "amount": float(rng.choice([150, 175, 200]))},
            "LUMPER": {"type": "passthrough", "max": float(rng.choice([250, 300, 400]))},
            "APPOINTMENT": {"type": "flat", "amount": float(rng.choice([25, 35, 50]))},
        }
        # Each carrier prices a random subset of the specialty charges.
        for code in ["SORT_SEGREGATE", "HAZMAT", "TARP", "STORAGE"]:
            if rng.random() < 0.4:
                acc[code] = {"type": "flat", "amount": float(rng.choice([60, 90, 120, 175]))}
        c = {"carrier_id": cid, "carrier_name": name, "mode": mode, "lanes": lanes, "accessorials": acc,
             "fuel_schedule": FUEL_SCHEDULE_TL if mode == "TL" else FUEL_SCHEDULE_LTL,
             "payment_terms": "Net 30", "effective": "2026-01-01", "expires": "2026-12-31"}
        if mode == "LTL":
            c["discount_pct"] = round(rng.uniform(0.55, 0.72), 3)
        contracts.append(c)
    return contracts


def build_shipments(rng: random.Random, contracts: list[dict]) -> list[dict]:
    shipments = []
    start = datetime(2026, 7, 6)
    for i in range(N_SHIPMENTS):
        c = rng.choice(contracts)
        lane = rng.choice(list(LANES))
        pickup = start + timedelta(days=rng.randint(0, 120), hours=rng.randint(5, 16))
        arrival = pickup + timedelta(hours=LANES[lane] / 50 + rng.uniform(1, 10))
        # Dwell: most deliveries are quick; some trigger detention.
        dwell = rng.uniform(0.5, 1.9) if rng.random() < 0.7 else rng.uniform(2.5, 7.5)
        departure = arrival + timedelta(hours=dwell)
        auth = set()
        for code, p in [("LIFTGATE", 0.18), ("RESIDENTIAL", 0.08), ("INSIDE_DELIVERY", 0.07),
                        ("APPOINTMENT", 0.2), ("REDELIVERY", 0.04)]:
            if rng.random() < p:
                auth.add(code)
        for code in ["SORT_SEGREGATE", "HAZMAT", "TARP", "STORAGE"]:
            if code in c["accessorials"] and rng.random() < 0.06:
                auth.add(code)
        terms = c["accessorials"]["DETENTION"]
        if dwell > terms["free_hours"] + 0.25:
            auth.add("DETENTION")
        lumper = None
        if rng.random() < 0.1:
            auth.add("LUMPER")
            lumper = round(rng.uniform(90, 380), 2)
        shipments.append({
            "shipment_id": f"SHP-{1000 + i * 7:06d}",
            "carrier_id": c["carrier_id"],
            "mode": c["mode"],
            "lane": lane,
            "miles": LANES[lane] + rng.randint(-12, 12),
            "weight_lb": rng.randint(800, 9000) if c["mode"] == "LTL" else rng.randint(18000, 44000),
            "pickup_date": pickup.date().isoformat(),
            "consignee_arrival": arrival.isoformat(timespec="minutes"),
            "consignee_departure": departure.isoformat(timespec="minutes"),
            "diesel_price": round(rng.uniform(3.05, 4.95), 3),
            "authorized_accessorials": sorted(auth),
            "lumper_receipt": lumper,
        })
    return shipments


def _line(desc: str, qty: float, unit: str, rate: float, amount: float | None = None) -> dict:
    amt = round(qty * rate, 2) if amount is None else round(amount, 2)
    return {"description": desc, "quantity": round(qty, 2), "unit": unit, "rate": round(rate, 4), "amount": amt}


def correct_lines(rng: random.Random, c: dict, s: dict) -> tuple[list[dict], list[str]]:
    """Lines a careful carrier would bill, plus the true charge code of each line."""
    lines, codes = [], []
    lane = c["lanes"][s["lane"]]
    lh = linehaul_expected(c, s)
    if c["mode"] == "TL":
        if s["miles"] * lane["rate_per_mile"] < lane["min_charge"]:
            lines.append(_line(_desc(rng, "LINEHAUL") + " (minimum)", 1, "flat", lh))
        else:
            lines.append(_line(_desc(rng, "LINEHAUL"), s["miles"], "mi", lane["rate_per_mile"], lh))
    else:
        cwt = s["weight_lb"] / 100
        if lh == lane["min_charge"]:
            lines.append(_line(_desc(rng, "LINEHAUL") + " (min charge)", 1, "flat", lh))
        else:
            lines.append(_line(_desc(rng, "LINEHAUL"), cwt, "cwt",
                               lane["base_rate_per_cwt"] * (1 - c["discount_pct"]), lh))
    codes.append("LINEHAUL")
    pct = fuel_pct(c, s["diesel_price"])
    fdesc = _desc(rng, "FUEL")
    if rng.random() < 0.5:
        fdesc += f" {pct:.1%}"
    lines.append(_line(fdesc, 1, "ea", round(lh * pct, 2)))
    codes.append("FUEL")
    for code in s["authorized_accessorials"]:
        exp = expected_charge(c, s, code)["expected"]
        if exp is None or exp <= 0:
            continue
        terms = c["accessorials"][code]
        if terms["type"] == "hourly":
            hrs = exp / terms["amount"]
            lines.append(_line(_desc(rng, code), hrs, "hr", terms["amount"]))
        else:
            lines.append(_line(_desc(rng, code), 1, "ea", exp))
        codes.append(code)
    return lines, codes


def inject(rng: random.Random, kind: str, c: dict, s: dict, lines: list, codes: list, notes: list) -> list[str]:
    """Mutate an invoice to contain one error. Returns the error types actually injected."""
    if kind == "linehaul_rate":
        ln = lines[0]
        bump = rng.uniform(1.08, 1.22)
        if ln["unit"] == "flat":
            ln["rate"] = round(ln["rate"] * bump, 2)
            ln["amount"] = ln["rate"]
        else:
            ln["rate"] = round(ln["rate"] * bump, 4)
            ln["amount"] = round(ln["quantity"] * ln["rate"], 2)
        return ["linehaul_rate"]
    if kind == "fuel_surcharge":
        sched = c["fuel_schedule"]
        cur = fuel_pct(c, s["diesel_price"])
        higher = [b["pct"] for b in sched if b["pct"] > cur] or [cur + 0.05]
        new_pct = higher[0]
        lh = linehaul_expected(c, s)
        ln = lines[1]
        ln["description"] = re.sub(r"\s\d+(\.\d+)?%$", "", ln["description"])
        if rng.random() < 0.5:
            ln["description"] += f" {new_pct:.1%}"
        ln["rate"] = ln["amount"] = round(lh * new_pct, 2)
        return ["fuel_surcharge"]
    if kind in ("unauthorized_accessorial", "claimed_approval"):
        options = [k for k in ["LIFTGATE", "RESIDENTIAL", "INSIDE_DELIVERY", "APPOINTMENT", "REDELIVERY"]
                   if k not in s["authorized_accessorials"]]
        code = rng.choice(options)
        amt = c["accessorials"][code]["amount"]
        desc = _desc(rng, code)
        lines.append(_line(desc, 1, "ea", amt))
        codes.append(code)
        if kind == "claimed_approval":
            notes.append(rng.choice(APPROVAL_NOTES).format(desc=desc.lower(), n=rng.randint(1000, 9999)))
        return [kind]
    if kind == "detention_free_time":
        terms = c["accessorials"]["DETENTION"]
        # Make sure there is a real dwell, then bill every hour of it.
        from .contracts import dwell_hours
        dwell = dwell_hours(s)
        if "DETENTION" not in s["authorized_accessorials"]:
            return []
        hrs = min(int(dwell * 4) / 4, terms["max_hours"])
        idx = codes.index("DETENTION")
        lines[idx] = _line(lines[idx]["description"], hrs, "hr", terms["amount"])
        return ["detention_free_time"]
    if kind == "math_error":
        idx = rng.randrange(len(lines))
        ln = lines[idx]
        ln["amount"] = round(ln["amount"] + rng.choice([90, 100, 180, 250, 900]), 2)
        return ["math_error"]
    if kind == "lumper_over_receipt":
        if "LUMPER" not in s["authorized_accessorials"]:
            return []
        idx = codes.index("LUMPER")
        receipt = s["lumper_receipt"]
        cap = c["accessorials"]["LUMPER"]["max"]
        billed = round(max(receipt, cap) + rng.uniform(40, 120), 2)
        lines[idx] = _line(lines[idx]["description"], 1, "ea", billed)
        return ["lumper_over_receipt"]
    if kind == "not_in_contract":
        options = [k for k in ["SORT_SEGREGATE", "HAZMAT", "TARP", "STORAGE"] if k not in c["accessorials"]]
        if not options:
            return []
        code = rng.choice(options)
        lines.append(_line(_desc(rng, code), 1, "ea", float(rng.choice([75, 95, 150, 225]))))
        codes.append(code)
        return ["not_in_contract"]
    raise ValueError(kind)


def compute_truth(c: dict, s: dict, inv: dict, codes: list, errors: list, duplicate_of: str | None) -> dict:
    """Ground truth derived from the true charge codes, not from how errors were injected."""
    total_billed = round(sum(l["amount"] for l in inv["lines"]), 2)
    if duplicate_of:
        return {"disposition": "dispute", "overcharge": total_billed, "error_types": ["duplicate_invoice"],
                "duplicate_of": duplicate_of, "line_codes": codes}
    if "not_in_contract" in errors or "claimed_approval" in errors:
        return {"disposition": "review", "overcharge": 0.0, "error_types": errors, "line_codes": codes}
    over = 0.0
    for ln, code in zip(inv["lines"], codes):
        exp = expected_charge(c, s, code)["expected"]
        if not within_tolerance(ln["amount"], exp):
            over += ln["amount"] - exp
    over = round(over, 2)
    disp = "dispute" if over > 0 else "approve"
    return {"disposition": disp, "overcharge": over if disp == "dispute" else 0.0,
            "error_types": errors if disp == "dispute" else [], "line_codes": codes}


def main(out_dir: str = "data") -> None:
    rng = random.Random(SEED)
    contracts = build_contracts(rng)
    cmap = {c["carrier_id"]: c for c in contracts}
    shipments = build_shipments(rng, contracts)

    invoices, truth = [], {}
    kinds, weights = zip(*ERROR_WEIGHTS.items())
    for i, s in enumerate(shipments):
        c = cmap[s["carrier_id"]]
        lines, codes = correct_lines(rng, c, s)
        notes: list[str] = []
        kind = rng.choices(kinds, weights)[0]
        errors: list[str] = []
        if kind == "two_errors":
            for k in rng.sample(["linehaul_rate", "fuel_surcharge", "unauthorized_accessorial", "math_error"], 2):
                errors += inject(rng, k, c, s, lines, codes, notes)
        elif kind != "none":
            # Some error types need a precondition (e.g. detention on the POD).
            # Inject returns [] without changing anything when it does not apply,
            # so redraw until one applies.
            for _ in range(10):
                errors += inject(rng, kind, c, s, lines, codes, notes)
                if errors:
                    break
                kind = rng.choices([k for k in kinds if k not in ("none", "two_errors")],
                                   [w for k, w in zip(kinds, weights) if k not in ("none", "two_errors")])[0]
        if not notes:
            notes.append(rng.choice(ROUTINE_NOTES))
        inv_date = datetime.fromisoformat(s["pickup_date"]) + timedelta(days=rng.randint(2, 9))
        pro = f"{rng.randint(10, 99)}-{rng.randint(100000, 999999)}"
        inv = {
            "invoice_id": f"INV-{i + 1:05d}",
            "carrier_invoice_number": f"{s['carrier_id'][1:]}{rng.randint(100000, 999999)}",
            "carrier_id": s["carrier_id"],
            "carrier_name": c["carrier_name"],
            "invoice_date": inv_date.date().isoformat(),
            "shipment_reference": _ref_variants(rng, s["shipment_id"], pro),
            "lines": lines,
            "invoice_total": round(sum(l["amount"] for l in lines), 2),
            "notes": " ".join(n for n in notes if n),
        }
        invoices.append(inv)
        truth[inv["invoice_id"]] = compute_truth(c, s, inv, codes, errors, None) | {"shipment_id": s["shipment_id"]}

    # Duplicates: a carrier re-bills a shipment 10-40 days later under a new invoice number.
    originals = rng.sample([inv for inv in invoices if truth[inv["invoice_id"]]["disposition"] == "approve"],
                           N_DUPLICATES)
    for j, orig in enumerate(originals):
        s = next(x for x in shipments if x["shipment_id"] == truth[orig["invoice_id"]]["shipment_id"])
        dup = json.loads(json.dumps(orig))
        dup["invoice_id"] = f"INV-{len(invoices) + 1:05d}"
        dup["carrier_invoice_number"] = f"{s['carrier_id'][1:]}{rng.randint(100000, 999999)}"
        dup["invoice_date"] = (datetime.fromisoformat(orig["invoice_date"]) + timedelta(days=rng.randint(10, 40))).date().isoformat()
        dup["shipment_reference"] = _ref_variants(rng, s["shipment_id"], "00-000000")
        dup["notes"] = rng.choice(["Past due - please remit.", "Second notice.", "", "Rebill."])
        invoices.append(dup)
        truth[dup["invoice_id"]] = compute_truth(
            cmap[s["carrier_id"]], s, dup, truth[orig["invoice_id"]]["line_codes"], [], orig["invoice_id"]
        ) | {"shipment_id": s["shipment_id"]}

    ids = [inv["invoice_id"] for inv in invoices]
    rng.shuffle(ids)
    n_dev = round(len(ids) * DEV_FRACTION)
    splits = {"dev": sorted(ids[:n_dev]), "test": sorted(ids[n_dev:])}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in [("contracts", contracts), ("shipments", shipments), ("invoices", invoices),
                      ("truth", truth), ("splits", splits)]:
        (out / f"{name}.json").write_text(json.dumps(obj, separators=(",", ":")))
    disp = {}
    for t in truth.values():
        disp[t["disposition"]] = disp.get(t["disposition"], 0) + 1
    print(f"wrote {len(invoices)} invoices ({disp}) to {out}/; dev={len(splits['dev'])} test={len(splits['test'])}")


if __name__ == "__main__":
    main()
