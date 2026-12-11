"""Hand-checked pricing cases: the ground truth is only as good as this module."""
from freight_audit.contracts import expected_charge, within_tolerance

TL = {"carrier_id": "T", "mode": "TL",
      "lanes": {"A-B": {"rate_per_mile": 2.50, "min_charge": 500.0}},
      "fuel_schedule": [{"diesel_min": 3.0, "diesel_max": 4.0, "pct": 0.25},
                        {"diesel_min": 4.0, "diesel_max": 5.0, "pct": 0.30}],
      "accessorials": {"LIFTGATE": {"type": "flat", "amount": 75.0},
                       "DETENTION": {"type": "hourly", "amount": 60.0, "free_hours": 2.0, "max_hours": 8.0},
                       "LUMPER": {"type": "passthrough", "max": 250.0}}}
LTL = TL | {"mode": "LTL", "discount_pct": 0.60,
            "lanes": {"A-B": {"base_rate_per_cwt": 50.0, "min_charge": 150.0}}}


def ship(**kw):
    s = {"shipment_id": "SHP-000001", "carrier_id": "T", "lane": "A-B", "miles": 400, "weight_lb": 2000,
         "diesel_price": 4.10, "authorized_accessorials": ["LIFTGATE", "DETENTION"],
         "consignee_arrival": "2026-08-01T10:00", "consignee_departure": "2026-08-01T15:20",
         "lumper_receipt": None}
    return s | kw


def test_tl_linehaul_and_minimum():
    assert expected_charge(TL, ship(), "LINEHAUL")["expected"] == 1000.0       # 400 x 2.50
    assert expected_charge(TL, ship(miles=150), "LINEHAUL")["expected"] == 500.0  # 375 < min 500


def test_ltl_linehaul_discount_and_minimum():
    assert expected_charge(LTL, ship(), "LINEHAUL")["expected"] == 400.0  # 20 cwt x 50 x 0.40
    assert expected_charge(LTL, ship(weight_lb=500), "LINEHAUL")["expected"] == 150.0  # 100 < min


def test_fuel_uses_band_and_contract_linehaul():
    assert expected_charge(TL, ship(), "FUEL")["expected"] == 300.0  # 30% of 1000
    assert expected_charge(TL, ship(diesel_price=3.99), "FUEL")["expected"] == 250.0


def test_detention_free_time_quarter_hours():
    # dwell 5h20m - 2h free = 3.33h -> 3.25 completed quarter hours x $60
    assert expected_charge(TL, ship(), "DETENTION")["expected"] == 195.0


def test_unauthorized_and_not_in_contract():
    assert expected_charge(TL, ship(authorized_accessorials=[]), "LIFTGATE")["status"] == "not_authorized"
    assert expected_charge(TL, ship(), "HAZMAT")["status"] == "not_in_contract"


def test_lumper_capped_at_contract():
    s = ship(authorized_accessorials=["LUMPER"], lumper_receipt=310.0)
    assert expected_charge(TL, s, "LUMPER")["expected"] == 250.0


def test_tolerance():
    assert within_tolerance(100.99, 100.0)
    assert not within_tolerance(101.50, 100.0)
    assert within_tolerance(1004.0, 1000.0)  # 0.4% of 1000
    assert within_tolerance(50.0, 100.0)     # underbilling is never disputed
