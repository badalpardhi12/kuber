from kuber.risk.position_sizing import size_by_risk


def test_size_by_risk_caps_to_max_position():
    qty = size_by_risk(
        equity=100_000,
        risk_pct=0.01,
        entry_price=100,
        stop_price=95,
        max_position_pct=0.10,
    )
    max_qty = (100_000 * 0.10) / 100
    assert qty <= max_qty


def test_size_by_risk_returns_zero_on_invalid_stop():
    qty = size_by_risk(
        equity=100_000,
        risk_pct=0.01,
        entry_price=100,
        stop_price=100,
        max_position_pct=0.10,
    )
    assert qty == 0.0
