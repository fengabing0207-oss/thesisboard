from datetime import datetime, timezone
from dataclasses import FrozenInstanceError

import pytest

from src.pretrade.domain import CheckError, RuleSet, evaluate

NOW = datetime(2026, 12, 3, 15, tzinfo=timezone.utc)


def payload(**overrides):
    decision = dict(ticker="TEST", planned_action="buy", instrument_type="stock", event_type="pullback",
                    horizon_days=20, market_expectation="medium", confidence="medium", high_runup=False,
                    entry_thesis="Synthetic test thesis", risk_thesis="Synthetic risk", invalidation_rule="Thesis no longer supported",
                    position_size=5, max_loss=1, max_loss_unit="portfolio_pct")
    decision.update(overrides)
    return {"decision": decision, "rules": dict(position_limit_pct=10, max_loss_limit=2, max_loss_unit="portfolio_pct")}


def check(**overrides):
    p = payload(**overrides)
    return evaluate(p["decision"], RuleSet.parse(p["rules"]), as_of=NOW)


@pytest.mark.parametrize("field", ["max_loss", "position_size", "horizon_days"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, -1, "5"])
def test_invalid_numeric_values_are_rejected(field, bad):
    with pytest.raises(CheckError) as error:
        check(**{field: bad})
    assert error.value.code == "invalid_input"
    assert error.value.fields[0]["field"] == field


def test_missing_unknown_and_zero_remain_distinct():
    missing, unknown, zero = check(max_loss=None), check(max_loss="unknown"), check(max_loss=0)
    assert missing["normalized_input"]["states"]["max_loss"] == "missing"
    assert unknown["normalized_input"]["states"]["max_loss"] == "unknown"
    assert zero["normalized_input"]["values"]["max_loss"] == 0
    assert missing["evaluation"]["status"] == unknown["evaluation"]["status"] == "needs_information"
    assert zero["evaluation"]["status"] == "within_rules"


def test_event_and_expiry_are_calendar_based_not_holding_horizon():
    past = check(event_type="earnings", event_date="2026-12-02")
    assert "earnings_imminent" not in past["evaluation"]["active_risk_flags"]
    near = check(event_type="earnings", event_date="2026-12-05", instrument_type="call", option_expiry="2026-12-06", horizon_days=100)
    assert {"short_dated_option", "earnings_imminent", "event_gamble"} <= set(near["evaluation"]["active_risk_flags"])
    long = check(instrument_type="call", option_expiry="2027-01-06", horizon_days=1)
    assert "short_dated_option" not in long["evaluation"]["active_risk_flags"]
    assert check(instrument_type="call")["evaluation"]["status"] == "needs_information"
    assert check(event_type="earnings")["evaluation"]["status"] == "needs_information"
    with pytest.raises(CheckError):
        check(instrument_type="call", option_expiry="2026-12-02")


def test_user_limits_units_and_immutable_versions():
    assert check(position_size=11)["evaluation"]["exceeded"] == ["position_limit"]
    assert check(max_loss=3)["evaluation"]["status"] == "outside_rules"
    result = check(max_loss_unit="amount", currency="USD", max_loss=20)
    assert result["evaluation"]["status"] == "needs_information"
    assert result["evaluation"]["rule_checks"][1]["status"] == "not_comparable"
    rules = RuleSet.parse(payload()["rules"])
    with pytest.raises(FrozenInstanceError):
        rules.position_limit_pct = 11
    changed = RuleSet.parse({**payload()["rules"], "position_limit_pct": 11})
    assert rules.version != changed.version
    assert check() == check()


@pytest.mark.parametrize("override", [{"horizon_days": 1.5}, {"position_size": 101}, {"max_loss": 101},
                                     {"high_runup": 0}, {"event_date": "tomorrow"}])
def test_invalid_ratios_dates_and_booleans(override):
    with pytest.raises(CheckError):
        check(**override)


def test_missing_core_or_placeholder_never_passes():
    for name in ["ticker", "entry_thesis", "risk_thesis", "invalidation_rule", "confidence", "high_runup"]:
        assert check(**{name: None})["evaluation"]["verdict"] == "needs_information"
    assert check(invalidation_rule="TBD")["evaluation"]["verdict"] == "needs_information"
