"""Deterministic checks. No clock, network, UI or database access."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime

from src.pre_trade_check import (
    EventType, InstrumentType, Level, PlannedAction, ThesisDecision,
    _is_placeholder_invalidation, evaluate_pre_trade_risk,
)

ENGINE_VERSION = "pretrade.v2"


class CheckError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 422, fields=None):
        super().__init__(message)
        self.code, self.status, self.fields = code, status, fields or []


def canonical(value) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CheckError("invalid_input", "Input must contain finite JSON values") from exc


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def invalid(field: str, message: str):
    raise CheckError("invalid_input", "Input validation failed", fields=[{"field": field, "message": message}])


def number(value, field: str, upper=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        invalid(field, "must be a finite number")
    if value < 0 or (upper is not None and value > upper):
        invalid(field, f"must be between 0 and {upper}" if upper is not None else "must be nonnegative")
    return float(value)


@dataclass(frozen=True)
class RuleSet:
    """User-selected limits, immutable and addressed by content + engine hash."""
    position_limit_pct: float
    max_loss_limit: float
    max_loss_unit: str
    currency: str | None = None
    event_window_days: int = 7

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict):
            invalid("rules", "an explicit user rule set is required")
        allowed = set(cls.__dataclass_fields__)
        if set(raw) - allowed:
            invalid("rules", "unknown rule fields")
        unit = raw.get("max_loss_unit")
        if unit not in ("amount", "portfolio_pct"):
            invalid("rules.max_loss_unit", "must be amount or portfolio_pct")
        currency = raw.get("currency")
        if unit == "amount" and (not isinstance(currency, str) or not re.fullmatch(r"[A-Z]{3}", currency)):
            invalid("rules.currency", "three-letter currency is required for amounts")
        if unit == "portfolio_pct" and currency is not None:
            invalid("rules.currency", "omit currency for portfolio percentages")
        window = raw.get("event_window_days", 7)
        if type(window) is not int or not 0 <= window <= 365:
            invalid("rules.event_window_days", "must be an integer from 0 to 365")
        return cls(number(raw.get("position_limit_pct"), "rules.position_limit_pct", 100),
                   number(raw.get("max_loss_limit"), "rules.max_loss_limit", 100 if unit == "portfolio_pct" else None),
                   unit, currency, window)

    def snapshot(self):
        return {"engine_version": ENGINE_VERSION, **asdict(self)}

    @property
    def version(self):
        return digest(self.snapshot())


ENUMS = {"event_type": EventType, "instrument_type": InstrumentType,
         "planned_action": PlannedAction, "market_expectation": Level, "confidence": Level}
TEXT = {"ticker", "theme", "entry_thesis", "risk_thesis", "invalidation_rule", "notes", "currency"}
NUMBERS = {"position_size": 100, "max_loss": None, "horizon_days": 36500}
DATES = {"event_date", "option_expiry"}
ALLOWED = TEXT | set(ENUMS) | set(NUMBERS) | DATES | {"max_loss_unit", "high_runup"}
CORE = {"ticker", "entry_thesis", "risk_thesis", "invalidation_rule", "position_size", "max_loss",
        "max_loss_unit", "horizon_days", "high_runup"} | set(ENUMS)
EVENTS = {"earnings", "guidance", "analyst_day", "product_launch", "macro_event"}
OPTIONS = {"call", "put", "call_spread", "put_spread"}


def normalize(raw: dict) -> dict:
    if not isinstance(raw, dict):
        invalid("decision", "must be an object")
    if set(raw) - ALLOWED:
        invalid("decision", "unknown fields: " + ", ".join(sorted(set(raw) - ALLOWED)))
    values, states = {}, {}
    for key in sorted(ALLOWED):
        value = raw.get(key)
        # Explicit unknown is distinct from omitted/null, blank, and numeric zero.
        if value is None or value == "" or value == "unknown":
            states[key] = "unknown" if value == "unknown" else "missing"
            values[key] = None
            continue
        states[key] = "known"
        if key in TEXT:
            if not isinstance(value, str) or len(value) > 10000:
                invalid(key, "must be text of at most 10000 characters")
            value = value.strip()
            if not value:
                states[key], value = "missing", None
            elif key in {"ticker", "currency"}:
                value = value.upper()
                pattern = r"[A-Z0-9.^=-]{1,20}" if key == "ticker" else r"[A-Z]{3}"
                if not re.fullmatch(pattern, value):
                    invalid(key, "invalid symbol or currency code")
        elif key in ENUMS:
            try:
                value = ENUMS[key](value).value
            except (ValueError, TypeError):
                invalid(key, "unsupported enum value")
        elif key in NUMBERS:
            value = number(value, key, NUMBERS[key])
            if key == "horizon_days":
                if value < 1 or not value.is_integer():
                    invalid(key, "must be a positive integer")
                value = int(value)
        elif key in DATES:
            try:
                value = date.fromisoformat(value).isoformat()
            except (ValueError, TypeError):
                invalid(key, "must be an ISO calendar date")
        elif key == "high_runup":
            if type(value) is not bool:
                invalid(key, "must be true, false, null or unknown")
        elif value not in ("amount", "portfolio_pct"):
            invalid(key, "must be amount or portfolio_pct")
        values[key] = value
    if values["max_loss_unit"] == "portfolio_pct" and values["max_loss"] is not None and values["max_loss"] > 100:
        invalid("max_loss", "portfolio percentage must be between 0 and 100")
    return {"values": values, "states": states}


def evaluate(raw: dict, rules: RuleSet, *, as_of: datetime) -> dict:
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    normalized = normalize(raw)
    values = normalized["values"]
    required = set(CORE)
    if values["event_type"] in EVENTS:
        required.add("event_date")
    if values["instrument_type"] in OPTIONS:
        required.add("option_expiry")
    if values["max_loss_unit"] == "amount":
        required.add("currency")
    missing = sorted(key for key in required if values[key] is None)
    if values["invalidation_rule"] is not None and _is_placeholder_invalidation(values["invalidation_rule"]):
        missing.append("invalidation_rule")
    if values["option_expiry"] and date.fromisoformat(values["option_expiry"]) < as_of.date():
        invalid("option_expiry", "cannot submit an already expired option")
    issues, checks = [], []
    position = values["position_size"]
    checks.append({"rule": "position_limit", "actual": position, "limit": rules.position_limit_pct,
                   "unit": "portfolio_pct", "status": "missing" if position is None else "exceeded" if position > rules.position_limit_pct else "met"})
    comparable = values["max_loss_unit"] == rules.max_loss_unit and (rules.max_loss_unit != "amount" or values["currency"] == rules.currency)
    loss = values["max_loss"]
    checks.append({"rule": "loss_limit", "actual": loss, "limit": rules.max_loss_limit, "unit": rules.max_loss_unit,
                   "currency": rules.currency, "status": "not_comparable" if not comparable else "missing" if loss is None else "exceeded" if loss > rules.max_loss_limit else "met"})
    if not comparable:
        issues.append("Loss and rule units/currencies must match; no currency conversion is inferred.")
    exceeded = [check["rule"] for check in checks if check["status"] == "exceeded"]
    flags, reasons, verdict_value = [], [], "needs_information"
    if not missing:
        model_input = {key: value for key, value in values.items() if key != "high_runup"}
        model_input.update(theme=values["theme"] or "unspecified", notes=values["notes"] or "",
                           decision_id="evaluation", created_at=as_of.isoformat())
        decision = ThesisDecision(**model_input)
        risk, verdict = evaluate_pre_trade_risk(
            decision, high_runup=values["high_runup"], as_of=as_of.date(),
            max_loss_is_portfolio_pct=values["max_loss_unit"] == "portfolio_pct",
            position_limit=rules.position_limit_pct, event_window_days=rules.event_window_days,
        )
        flags, reasons, verdict_value = risk.active(), verdict.reasons, verdict.verdict.value
    if missing or issues:
        status, verdict_value = "needs_information", "needs_information"
    elif exceeded:
        status, verdict_value = "outside_rules", "wait"
    elif flags:
        status = "review_required"
    else:
        status = "within_rules"
    return {"normalized_input": normalized, "rule_version": rules.version, "rules": rules.snapshot(),
            "as_of": as_of.isoformat(), "evaluation": {
                "status": status, "verdict": verdict_value, "active_risk_flags": flags,
                "missing_fields": sorted(set(missing)), "rule_checks": checks, "exceeded": exceeded,
                "reasons": issues + (["Complete: " + ", ".join(sorted(set(missing)))] if missing else []) + reasons,
                "heuristic_only": True, "not_financial_advice": True}}
