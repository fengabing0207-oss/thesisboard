"""Streamlit adapter. The service and rules are identical to the HTTP path."""
from __future__ import annotations

import json
import os
import uuid

import psycopg
import streamlit as st

from src.pre_trade_check import EventType, InstrumentType, Level, PlannedAction
from .auth import principal_from_claims
from .domain import CheckError, digest
from .repository import PostgresRepository
from .service import CheckService


def identity():
    if not st.user.is_logged_in:
        return None
    return principal_from_claims(dict(st.user), issuer=os.environ["THESISBOARD_OIDC_ISSUER"],
                                 audience=os.environ["THESISBOARD_OIDC_AUDIENCE"])


def render():
    st.header("Pre-Trade Check")
    st.caption("Record your own limits and reasoning. A completed check is not a trading recommendation.")
    if not all(os.getenv(name) for name in ("THESISBOARD_PRIVATE_DATABASE_URL", "THESISBOARD_OIDC_ISSUER", "THESISBOARD_OIDC_AUDIENCE")):
        st.info("Private checks require sign-in and configured private storage. See the private-check deployment guide.")
        return
    try:
        user = identity()
    except CheckError:
        st.warning("Your sign-in has expired. Sign out and sign in again.")
        if st.button("Sign out"):
            st.logout()
        return
    if user is None:
        st.info("Sign in to submit a check and view your private history.")
        if st.button("Sign in"):
            st.login()
        return
    if st.session_state.get("private_owner") != user.user_id:
        for key in list(st.session_state):
            if key.startswith("private_"):
                del st.session_state[key]
        st.session_state["private_owner"] = user.user_id
    if st.button("Sign out"):
        st.logout()
        return
    service = CheckService(PostgresRepository(os.environ["THESISBOARD_PRIVATE_DATABASE_URL"]))
    st.session_state.setdefault("private_submission_key", uuid.uuid4().hex)
    if st.button("Start a new check"):
        st.session_state["private_submission_key"] = uuid.uuid4().hex
        st.session_state.pop("private_payload_hash", None)
        st.session_state.pop("private_result", None)
    with st.form("pre_trade_check_form"):
        st.subheader("Trade setup")
        ticker = st.text_input("Ticker")
        action = st.selectbox("Planned action", [x.value for x in PlannedAction])
        instrument = st.selectbox("Instrument", [x.value for x in InstrumentType])
        event = st.selectbox("Event type", ["unknown"] + [x.value for x in EventType])
        event_date = st.date_input("Event date (leave blank if unknown)", value=None)
        expiry = st.date_input("Actual option expiry (if applicable)", value=None)
        horizon = st.number_input("Planned holding days", min_value=1, value=None, step=1)
        expectation = st.selectbox("Market expectation", ["unknown"] + [x.value for x in Level])
        runup = st.selectbox("Recent large run-up / possible chase?", ["unknown", "No", "Yes"])
        entry = st.text_area("Entry thesis")
        risk = st.text_area("Risk thesis")
        invalidation = st.text_input("Invalidation rule")
        confidence = st.selectbox("Confidence in your thesis", ["unknown"] + [x.value for x in Level])
        position = st.number_input("Position size (% of portfolio)", min_value=0.0, max_value=100.0, value=None)
        loss_unit = st.selectbox("Max loss unit", ["portfolio_pct", "amount"])
        currency = st.text_input("Currency for amounts (e.g. USD)")
        loss = st.number_input("Max loss you will accept (selected unit)", min_value=0.0, value=None)
        st.subheader("Your rules for this check")
        st.caption("These limits are saved with the result. Editing them creates a new rule version.")
        position_limit = st.number_input("Your position limit (%)", min_value=0.0, max_value=100.0, value=10.0)
        loss_limit = st.number_input("Your loss limit (same unit/currency as above)", min_value=0.0, value=2.0)
        event_window = st.number_input("Event risk window (calendar days)", min_value=0, max_value=365, value=7)
        submitted = st.form_submit_button("Check and save")
    if submitted:
        payload = {"decision": {
            "ticker": ticker, "planned_action": action, "instrument_type": instrument,
            "event_type": event, "event_date": event_date.isoformat() if event_date else None,
            "option_expiry": expiry.isoformat() if expiry else None, "horizon_days": horizon,
            "market_expectation": expectation, "high_runup": {"unknown": "unknown", "No": False, "Yes": True}[runup],
            "entry_thesis": entry, "risk_thesis": risk, "invalidation_rule": invalidation,
            "confidence": confidence, "position_size": position, "max_loss": loss,
            "max_loss_unit": loss_unit, "currency": currency.strip().upper() if loss_unit == "amount" else None,
        }, "rules": {"position_limit_pct": position_limit, "max_loss_limit": loss_limit,
                     "max_loss_unit": loss_unit, "currency": currency.strip().upper() if loss_unit == "amount" else None,
                     "event_window_days": int(event_window)}}
        payload_hash = digest(payload)
        # An intentional edit gets a new key. Retries of the same form retain it,
        # including failures where the database committed before the response was lost.
        if st.session_state.get("private_payload_hash") not in (None, payload_hash):
            st.session_state["private_submission_key"] = uuid.uuid4().hex
        st.session_state["private_payload_hash"] = payload_hash
        try:
            row, created = service.submit(user, st.session_state["private_submission_key"], payload)
            st.session_state["private_result"] = row
            st.success("Saved." if created else "Existing submission recovered; no duplicate created.")
        except CheckError as exc:
            st.error(f"{exc.code}: {exc}")
            if exc.fields:
                st.json(exc.fields)
        except psycopg.Error:
            st.error("Storage unavailable. Retry the same form to recover or save this submission.")
    result = st.session_state.get("private_result")
    if result:
        st.subheader("Heuristic risk check")
        evaluation = result["result"]["evaluation"]
        st.write(f"Status: {evaluation['status']}")
        for reason in evaluation["reasons"]:
            st.write(reason)
        st.json(evaluation["rule_checks"])
        st.caption("Rule version: " + result["rule_version"])
    st.subheader("Your saved records")
    try:
        page = service.history(user, cursor=st.session_state.get("private_cursor"))
        if st.button("First page"):
            st.session_state.pop("private_cursor", None)
            st.rerun()
        if page["next_cursor"] and st.button("Next page"):
            st.session_state["private_cursor"] = page["next_cursor"]
            st.rerun()
        if not page["items"]:
            st.caption("No saved checks on this page.")
            return
        selected = st.selectbox("Saved check", [row["id"] for row in page["items"]])
        record = service.get(user, selected)
        st.json(record)
        st.download_button("Export this check", json.dumps(record, ensure_ascii=False, indent=2), file_name=f"check-{selected}.json", mime="application/json")
        with st.form("decision_event"):
            decision = st.selectbox("Your decision", ["defer", "abandon", "execute", "exception"])
            reason = st.text_area("Decision reason")
            add_event = st.form_submit_button("Append decision")
        if add_event:
            event_payload = {"decision": decision, "reason": reason}
            event_hash = digest({"check_id": selected, **event_payload})
            keys = st.session_state.setdefault("private_event_keys", {})
            key = keys.setdefault(event_hash, uuid.uuid4().hex)
            service.append_event(user, selected, key, event_payload)
            st.success("Decision appended; the original check is preserved.")
            st.rerun()
        if st.button("Start a new decision event"):
            st.session_state["private_event_keys"] = {}
        with st.expander("Imported legacy records (original evaluations)"):
            offset = st.number_input("Legacy page offset", min_value=0, value=0, step=25)
            st.json(service.repository.legacy(service.owner(user), 25, offset))
    except CheckError as exc:
        st.error(f"{exc.code}: {exc}")
    except psycopg.Error:
        st.error("Private history is temporarily unavailable. Saved records have not been replaced.")
