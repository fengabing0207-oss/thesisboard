"""Shared by HTTP and Streamlit; clock and repository are injected for testing."""
from __future__ import annotations

import base64
import json
import uuid
from datetime import datetime, timezone

from .auth import Principal
from .domain import CheckError, RuleSet, canonical, digest, evaluate, invalid


def submission_key(key):
    if not isinstance(key, str) or not 1 <= len(key) <= 128 or not key.strip():
        invalid("submission_key", "a stable key of 1–128 characters is required")
    return key


def record_id(value):
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError):
        raise CheckError("not_found", "Record not found", status=404) from None


class CheckService:
    def __init__(self, repository, clock=lambda: datetime.now(timezone.utc)):
        self.repository, self.clock = repository, clock

    def owner(self, principal):
        if not isinstance(principal, Principal) or not principal.user_id:
            raise CheckError("unauthorized", "Verified identity required", status=401)
        return principal.user_id

    def submit(self, principal, key, payload):
        owner = self.owner(principal)
        submission_key(key)
        if not isinstance(payload, dict) or set(payload) != {"decision", "rules"}:
            invalid("payload", "only decision and rules are accepted; identity is server-owned")
        canonical(payload)
        previous = self.repository.replay(owner, key, digest(payload))
        if previous is not None:
            return previous, False
        rules = RuleSet.parse(payload["rules"])
        result = evaluate(payload["decision"], rules, as_of=self.clock())
        return self.repository.submit(owner, key, digest(payload), payload, result)

    def get(self, principal, check_id):
        return self.repository.get(self.owner(principal), record_id(check_id))

    def history(self, principal, *, limit=25, cursor=None):
        if type(limit) is not int or not 1 <= limit <= 100:
            invalid("limit", "must be an integer from 1 to 100")
        parsed = None
        if cursor:
            try:
                stamp, identity = json.loads(base64.urlsafe_b64decode(cursor))
                stamp = datetime.fromisoformat(stamp)
                if stamp.tzinfo is None:
                    raise ValueError()
                parsed = (stamp, uuid.UUID(identity))
            except (ValueError, TypeError, json.JSONDecodeError):
                invalid("cursor", "invalid page cursor")
        rows, more = self.repository.list(self.owner(principal), limit, parsed)
        next_cursor = None
        if more:
            last = rows[-1]
            next_cursor = base64.urlsafe_b64encode(canonical([last["created_at"], last["id"]]).encode()).decode()
        return {"items": rows, "next_cursor": next_cursor}

    def append_event(self, principal, check_id, key, payload):
        owner = self.owner(principal)
        check_id = record_id(check_id)
        submission_key(key)
        if not isinstance(payload, dict) or set(payload) != {"decision", "reason"}:
            invalid("event", "only decision and reason are accepted")
        if not isinstance(payload["decision"], str) or payload["decision"] not in {"execute", "defer", "abandon", "exception"}:
            invalid("decision", "unsupported decision event")
        reason = payload["reason"]
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 10000:
            invalid("reason", "a reason of 1–10000 characters is required")
        return self.repository.append_event(owner, check_id, key, digest({"check_id": str(check_id), **payload}), payload["decision"], reason)
