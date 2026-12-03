"""PostgreSQL only. Explicit ownership filters also protect BYPASSRLS service roles."""
from __future__ import annotations

import hashlib
import uuid
from contextlib import contextmanager
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .domain import CheckError, canonical


def migrate(database_url: str):
    """Versioned, checksum-verified migrations, serialized and atomic per invocation."""
    with psycopg.connect(database_url) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(725631809)")
        conn.execute("CREATE SCHEMA IF NOT EXISTS pretrade_private")
        conn.execute("REVOKE ALL ON SCHEMA pretrade_private FROM PUBLIC")
        conn.execute("CREATE TABLE IF NOT EXISTS pretrade_private.migrations (name text PRIMARY KEY, checksum text NOT NULL, applied_at timestamptz NOT NULL DEFAULT clock_timestamp())")
        for path in sorted((Path(__file__).resolve().parents[2] / "migrations").glob("*.sql")):
            sql = path.read_text()
            checksum = hashlib.sha256(sql.encode()).hexdigest()
            existing = conn.execute("SELECT checksum FROM pretrade_private.migrations WHERE name=%s", (path.name,)).fetchone()
            if existing:
                if existing[0] != checksum:
                    raise RuntimeError("Applied migration checksum changed: " + path.name)
                continue
            conn.execute(sql)
            conn.execute("INSERT INTO pretrade_private.migrations(name, checksum) VALUES (%s,%s)", (path.name, checksum))


def _json(row):
    if row is None:
        raise CheckError("not_found", "Record not found", status=404)
    return {key: value.isoformat() if hasattr(value, "isoformat") else str(value) if isinstance(value, uuid.UUID) else value
            for key, value in row.items()}


class PostgresRepository:
    def __init__(self, database_url: str):
        self.database_url = database_url

    @contextmanager
    def transaction(self, user_id: str):
        if not user_id:
            raise CheckError("unauthorized", "Verified identity required", status=401)
        with psycopg.connect(self.database_url, row_factory=dict_row, connect_timeout=5) as conn:
            conn.execute("SELECT set_config('app.user_id', %s, true)", (user_id,))
            conn.execute("SET LOCAL statement_timeout = '10s'")
            yield conn

    def submit(self, user_id, key, payload_hash, raw, evaluated):
        with self.transaction(user_id) as conn:
            conn.execute("INSERT INTO pretrade_private.rule_versions(version, snapshot) VALUES (%s,%s) ON CONFLICT DO NOTHING",
                         (evaluated["rule_version"], Jsonb(evaluated["rules"])))
            rule = conn.execute("SELECT snapshot FROM pretrade_private.rule_versions WHERE version=%s", (evaluated["rule_version"],)).fetchone()
            if canonical(rule["snapshot"]) != canonical(evaluated["rules"]):
                raise CheckError("rule_conflict", "Immutable rule version conflict", status=409)
            row = conn.execute("""INSERT INTO pretrade_private.checks
                (id, user_id, submission_key, payload_hash, raw_input, normalized_input, rule_version, result)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (user_id, submission_key) DO NOTHING RETURNING *""",
                (uuid.uuid4(), user_id, key, payload_hash, Jsonb(raw), Jsonb(evaluated["normalized_input"]),
                 evaluated["rule_version"], Jsonb(evaluated))).fetchone()
            created = row is not None
            if not created:
                row = conn.execute("SELECT * FROM pretrade_private.checks WHERE user_id=%s AND submission_key=%s", (user_id, key)).fetchone()
                if row["payload_hash"] != payload_hash:
                    raise CheckError("idempotency_conflict", "Submission key already used for different input", status=409)
            return _json(row), created

    def replay(self, user_id, key, payload_hash):
        with self.transaction(user_id) as conn:
            row = conn.execute("SELECT * FROM pretrade_private.checks WHERE user_id=%s AND submission_key=%s", (user_id, key)).fetchone()
            if row is not None:
                if row["payload_hash"] != payload_hash:
                    raise CheckError("idempotency_conflict", "Submission key already used for different input", status=409)
                return _json(row)

    def get(self, user_id, check_id):
        with self.transaction(user_id) as conn:
            row = _json(conn.execute("SELECT * FROM pretrade_private.checks WHERE user_id=%s AND id=%s", (user_id, check_id)).fetchone())
            row["events"] = [_json(event) for event in conn.execute("SELECT * FROM pretrade_private.decision_events WHERE user_id=%s AND check_id=%s ORDER BY created_at,id", (user_id, check_id)).fetchall()]
            return row

    def list(self, user_id, limit=25, cursor=None):
        with self.transaction(user_id) as conn:
            params = [user_id]
            clause = ""
            if cursor:
                clause = " AND (created_at,id) < (%s,%s)"
                params.extend(cursor)
            params.append(limit + 1)
            rows = conn.execute("SELECT * FROM pretrade_private.checks WHERE user_id=%s" + clause + " ORDER BY created_at DESC,id DESC LIMIT %s", params).fetchall()
            return [_json(row) for row in rows[:limit]], len(rows) > limit

    def append_event(self, user_id, check_id, key, payload_hash, decision, reason):
        with self.transaction(user_id) as conn:
            _json(conn.execute("SELECT id FROM pretrade_private.checks WHERE user_id=%s AND id=%s", (user_id, check_id)).fetchone())
            row = conn.execute("""INSERT INTO pretrade_private.decision_events
                (id,user_id,check_id,submission_key,payload_hash,decision,reason) VALUES (%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (user_id,submission_key) DO NOTHING RETURNING *""",
                (uuid.uuid4(), user_id, check_id, key, payload_hash, decision, reason)).fetchone()
            if row is None:
                row = conn.execute("SELECT * FROM pretrade_private.decision_events WHERE user_id=%s AND submission_key=%s", (user_id, key)).fetchone()
                if row["payload_hash"] != payload_hash:
                    raise CheckError("idempotency_conflict", "Event key already used for different input", status=409)
            return _json(row)

    def import_legacy(self, user_id, source_hash, records):
        with self.transaction(user_id) as conn:
            inserted = 0
            for line, record in records:
                inserted += conn.execute("""INSERT INTO pretrade_private.legacy_imports
                    (id,user_id,source_hash,line_number,original_record) VALUES (%s,%s,%s,%s,%s)
                    ON CONFLICT (user_id,source_hash,line_number) DO NOTHING""",
                    (uuid.uuid4(), user_id, source_hash, line, Jsonb(record))).rowcount
            return inserted

    def legacy(self, user_id, limit=25, offset=0):
        with self.transaction(user_id) as conn:
            return [_json(row) for row in conn.execute("SELECT * FROM pretrade_private.legacy_imports WHERE user_id=%s ORDER BY imported_at,id LIMIT %s OFFSET %s", (user_id, limit, offset)).fetchall()]
