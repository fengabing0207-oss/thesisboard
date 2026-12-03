"""These tests require real PostgreSQL; SQLite and mocks cannot satisfy them."""
import copy
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import jwt
import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from src.pretrade.api import create_app
from src.pretrade.auth import JWTVerifier, Principal, principal_from_claims
from src.pretrade.domain import CheckError
from src.pretrade.repository import PostgresRepository, migrate
from src.pretrade.service import CheckService
from test_private_domain import NOW, payload

pytestmark = pytest.mark.postgres
TEST_ROLE_PASSWORD = uuid.uuid4().hex


@pytest.fixture(scope="module")
def database():
    dsn = os.getenv("THESISBOARD_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("THESISBOARD_TEST_DATABASE_URL not configured; PostgreSQL integration NOT verified")
    info = conninfo_to_dict(dsn)
    if not info.get("dbname", "").startswith("test_thesisboard") or info.get("host") not in ("localhost", "127.0.0.1") and not info.get("host", "").startswith("/"):
        raise RuntimeError("Integration tests require an explicitly named local test_thesisboard database")
    migrate(dsn)
    migrate(dsn)
    with psycopg.connect(dsn) as conn:
        conn.execute("""DO $$ BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname='thesisboard_test_runtime') THEN
                CREATE ROLE thesisboard_test_runtime LOGIN NOSUPERUSER NOBYPASSRLS;
            END IF;
        END $$""")
        conn.execute("GRANT USAGE ON SCHEMA pretrade_private TO thesisboard_test_runtime")
        conn.execute(psycopg.sql.SQL("ALTER ROLE thesisboard_test_runtime PASSWORD {}").format(psycopg.sql.Literal(TEST_ROLE_PASSWORD)))
        conn.execute("GRANT SELECT,INSERT ON pretrade_private.rule_versions, pretrade_private.checks, pretrade_private.decision_events, pretrade_private.legacy_imports TO thesisboard_test_runtime")
    return dsn


@pytest.fixture
def service(database):
    return CheckService(PostgresRepository(database), clock=lambda: NOW)


@pytest.fixture
def users():
    return Principal(uuid.uuid4().hex), Principal(uuid.uuid4().hex)


def test_atomic_concurrent_retries_conflicts_and_restart(service, users):
    a, b = users
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: service.submit(a, "same", payload()), range(8)))
    assert sum(created for _, created in results) == 1
    assert len({row["id"] for row, _ in results}) == 1
    original = results[0][0]
    with pytest.raises(CheckError, match="different input"):
        service.submit(a, "same", payload(position_size=6))
    assert service.submit(b, "same", payload())[0]["id"] != original["id"]
    restarted = CheckService(PostgresRepository(service.repository.database_url), clock=lambda: NOW + timedelta(days=10))
    assert restarted.submit(a, "same", payload())[0] == original
    assert restarted.get(a, original["id"])["result"] == original["result"]


def test_ownership_on_reads_events_export_and_pagination(service, users):
    a, b = users
    rows = [service.submit(a, f"key-{i}", payload())[0] for i in range(3)]
    service.submit(b, "their-record", payload())
    first = service.history(a, limit=2)
    second = service.history(a, limit=2, cursor=first["next_cursor"])
    assert len(first["items"]) == 2 and len(second["items"]) == 1
    assert {row["id"] for row in first["items"] + second["items"]} == {row["id"] for row in rows}
    with pytest.raises(CheckError) as error:
        service.get(b, rows[0]["id"])
    assert error.value.status == 404
    event = {"decision": "exception", "reason": "Synthetic explicit decision"}
    with pytest.raises(CheckError):
        service.append_event(b, rows[0]["id"], "event", event)
    added = service.append_event(a, rows[0]["id"], "event", event)
    assert added == service.append_event(a, rows[0]["id"], "event", event)
    with pytest.raises(CheckError):
        service.append_event(a, rows[1]["id"], "event", event)
    loaded = service.get(a, rows[0]["id"])
    assert loaded["result"] == rows[0]["result"] and len(loaded["events"]) == 1


def test_rls_and_bypass_service_role_both_enforce_ownership(database, service, users):
    a, b = users
    row = service.submit(a, "saved", payload())[0]
    restricted_dsn = make_conninfo(database, user="thesisboard_test_runtime", password=TEST_ROLE_PASSWORD)
    restricted = CheckService(PostgresRepository(restricted_dsn), clock=lambda: NOW)
    assert restricted.get(a, row["id"])["id"] == row["id"]
    with restricted.repository.transaction(b.user_id) as conn:
        # Deliberately omit the application predicate: RLS still denies access.
        assert conn.execute("SELECT * FROM pretrade_private.checks WHERE id=%s", (row["id"],)).fetchall() == []
    with pytest.raises(CheckError):
        service.get(b, row["id"])  # privileged connection bypasses RLS, explicit filter still applies
    with psycopg.connect(database) as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("UPDATE pretrade_private.checks SET raw_input='{}' WHERE id=%s", (row["id"],))


def test_transaction_failure_rolls_back_rules_and_check(database, service, users):
    a, _ = users
    unique = payload()
    unique["rules"]["max_loss_limit"] = 1.23456789
    from src.pretrade.domain import RuleSet
    version = RuleSet.parse(unique["rules"]).version
    with psycopg.connect(database) as conn:
        conn.execute("""CREATE OR REPLACE FUNCTION pretrade_private.test_interrupt() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN IF NEW.submission_key='interrupt' THEN RAISE EXCEPTION 'simulated interruption'; END IF; RETURN NEW; END $$""")
        conn.execute("CREATE TRIGGER test_interrupt BEFORE INSERT ON pretrade_private.checks FOR EACH ROW EXECUTE FUNCTION pretrade_private.test_interrupt()")
    try:
        with pytest.raises(psycopg.Error):
            service.submit(a, "interrupt", unique)
        with psycopg.connect(database) as conn:
            assert conn.execute("SELECT count(*) FROM pretrade_private.checks WHERE user_id=%s", (a.user_id,)).fetchone()[0] == 0
            assert conn.execute("SELECT count(*) FROM pretrade_private.rule_versions WHERE version=%s", (version,)).fetchone()[0] == 0
    finally:
        with psycopg.connect(database) as conn:
            conn.execute("DROP TRIGGER test_interrupt ON pretrade_private.checks")
            conn.execute("DROP FUNCTION pretrade_private.test_interrupt()")


def test_http_signed_identity_and_every_private_route(database):
    signing = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    issuer, audience = "https://test-issuer.invalid", "thesisboard-test"
    verifier = JWTVerifier(issuer, audience, issuer + "/jwks")
    verifier.keys = SimpleNamespace(get_signing_key_from_jwt=lambda _: SimpleNamespace(key=signing.public_key()))
    client = TestClient(create_app(repository=PostgresRepository(database), verifier=verifier))
    def token(subject, **overrides):
        claims = dict(iss=issuer, aud=audience, sub=subject, exp=int(time.time())+300, iat=int(time.time()))
        claims.update(overrides)
        return jwt.encode(claims, signing, algorithm="RS256")
    alice, bob = uuid.uuid4().hex, uuid.uuid4().hex
    headers = {"Authorization": "Bearer " + token(alice), "Idempotency-Key": "http-check"}
    response = client.post("/checks", json=payload(), headers=headers)
    assert response.status_code == 201, response.text
    check_id = response.json()["id"]
    assert response.headers["X-Request-ID"]
    assert client.post("/checks", json=payload(), headers=headers).status_code == 200
    assert client.post("/checks", json=payload(position_size=7), headers=headers).status_code == 409
    assert client.post("/checks", json={**payload(), "user_id": bob}, headers=headers).status_code == 422
    assert client.get("/checks").status_code == 401
    assert client.get("/checks", headers={"Authorization": "Bearer " + token(alice, aud="wrong")}).status_code == 401
    assert client.get("/checks", headers={"Authorization": "Bearer " + token(alice, exp=1)}).status_code == 401
    for path in (f"/checks/{check_id}", f"/checks/{check_id}/export"):
        assert client.get(path, headers=headers).status_code == 200
        assert client.get(path, headers={"Authorization": "Bearer " + token(bob)}).status_code == 404
    assert client.post(f"/checks/{check_id}/events", json={"decision":"defer", "reason":"Synthetic reason"},
                       headers={"Authorization": "Bearer " + token(bob), "Idempotency-Key":"event"}).status_code == 404
    assert client.post("/checks", content=b"x"*131073, headers=headers).status_code == 413


def test_legacy_preserves_original_and_owner(database, users, tmp_path):
    import json
    from scripts.import_legacy_journal import inspect_source
    a, b = users
    original = {"decision": {"ticker": "TEST", "max_loss": 0}, "evaluation": {"verdict": "old_unversioned"}, "saved_at": "2020-01-01"}
    path = tmp_path / "synthetic.jsonl"
    path.write_text(json.dumps(original)+"\n")
    before = path.read_bytes()
    source_hash, records = inspect_source(path)
    repo = PostgresRepository(database)
    assert repo.import_legacy(a.user_id, source_hash, records) == 1
    assert repo.import_legacy(a.user_id, source_hash, records) == 0
    assert repo.legacy(b.user_id) == []
    assert repo.legacy(a.user_id)[0]["original_record"] == original
    assert path.read_bytes() == before


def test_streamlit_submits_same_service_and_retries(database, monkeypatch, users):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from src.pretrade import ui
    a, _ = users
    monkeypatch.setenv("THESISBOARD_PRIVATE_DATABASE_URL", database)
    monkeypatch.setenv("THESISBOARD_OIDC_ISSUER", "test")
    monkeypatch.setenv("THESISBOARD_OIDC_AUDIENCE", "test")
    monkeypatch.setattr(ui, "identity", lambda: a)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30).run()
    at.sidebar.radio[0].set_value("Pre-Trade Check").run()
    submit = next(b for b in at.button if b.label == "Check and save")
    submit.click().run()
    assert not at.exception
    next(b for b in at.button if b.label == "Check and save").click().run()
    assert not at.exception
    rows = CheckService(PostgresRepository(database)).history(a)["items"]
    assert len(rows) == 1 and rows[0]["result"]["evaluation"]["status"] == "needs_information"
