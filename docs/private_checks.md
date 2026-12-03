# Private pre-trade checks

The application remains a modular monolith. Streamlit and the minimal FastAPI
adapter call `CheckService`; deterministic normalization and rules reuse the
existing risk evaluator. PostgreSQL stores private checks in `pretrade_private`,
separate from public/shared market research. No broker execution is added.

## Reproducible baseline and semantics

Baseline: main `405079e541895b405da278942c39ad4355eb4efd`.
Use Python 3.12 and `python -m pip install -r requirements.lock.txt`.
`requirements.txt` lists direct dependencies; the lock pins the resolved graph.
Run `python -m pytest`, `python scripts/run_validation_demo.py` and
`python scripts/run_news_signal_demo.py`. The original baseline passed 240 tests,
with one explicitly skipped network test after dependency installation.

`src/pretrade/domain.py` has no clock, database or network access. Missing/null,
explicit `"unknown"`, and numeric zero are distinct states. Invalid values are
422 errors; incomplete checks can be saved as `needs_information`. Ratios are
percentages on a 0–100 scale. Amounts require a three-letter currency. Loss and
rule units/currencies must match; the service does not invent FX conversions.
Event and expiration dates are calendar dates evaluated against the explicit
server UTC `as_of` date; holding horizon never substitutes for option expiry.
User rule limits, engine version, raw input, normalized input, checklist results
and server timestamps are preserved. A rule version is a content hash; a rule
edit produces a different version. Historical reads return the stored result,
not a recalculation. Missing information never produces a passing check.

## Identity and authorization

Configure a real OIDC client in Streamlit secrets (never commit this file):

```toml
[auth]
redirect_uri = "https://YOUR_APP/oauth2callback"
cookie_secret = "GENERATE_A_RANDOM_SECRET"
client_id = "YOUR_CLIENT_ID"
client_secret = "YOUR_CLIENT_SECRET"
server_metadata_url = "https://YOUR_ISSUER/.well-known/openid-configuration"
```

Set `THESISBOARD_OIDC_ISSUER` and `THESISBOARD_OIDC_AUDIENCE` to the exact
configured issuer and client audience. The API additionally requires
`THESISBOARD_OIDC_JWKS_URL` and verifies RS256/ES256 signatures, issuer, audience,
subject and expiry. Streamlit supplies already verified OIDC claims; we also
check expiry because Streamlit does not do that implicitly. User identity is
SHA256 of the issuer/subject pair, never email, a form field or an HTTP user-id
header. Do not expose `Principal` construction as an endpoint.

See [Streamlit authentication](https://docs.streamlit.io/develop/concepts/connections/authentication)
and [st.user expiry semantics](https://docs.streamlit.io/develop/api-reference/user/st.user).

All reads, exports and writes use explicit ownership predicates even with a
privileged/BYPASSRLS database role. Prefer a dedicated runtime role without
BYPASSRLS; transaction-local identity also drives forced RLS. End-user database
connections are unsupported. Keep `pretrade_private` out of Supabase/PostgREST
exposed schemas. Migrations revoke PUBLIC, anon and authenticated access.
This is a server-side authorization boundary, not a claim that RLS alone
authorizes a service-role connection.

## Local database, migrations and deployment

1. Set `THESISBOARD_LOCAL_DB_PASSWORD`; run `docker compose up -d postgres`.
2. Set the migration URL for the owner and run
   `python scripts/migrate_private_checks.py`. Migrations run in a transaction,
   use a PostgreSQL advisory lock, and reject modified applied checksums.
3. Create a separate runtime LOGIN role with a secret password using your
   database administrator. Grant only:

```sql
GRANT USAGE ON SCHEMA pretrade_private TO thesisboard_runtime;
GRANT SELECT, INSERT ON pretrade_private.rule_versions,
  pretrade_private.checks, pretrade_private.decision_events,
  pretrade_private.legacy_imports TO thesisboard_runtime;
```

4. Set `THESISBOARD_PRIVATE_DATABASE_URL` to that role's DSN; configure OIDC.
5. Run `streamlit run app.py` and, if the API is needed,
   `uvicorn src.pretrade.api:create_app --factory --host 127.0.0.1` behind TLS.
   Both transports use the same package and database. Streamlit saving does not
   depend on the API process or any market-data provider.

Environment variables are read from the process; `.env.example` is a template,
not an implicitly loaded credential store. Configure the deployment's secret
manager. No production database or identity provider is modified by these
commands unless an operator explicitly supplies its credentials.

## API contract and retry behavior

- `POST /checks`: `{decision: {...}, rules: {...}}`; required
  `Idempotency-Key`. Returns 201 for a new row, 200 for an exact replay.
- `GET /checks?limit=25&cursor=...`: own records, keyset pagination, max 100.
- `GET /checks/{id}` and `/checks/{id}/export`: stored original plus events.
- `POST /checks/{id}/events`: `{decision: execute|defer|abandon|exception,
  reason: ...}` and another idempotency key; append only.
- `GET /legacy-records?limit=25&offset=0`: original imported evaluations.

All routes require `Authorization: Bearer ...`. Unknown identity fields are
rejected, not trusted. Errors include a server request ID, stable error code,
and field descriptions without echoing private payloads. Codes include
`unauthorized`, `invalid_input`, `not_found`, `idempotency_conflict`, and
`storage_unavailable`. Logs carry request ID/status, not payloads or secrets.
Storage errors return 503; retry with the same key and identical input.

The unique `(user_id, submission_key)` constraint resolves concurrent requests.
Rule snapshot and check are committed together. Different payload with the same
key returns 409. A late retry returns the original result even after its event
date/option expiry. Streamlit retains keys on double clicks and timeout retries;
editing the form or choosing Start a new check begins a new submission.
Decision events have their own per-user keys and preserve the original result.

## Legacy data and operations

`python scripts/import_legacy_journal.py PATH` only validates and reports a
dry-run count/hash. It refuses malformed lines instead of silently dropping
them. Actual import additionally requires `--apply --confirm-own-records`, a
verified short-lived `THESISBOARD_IMPORT_TOKEN`, and the runtime DSN. It imports
only for that token's owner, preserves the source file, retains old verdicts
without reinterpreting units/rules, and deduplicates by source hash/line/owner.
Never point it at someone else's file or commit personal journals.

Back up with `pg_dump --format=custom --schema=pretrade_private` using an owner
connection and a secret-managed DSN. Encrypt private backups and restrict access.
Restore into a separate database with `pg_restore`, verify migrations and record
counts, run isolation tests with synthetic users, then explicitly switch the
runtime DSN. Never test restore over the live database. Hosted PITR is a separate
deployment responsibility; no recovery SLA has been measured here.

Rollback: stop private writes, take a backup, deploy the previous reviewed code,
and disable the private page until that version can read the new schema. Keep
the additive schema and JSONL originals. Do not down-migrate by deleting audit
rows or enable the old global JSONL page in a multi-user deployment.

## Research-job reliability and retained constraints

Existing collection-run IDs, success/failure counts, research started/completed
events and provider deduplication remain. The blocking news SDK is bounded by a
30-second subprocess deadline, with at most two attempts per ticker and short
backoff. A timed-out process is terminated; failed runs remain failed. Provider
timestamps still do not supply first_seen, and successful retries never replace
earlier observation timestamps. Research/collection remain separate. Existing
price-provider adapters, data vintages, StrategySpec, held-out evaluation and
manual champion approval are preserved.

## Verification and deployment limits

Set `THESISBOARD_TEST_DATABASE_URL` to a local disposable database whose name
starts with `test_thesisboard`; then run `python -m pytest`. Integration tests
exercise real PostgreSQL, signature verification, two identities, forced RLS,
BYPASSRLS application filters, parallel duplicate submissions, mismatched
payload conflicts, transaction rollback, new service instances, immutable
history, append-only decisions, imports and the Streamlit adapter. Without that
environment variable, the integration tests visibly skip. CI provisions PostgreSQL.

Live OIDC sign-in, hosted database grants, deployment, backups and real-user
browser sessions require external configuration and remain operator acceptance
checks. The local signed-token tests are not evidence of a live identity-provider
login. Do not label this production-ready or highly available.

The A5 extraction/model work remains gated on acceptance of the deployed core
workflow. No model, training data, alpha claim or automatic trading has been added.
