# Validation record — 2026-12-03

Source baseline: `405079e541895b405da278942c39ad4355eb4efd` (remote main verified).
Python 3.12, pinned dependency graph in `requirements.lock.txt`.
All data used below is synthetic. No real journal, production database or secret
was read or changed.

## Results

- Original main in a clean checkout and installed environment:
  `python -m pytest -q`: **240 passed, 1 skipped**, 12.75 seconds.
- Updated full suite with `THESISBOARD_TEST_DATABASE_URL` pointing to an isolated
  PostgreSQL 18.7 Unix-socket database: **276 passed, 1 skipped**, 13.17 seconds.
- PostgreSQL integration subset: **7 passed**, 2.24 seconds. This includes real
  transactions, 8 concurrent duplicate submissions, conflicting payloads, two
  identities, forced RLS, privileged-connection ownership filtering, signed
  JWT requests, export isolation, Streamlit double submit and legacy preservation.
- Restarted the PostgreSQL server process after testing. The database retained
  18 synthetic checks, 2 decision events, 1 rule version and 2 imported test rows.
  Counts reflect two integration test runs with separate synthetic identities.
- The provider-timeout test starts a real subprocess, forces a deadline, and
  checks that no worker remains. A recovery test verifies retries do not rewrite
  the first observation time.

These elapsed times describe test runs, not application latency or throughput.
The skipped test requires a live network provider. No delivery/reliability SLA
or predictive performance improvement was measured.

The first GitHub CI run exposed a test-environment difference: the restricted
test role had no password because local tests used Unix-socket trust, while the
container uses SCRAM password authentication. The fixture now provisions a
random test-only role password and uses it explicitly; production auth settings
are unchanged. Linux's conditional watchdog dependency is also pinned.

## A real defect and its resolution

The old maximum-loss helper only rejected `number < 0`. IEEE NaN makes that
comparison false, so NaN was accepted as a maximum loss. The old short-option
rule also used planned holding days, and the earnings flag used an event label
without a date. Those behaviors can produce misleading risk checks even with
otherwise valid form data.

The fix rejects nonfinite numbers and booleans before arithmetic, preserves
unknown/missing state separately from zero, and evaluates actual event/expiry
dates at one explicit server timestamp. Regression tests include a one-day
holding plan with a long expiry, a 100-day plan with a near expiry, past
earnings, missing dates, unit mismatches, and nonfinite values. The immutable
check stores the rule version and original input so the conclusion is replayable.

## Acceptance still required outside this test environment

Real OIDC browser login, deployed runtime role/grants, hosted app restart,
backup restore, production network behavior and live-user acceptance remain
unverified. The Docker compose/CI service configuration is prepared; Docker was
not available locally. PostgreSQL was built from checksum-verified official
18.7 source and run in an isolated temporary cluster instead.

A5 model/extraction work remains gated on acceptance of that core deployment.
