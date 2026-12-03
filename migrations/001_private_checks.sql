-- Apply with the migration owner. Keep this schema out of PostgREST's exposed schemas.
CREATE TABLE IF NOT EXISTS pretrade_private.rule_versions (
    version text PRIMARY KEY,
    snapshot jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE IF NOT EXISTS pretrade_private.checks (
    id uuid PRIMARY KEY,
    user_id text NOT NULL,
    submission_key text NOT NULL CHECK (length(submission_key) BETWEEN 1 AND 128),
    payload_hash text NOT NULL,
    raw_input jsonb NOT NULL,
    normalized_input jsonb NOT NULL,
    rule_version text NOT NULL REFERENCES pretrade_private.rule_versions(version),
    result jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (user_id, submission_key),
    UNIQUE (user_id, id)
);
CREATE INDEX checks_user_page ON pretrade_private.checks (user_id, created_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS pretrade_private.decision_events (
    id uuid PRIMARY KEY,
    user_id text NOT NULL,
    check_id uuid NOT NULL,
    submission_key text NOT NULL CHECK (length(submission_key) BETWEEN 1 AND 128),
    payload_hash text NOT NULL,
    decision text NOT NULL CHECK (decision IN ('execute', 'defer', 'abandon', 'exception')),
    reason text NOT NULL CHECK (length(trim(reason)) BETWEEN 1 AND 10000),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    FOREIGN KEY (user_id, check_id) REFERENCES pretrade_private.checks (user_id, id),
    UNIQUE (user_id, submission_key)
);
CREATE TABLE IF NOT EXISTS pretrade_private.legacy_imports (
    id uuid PRIMARY KEY,
    user_id text NOT NULL,
    source_hash text NOT NULL,
    line_number integer NOT NULL,
    original_record jsonb NOT NULL,
    imported_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (user_id, source_hash, line_number)
);
CREATE FUNCTION pretrade_private.reject_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'private audit records are append-only' USING ERRCODE = '42501';
END;
$$;
CREATE TRIGGER immutable_rules BEFORE UPDATE OR DELETE ON pretrade_private.rule_versions
    FOR EACH ROW EXECUTE FUNCTION pretrade_private.reject_mutation();
CREATE TRIGGER immutable_checks BEFORE UPDATE OR DELETE ON pretrade_private.checks
    FOR EACH ROW EXECUTE FUNCTION pretrade_private.reject_mutation();
CREATE TRIGGER immutable_events BEFORE UPDATE OR DELETE ON pretrade_private.decision_events
    FOR EACH ROW EXECUTE FUNCTION pretrade_private.reject_mutation();
CREATE TRIGGER immutable_imports BEFORE UPDATE OR DELETE ON pretrade_private.legacy_imports
    FOR EACH ROW EXECUTE FUNCTION pretrade_private.reject_mutation();
ALTER TABLE pretrade_private.checks ENABLE ROW LEVEL SECURITY;
ALTER TABLE pretrade_private.checks FORCE ROW LEVEL SECURITY;
CREATE POLICY check_owner ON pretrade_private.checks
    USING (user_id = current_setting('app.user_id', true))
    WITH CHECK (user_id = current_setting('app.user_id', true));
ALTER TABLE pretrade_private.decision_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE pretrade_private.decision_events FORCE ROW LEVEL SECURITY;
CREATE POLICY event_owner ON pretrade_private.decision_events
    USING (user_id = current_setting('app.user_id', true))
    WITH CHECK (user_id = current_setting('app.user_id', true));
ALTER TABLE pretrade_private.legacy_imports ENABLE ROW LEVEL SECURITY;
ALTER TABLE pretrade_private.legacy_imports FORCE ROW LEVEL SECURITY;
CREATE POLICY import_owner ON pretrade_private.legacy_imports
    USING (user_id = current_setting('app.user_id', true))
    WITH CHECK (user_id = current_setting('app.user_id', true));
REVOKE ALL ON SCHEMA pretrade_private FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA pretrade_private FROM PUBLIC;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA pretrade_private FROM PUBLIC;
DO $$
DECLARE role_name text;
BEGIN
    FOREACH role_name IN ARRAY ARRAY['anon', 'authenticated'] LOOP
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = role_name) THEN
            EXECUTE format('REVOKE ALL ON SCHEMA pretrade_private FROM %I', role_name);
            EXECUTE format('REVOKE ALL ON ALL TABLES IN SCHEMA pretrade_private FROM %I', role_name);
        END IF;
    END LOOP;
END;
$$;
