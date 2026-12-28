-- XY-88 | PostgreSQL 15+. Apply once using the backend's database owner.
BEGIN;
CREATE SCHEMA benchmark;
REVOKE ALL ON SCHEMA benchmark FROM PUBLIC;
SET LOCAL search_path = benchmark, pg_catalog;

-- One snapshot per runner directory. Preserve the plan even on early failure.
CREATE TABLE runs (
    id text PRIMARY KEY,
    started_at timestamptz NOT NULL,
    finished_at timestamptz,
    status text NOT NULL CHECK (status IN ('RUNNING','COMPLETED','FAILED','CANCELLED')),
    config jsonb NOT NULL CHECK (jsonb_typeof(config) = 'object'),
    level_config jsonb,
    code_revision text,
    corpus_revision text,
    error_category text,
    error text,
    CHECK (status <> 'FAILED' OR nullif(btrim(error_category),'') IS NOT NULL),
    CHECK (finished_at >= started_at)
);

CREATE TABLE candidates (
    name text PRIMARY KEY
);

-- A case is frozen within a run. Reject ambiguous legacy IDs (XY-382).
CREATE TABLE test_cases (
    run_id text REFERENCES runs,
    case_id text,
    audio_path text NOT NULL CHECK (audio_path <> ''),
    audio_sha256 text NOT NULL CHECK (audio_sha256 ~ '^[0-9a-f]{64}$'),
    source_language text NOT NULL,
    target_language text NOT NULL,
    reference text,
    tags jsonb NOT NULL DEFAULT '{}',
    ground_truth jsonb NOT NULL DEFAULT '{}',
    PRIMARY KEY (run_id, case_id)
);
COMMIT;
