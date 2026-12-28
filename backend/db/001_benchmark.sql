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
COMMIT;
