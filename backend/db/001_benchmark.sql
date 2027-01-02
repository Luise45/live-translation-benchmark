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

CREATE TABLE executions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL,
    case_id text NOT NULL,
    candidate text NOT NULL REFERENCES candidates,
    repetition integer NOT NULL CHECK (repetition >= 1),
    condition jsonb CHECK (jsonb_typeof(condition) = 'object'),
    seed bigint,
    started_at timestamptz NOT NULL,
    runner_wall_time_ms double precision NOT NULL CHECK (runner_wall_time_ms >= 0),
    status text NOT NULL CHECK (status IN
        ('SUCCESS','FAILED','UNSUPPORTED','BENCHMARK_ERROR','EVALUATION_ERROR','UNCLASSIFIED')),
    error_category text,
    failure_category text,
    error text,
    attempts integer CHECK (attempts >= 1),
    retry_errors jsonb CHECK (jsonb_typeof(retry_errors) = 'array'),
    audio_file text,
    provider text,
    model text,
    architecture text,
    source_transcript text,
    translated_transcript text,
    metadata jsonb,
    FOREIGN KEY (run_id, case_id) REFERENCES test_cases,
    UNIQUE NULLS NOT DISTINCT (run_id, candidate, case_id, condition, repetition),
    UNIQUE (id, run_id, candidate),
    CHECK (CASE WHEN status = 'SUCCESS' THEN error_category IS NULL AND error IS NULL
                ELSE nullif(btrim(error_category),'') IS NOT NULL END)
);

CREATE TABLE raw_measurements (
    execution_id bigint PRIMARY KEY REFERENCES executions,
    source_start double precision,
    source_end double precision,
    first_target_audio double precision,
    target_end double precision,
    time_to_first_audio_ms double precision,
    total_processing_time_ms double precision,
    input_audio_duration_s double precision,
    output_audio_duration_s double precision,
    output_sample_rate integer
);

CREATE TABLE costs (
    execution_id bigint PRIMARY KEY REFERENCES executions,
    cost_usd numeric CHECK (cost_usd >= 0),
    usage_estimated boolean,
    usage_details jsonb CHECK (jsonb_typeof(usage_details) = 'object'),
    cost_details jsonb CHECK (jsonb_typeof(cost_details) = 'object'),
    CHECK (cost_usd IS NULL OR cost_details IS NULL OR (
        (cost_details -> 'complete') IS NOT DISTINCT FROM 'true'::jsonb
        AND jsonb_typeof(cost_details #> '{total_by_currency,USD}') IS NOT DISTINCT FROM 'number'
        AND ((cost_details -> 'total_by_currency') - 'USD') = '{}'::jsonb
    ))
);

-- Merge stage keys from both objects so unpriced usage remains visible.
CREATE VIEW cost_stages AS
SELECT c.execution_id, k.stage, c.usage_estimated,
       c.usage_details -> k.stage AS usage,
       (c.cost_details -> 'stages' -> k.stage ->> 'cost')::numeric AS cost,
       c.cost_details -> 'stages' -> k.stage ->> 'currency' AS currency,
       c.cost_details -> 'stages' -> k.stage ->> 'billing' AS billing,
       (c.cost_details -> 'stages' -> k.stage ->> 'unit_price')::numeric AS unit_price,
       c.cost_details ->> 'prices_retrieved' AS prices_retrieved
FROM costs c
CROSS JOIN LATERAL jsonb_object_keys(
    coalesce(c.usage_details, '{}'::jsonb) ||
    coalesce(c.cost_details -> 'stages', '{}'::jsonb)
) AS k(stage);

-- Scope: single execution, candidate under one condition, or entire candidate.
-- For an execution, read the condition via executions. SQL NULL also denotes baseline.
CREATE TABLE metrics (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL REFERENCES runs,
    candidate text NOT NULL REFERENCES candidates,
    scope text NOT NULL CHECK (scope IN ('execution','condition','candidate')),
    execution_id bigint,
    condition jsonb CHECK (jsonb_typeof(condition) = 'object'),
    name text NOT NULL,
    evaluator_version text NOT NULL,
    value double precision,
    unit text,
    status text NOT NULL CHECK (status IN
        ('VALID','N/A','INSUFFICIENT_DATA','UNSUPPORTED','EVALUATION_ERROR','NOT_COMPUTABLE')),
    details jsonb,
    FOREIGN KEY (execution_id, run_id, candidate) REFERENCES executions (id, run_id, candidate),
    CHECK ((scope = 'execution') = (execution_id IS NOT NULL)),
    CHECK (scope = 'condition' OR condition IS NULL),
    CHECK ((status = 'VALID') = (value IS NOT NULL)),
    UNIQUE NULLS NOT DISTINCT
        (run_id, candidate, scope, execution_id, condition, name, evaluator_version)
);
CREATE INDEX runs_history ON runs (started_at DESC);
COMMIT;
