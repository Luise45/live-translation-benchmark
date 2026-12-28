-- XY-88 | PostgreSQL 15+. Apply once using the backend's database owner.
BEGIN;
CREATE SCHEMA benchmark;
REVOKE ALL ON SCHEMA benchmark FROM PUBLIC;
SET LOCAL search_path = benchmark, pg_catalog;
COMMIT;
