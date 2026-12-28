-- Run after 001_benchmark.sql in a disposable database. No persistent sample rows.
BEGIN;
SET LOCAL search_path = benchmark, pg_catalog;
INSERT INTO runs (id,started_at,status,config) VALUES ('xy88-test',now(),'COMPLETED','{}');
INSERT INTO runs (id,started_at,status,config,error_category)
VALUES ('xy88-failed',now(),'FAILED','{}','ConfigurationError');
INSERT INTO candidates VALUES ('xy88-stub');
INSERT INTO test_cases (run_id,case_id,audio_path,audio_sha256,source_language,target_language,reference)
VALUES ('xy88-test','d01_t01','test.wav',repeat('a',64),'de','en','Hello');
DO $test$
DECLARE eid bigint;
BEGIN
    INSERT INTO executions (run_id,case_id,candidate,repetition,started_at,runner_wall_time_ms,status)
    VALUES ('xy88-test','d01_t01','xy88-stub',1,now(),800,'SUCCESS') RETURNING id INTO eid;
    INSERT INTO raw_measurements (execution_id,time_to_first_audio_ms) VALUES (eid,430);
    INSERT INTO executions (run_id,case_id,candidate,repetition,started_at,runner_wall_time_ms,status,error_category)
    VALUES ('xy88-test','d01_t01','xy88-stub',2,now(),900,'FAILED','ProviderTimeoutError');
    BEGIN
        UPDATE executions SET repetition=1 WHERE run_id='xy88-test' AND repetition=2;
        RAISE EXCEPTION 'Duplicate baseline accepted';
    EXCEPTION WHEN unique_violation THEN NULL;
    END;
    BEGIN
        UPDATE executions SET error_category=NULL WHERE run_id='xy88-test' AND status='FAILED';
        RAISE EXCEPTION 'Missing error class accepted';
    EXCEPTION WHEN check_violation THEN NULL;
    END;
    RAISE NOTICE 'XY-88 checks passed';
END
$test$;
ROLLBACK;
