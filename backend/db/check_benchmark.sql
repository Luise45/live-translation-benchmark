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
    INSERT INTO costs (execution_id,usage_estimated,usage_details)
    VALUES (eid,true,'{"input_audio":{"audio_seconds":0.15},"output_audio":{"audio_seconds":0.1}}');
    IF (SELECT count(*) FROM cost_stages WHERE execution_id=eid AND cost IS NULL) <> 2 THEN
        RAISE EXCEPTION 'Lost unpriced usage';
    END IF;
    UPDATE costs SET cost_details =
        '{"complete":false,"stages":{"input_audio":{"cost":0.00001,"currency":"USD"},
          "output_audio":{"cost":null,"currency":"USD"}},"total_by_currency":{"USD":0.00001}}'
    WHERE execution_id=eid;
    BEGIN
        UPDATE costs SET cost_usd=0.00001 WHERE execution_id=eid;
        RAISE EXCEPTION 'Partial amount accepted as total';
    EXCEPTION WHEN check_violation THEN NULL;
    END;
    UPDATE costs SET cost_usd=0.00003, cost_details =
        '{"complete":true,"stages":{"input_audio":{"cost":0,"currency":"USD"},
          "output_audio":{"cost":0.00003,"currency":"USD"}},"total_by_currency":{"USD":0.00003}}'
    WHERE execution_id=eid;
    IF NOT EXISTS (SELECT FROM cost_stages WHERE execution_id=eid AND stage='input_audio'
                   AND cost=0 AND usage->>'audio_seconds'='0.15' AND usage_estimated)
       OR NOT EXISTS (SELECT FROM cost_stages WHERE execution_id=eid AND stage='output_audio'
                      AND cost=0.00003) THEN
        RAISE EXCEPTION 'Incorrect stage costs';
    END IF;
    INSERT INTO executions (run_id,case_id,candidate,repetition,started_at,runner_wall_time_ms,status,error_category)
    VALUES ('xy88-test','d01_t01','xy88-stub',2,now(),900,'FAILED','ProviderTimeoutError');
    INSERT INTO metrics (run_id,candidate,scope,name,evaluator_version,value,status) VALUES
        ('xy88-test','xy88-stub','condition','conversational_latency','v1',0,'VALID'),
        ('xy88-test','xy88-stub','candidate','overall_score','v1',NULL,'INSUFFICIENT_DATA');
    BEGIN
        UPDATE metrics SET value=0 WHERE run_id='xy88-test' AND name='overall_score';
        RAISE EXCEPTION 'Missing score accepted zero';
    EXCEPTION WHEN check_violation THEN NULL;
    END;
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
    BEGIN
        INSERT INTO metrics (run_id,candidate,scope,execution_id,name,evaluator_version,value,status)
        VALUES ('xy88-failed','xy88-stub','execution',eid,'score','v1',1,'VALID');
        RAISE EXCEPTION 'Wrong run accepted';
    EXCEPTION WHEN foreign_key_violation THEN NULL;
    END;
    RAISE NOTICE 'XY-88 checks passed';
END
$test$;
ROLLBACK;
