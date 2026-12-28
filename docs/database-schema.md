# XY-88 · Datenbankschema für den Live Translation Benchmark

Entwurf auf Basis von main (7f695f2, PR #56). Die Migration benötigt PostgreSQL 15 oder neuer.
Sie legt ein eigenes Schema benchmark an. Der Zugriff ist für das Backend über
app.core.database.get_db_connection vorgesehen. Das Frontend erhält Daten über
das Backend. Die Migration erteilt keine API-Rechte. Falls die Rollen für
Migration und Backend verschieden sind, müssen deren Rechte separat geprüft werden.

## Datenfluss

Ein Start des Runners entspricht einem Lauf. Zwei Kandidaten × drei Turns ×
zwei Wiederholungen ergeben ohne zusätzliche Bedingungen zwölf Ausführungen.
Eine fehlgeschlagene Ausführung beendet den Lauf nicht automatisch. Ein Abbruch
vor dem ersten Turn lässt sich direkt am Lauf erfassen.

| Quelle | Ziel und Bedeutung |
| --- | --- |
| Runner-Verzeichnis, BenchmarkConfig | runs.id ist der Verzeichnisname. config enthält die geplanten Kandidaten, Fall-IDs, repetitions und output_dir. level_config enthält den Level-Snapshot aus level.json einschließlich Checks, Bedingungen und Parametern. Für reproduzierbare Läufe Code- und Korpus-Revision mitschreiben. |
| BenchmarkCase aus cases.json | test_cases übernimmt id als case_id, audio_path relativ zum Korpus, source_language, target_language, reference und tags. SHA-256 über die unveränderten Eingabebytes berechnen, als 64 kleine Hex-Zeichen speichern. Keine erfundenen Hashes. |
| metadata.json | ground_truth enthält die relevanten Dialog- und Turn-Daten einschließlich Variante, client_language, source_transcript, reference_translation und annotierter Fakten. reference bleibt optional. Fehlende Referenzen bei der Auswertung kennzeichnen. |
| Kandidatenregister | candidates.name ist der technische Schlüssel. Modell, Anbieter und Architektur stehen pro Ausführung fest, auch wenn sich die Implementierung später ändert. |
| RunRecord aus results.jsonl | executions übernimmt candidate, case_id, repetition, started_at, runner_wall_time_ms, error, audio_file, condition und seed. Baseline als SQL NULL, sonst Condition als JSON-Objekt mit factor, level und params. Ein Retry gehört zur selben Wiederholung. |
| CandidateResult | provider, model, architecture, source_transcript, translated_transcript und metadata liegen in executions. candidate und Sprachrichtung vor dem Schreiben gegen RunRecord und Testfall prüfen. Bei Abweichung Import stoppen. |
| TranslationResult und CandidateResult | raw_measurements enthält die vier optionalen Zeitpunkte unverändert auf der Zeitbasis des Providers, TTFA und Gesamtzeit in ms, Audiodauern in s und Ausgaberate in Hz. Keine Zeitpunkte ergänzen. |
| CandidateResult.cost_usd | costs enthält den Gesamtbetrag in USD. Verbrauch und Preisdetails werden pro Ausführung getrennt gespeichert. Bei unvollständigen Preisen bleibt der Gesamtbetrag NULL. Ein echter Nullpreis bleibt 0. |
| performance_checks | metrics enthält pro Auswerterversion einzelne Messbewertungen, Werte je Bedingung oder Kandidatengesamtwerte. Für conversational_latency gilt scope=condition, für overall_score scope=candidate. details nimmt z. B. missing_case_ids und missing_criteria auf. Nur VALID hat einen Zahlenwert. |

## Kosten nach XY-406

Bei der Übernahme aus results.jsonl gilt folgende Zuordnung. Fehlende Objekte und
JSON-null werden zu SQL NULL. Die übrigen Metadaten verbleiben in executions.metadata.

| Quelle im result | Ziel in costs |
| --- | --- |
| cost_usd | cost_usd (vom Kandidaten gerundeter Betrag) |
| metadata.usage | usage_details |
| metadata.costs | cost_details einschließlich stages, complete, total_by_currency und prices_retrieved |
| metadata.usage_estimated | usage_estimated |

Gemini 4 schätzt den Verbrauch einschließlich angehängter und abgeschnittener Stille.
Die gemessenen WAV-Dauern in raw_measurements können daher abweichen. Fehlt eine
Preisstufe komplett, bleiben beide Audiodauern in usage_details erhalten. Bei einem
fehlenden Einzelpreis bleiben bekannte Teilbeträge lesbar. Ein unvollständiger
Betrag oder ein Währungsmix ergibt keinen USD-Gesamtwert. Kandidaten ohne
Detailobjekt können weiterhin direkt einen USD-Gesamtbetrag liefern.

Die Ansicht benchmark.cost_stages erzeugt eine Zeile pro Stufe. Die Gesamtkosten
einer Ausführung nur einmal aus costs lesen. Bei Summen über mehrere Ausführungen
fehlende Beträge prüfen, da SUM einzelne NULL-Werte überspringt.

```sql
SELECT e.case_id, e.repetition, s.stage, s.usage, s.cost, s.currency, s.usage_estimated
FROM benchmark.executions e
JOIN benchmark.cost_stages s ON s.execution_id = e.id
WHERE e.run_id = $1 AND e.candidate = 'gemini_4_live_translate'
ORDER BY e.case_id, e.repetition, s.stage;
```

## Dateien und Grenzen

Korpus-WAVs und die ursprüngliche metadata.json bleiben im versionierten Testkorpus.
cases.json, level.json (falls vorhanden), results.jsonl und Output-WAVs bleiben
als Laufartefakte erhalten. translated_audio wird wie im Runner separat gespeichert.
audio_file ist der relative Pfad innerhalb des Laufs. XY-333 klärt die Bereitstellung
und Aufbewahrung der letzten drei Ausgaben. Das Löschen von Audio darf keine
Messergebnisse entfernen. Keine Zugangsdaten, signierten URLs oder unbereinigten
Fehlermeldungen in Freitext, Konfiguration oder Metadaten übernehmen.

XY-382 ist offen. Die Kombination aus Lauf und case_id entspricht aktuell dem
Schlüssel des Runners innerhalb einer Auswertung. Gleichnamige Turns mehrerer
Sprachen oder Varianten vor dem Start ablehnen oder in getrennten Läufen ausführen.
Bei künftig erweiterten IDs bleibt die Spalte text. Für alte Dateien mit
mehrdeutiger Zuordnung keine Referenz raten.

XY-188 beschreibt status, attempts, retry_errors, error_category und
failure_category. Auf dem geprüften main liefert RunRecord nur error als Text.
Bei alten Fehlern die vorhandene Exception-Klasse übernehmen, andernfalls UNKNOWN.
Als Status UNCLASSIFIED verwenden, solange keine belastbare Klassifikation vorliegt.
Nur bestätigte Providerfehler als FAILED zählen. Fehlende Retry-Daten bleiben NULL.
Ein vollständig durchgelaufener Runner darf COMPLETED sein, auch wenn einzelne
Ausführungen fehlgeschlagen sind. Ein abgebrochener Lauf mit FAILED braucht eine Fehlerklasse.

## Prüfung und Integration

1. In einer leeren Testdatenbank backend/db/001_benchmark.sql einmal ausführen.
   Ein vorhandenes Schema benchmark führt absichtlich zum Abbruch. Vor einer
   Anwendung auf Supabase zunächst Version, vorhandene Objekte und Rollen prüfen.
2. backend/db/check_benchmark.sql separat ausführen. Die Meldung „XY-88 checks passed“
   bestätigt die Prüfungen. ROLLBACK entfernt die Testdaten.
3. Der Runner schreibt weiterhin Dateien. Ein späterer Import kann die Dateien
   und Korpusdaten validieren und pro Lauf in einer Transaktion speichern.
   Gruppenmetriken separat schreiben, damit eine Neuauswertung keine Rohwerte ändert.

Beispiel für das Ranking einer einzigen Auswerterversion

```sql
SELECT candidate, value AS overall_score
FROM benchmark.metrics
WHERE run_id = $1 AND evaluator_version = $2
  AND scope = 'candidate' AND name = 'overall_score' AND status = 'VALID'
ORDER BY value DESC, candidate;
```

## Projektquellen

- [XY-88](https://student-team-j5t5civk.atlassian.net/browse/XY-88)
- [Runner und Levels](https://student-team-j5t5civk.atlassian.net/wiki/spaces/TD/pages/107708424)
- [Metadaten](https://student-team-j5t5civk.atlassian.net/wiki/spaces/TD/pages/62488580)
- [Fall-IDs](https://student-team-j5t5civk.atlassian.net/wiki/spaces/TD/pages/109740034)
- [Fehlerbehandlung](https://student-team-j5t5civk.atlassian.net/wiki/spaces/TD/pages/110002189)
- backend/app/core/models.py, backend/app/benchmark/runner.py und
  backend/app/benchmark/performance_checks/evaluate_run.py
