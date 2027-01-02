# Live Translation Benchmark

[![CI](https://github.com/Luise45/live-translation-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Luise45/live-translation-benchmark/actions/workflows/ci.yml)






## Architecture

The benchmark uses a provider-independent candidate architecture so different
live-translation solutions can be evaluated through the same benchmark runner.

See [docs/architecture.md](docs/architecture.md) for the current architecture decisions.

See [docs/benchmark-methodology.md](docs/benchmark-methodology.md) for the benchmark methodology. 















## License

This project is licensed under the Apache License 2.0.
See the [LICENSE](LICENSE) file for details.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for documented third-party components.

Third-party libraries, SDKs, APIs, models, and datasets may be subject
to their own licenses and terms.

## CI Pipeline

This project uses GitHub Actions for Continuous Integration. On every Pull Request targeting main, and on direct pushes to main, the pipeline automatically runs checks for both the backend and frontend in parallel:

### Backend (`backend-ci`)
- **Dependencies:** Synced via `uv sync --locked` to ensure lockfile consistency.
- **Ruff** for linting and formatting checks
- **Import/Compile Smoke Test** (`python -m compileall app tests`) to catch syntax errors early (skips the `venv/` directory)
- **Pytest** for unit tests (located in `backend/tests/`). Integration tests (marked with `@pytest.mark.integration`) are explicitly excluded.

### Frontend (`frontend-ci`)
- **Prettier** for formatting checks
- **Angular Build** as a compile smoke test
- **Vitest** for unit tests

### Security
- **Secret Scanning** and **Push Protection** are enabled in the repository settings to prevent credential leaks.

The pipeline configuration is located in `.github/workflows/ci.yml`. To extend it with additional checks (e.g., benchmark checks), add new steps to the respective job.

> **Note:**
> - **Integration tests:** Tests marked with `@pytest.mark.integration` are excluded from CI to avoid real API calls and credit usage.
> - **OpenAI bugs:** 4 pre-existing test failures in `backend/tests/test_c_openai.py` and `backend/tests/test_c_openai_unit.py` are marked with `@pytest.mark.xfail(strict=True)`. They still run in CI and are expected to fail. Once the bugs are fixed, the CI will flag that the `xfail` marker needs to be removed.

### Local Git Setup (Optional but recommended)

To keep `git blame` readable and ignore the mass-formatting commits from this CI setup, run the following command once after cloning the repository:


```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

(Note: This works automatically in the GitHub web UI, but needs to be configured locally for your terminal/VS Code.)

## Backend development

Use `app.*` imports consistently. Start modules from `backend`, matching the
central runner. Pytest's `pythonpath = ["."]` points to this same backend directory.
From the repository root:

```sh
uv sync --locked --project backend
cd backend
uv run --locked python -m app.benchmark.runner --help
uv run --locked python -m pytest tests --ignore=tests/test_c_openai_integration.py
```

Copy `.env.example` to `.env` in the repository root and fill in the provider
credentials before a live run. The candidates load it;
variables already exported in the terminal take precedence.
The real OpenAI integration test is excluded above because it can call the API
when an API key is present. The separate database connection script is also a
live check, not part of this command.

### Dependency policy

`pyproject.toml` specifies allowed versions; the committed `uv.lock` pins exact
versions for reproducible runs. Use `uv sync --locked` rather than mixing manual
pip installs into that environment. After editing requirements, regenerate with
`uv lock --project backend` from the repository root.

DeepL requires `>=1.33.0,<2.0` for the per-client timeout and retry configuration.
DeepL, NumPy, Requests and pytest currently have explicit major-version bounds. Other
requirements retain their existing minimum versions; their exact versions are
fixed by the lockfile. An absent upper bound is not a claim that every future
version is compatible: dependency upgrades require tests and review. Avoid
inventing upper bounds without evidence of an incompatibility.

`psycopg[binary]` is the PostgreSQL driver used for the Supabase database connection.
The binary extra provides native dependencies without a local compiler setup.
Database credentials come from `DATABASE_URL`, never from the dependency files.

### Streaming segmentation and timing

This implementation translates every non-empty `is_final` segment immediately.
It does not accumulate segments until `speech_final`. This reduces waiting but
can split sentences and lose context for translation. `speech_final` signals a
pause detected by Deepgram and is retained in the output; it is not a guarantee
of a grammatical sentence boundary. For complete utterances, concatenate final
segments until `speech_final` (see [Deepgram's explanation](https://developers.deepgram.com/docs/understand-endpointing-interim-results)).

Each run owns one reusable DeepL client for its translation worker and, when TTS
is enabled, one reusable ElevenLabs HTTP session for its TTS worker. An ExitStack
closes both after worker shutdown, including initialization, warm-up and processing
failures. Client construction is outside segment latency but inside total run time.
No automatic retries are made for synthesis requests.

DeepL warm-up is opt-in (`DeepgramDeepLElevenLabsCascadeCandidate(warm_up=True)`): a `get_usage()` request
runs before the measurement clock starts, without translating text. The result
metadata records whether it ran. This attempts to establish a reusable connection but
cannot guarantee that a later request reuses the same network connection.
Without this option, the first translation may include connection establishment.
Do not combine cold and warmed results in the same comparison.

### Cascade structure

| File | Role |
| --- | --- |
| `app/candidates/c_deepgram_deepl_elevenlabs.py` | Candidate `cascade_deepgram_deepl_elevenlabs` for the runner |
| `app/benchmark/cascade_pipeline.py` | `run_cascade`: STT, translation and TTS workers |
| `app/benchmark/cascade_metrics.py` | Segment timings in milliseconds |
| `app/integrations/i_deepgram.py` | `DeepgramSTTProvider` (Deepgram Nova-3 over WebSocket) |
| `app/integrations/i_deepl.py` | `DeepLTranslationProvider` |
| `app/integrations/i_elevenlabs.py` | `ElevenLabsTTSProvider` |

`run_cascade` only depends on the `STTProvider`, `TranslationProvider` and
`TTSProvider` protocols in `app/core/interfaces.py`, so other providers can be
plugged in. STT receives `audio_path: Path`, `source_language`, the common
`started_at` clock and a `cancel_event` in `stream()`. Deepgram preserves a
regional source code; the DeepL provider maps it to its base language.

The shared Candidate result supports text-only output: `translated_audio`,
`output_audio_duration_s` and `output_sample_rate` may be None. The runner skips
WAV creation for text-only output and still saves transcripts and measurements.
Unknown `cost_usd` is None and is serialized as JSON null, not a measured zero.
Audio-producing candidates can continue returning WAV bytes. The runner already
removes bytes from JSON and stores the WAV separately.

### Failure handling and timing

`max_retries=0` is intentional: failed requests remain visible instead of hidden
behind extra attempts. STT or worker failures set a shared abort event. Queued
work is skipped, and a translation/TTS error also stops further audio upload.
The Deepgram receive loop observes cancellation between receives (bounded by its
socket timeout). Already-running synchronous requests may finish; no thread is
forcibly interrupted. The original STT exception or worker cause is preserved.
Each caught STT, translation or TTS processing failure is logged with its stage,
segment ID (when available) and exception type, including concurrent failures.
Provider messages, transcripts and exception tracebacks are not included in these
log entries. Logs use Python logging; durable log storage depends on the caller's
logging configuration. This does not add a persistent failure report.

`queue_wait_seconds` measures waiting from enqueue to the start of the respective
provider call, separately from translation or synthesis time. Both translated
and synthesized segments carry this field; audio results persist TTS queue wait
in seconds. Translation and TTS run in separate workers, each preserving segment
order. Slow synthesis does not block translation.

`smart_format` stays on by default. Disable it with
`DeepgramDeepLElevenLabsCascadeCandidate(smart_format=False)` for a controlled comparison. Use the same documented text
normalization policy for reference and hypothesis when evaluating WER/entities;
do not adapt references to the generated output.

Run the cascade tests without external API calls:

```sh
cd backend
uv run --locked python -m pytest tests/test_cascade_pipeline.py tests/test_deepgram.py tests/test_deepl.py tests/test_cascade_metrics.py tests/test_runner_optional_audio.py tests/test_elevenlabs.py tests/test_c_deepgram_deepl_elevenlabs.py -q
```


### ElevenLabs configuration

Streaming TTS requests `pcm_24000` and wraps the response as a complete mono,
24 kHz, PCM16 WAV file per segment. Empty or incomplete samples are rejected.
The TTS provider is configured with the target language (regional codes such as
`en-US` map to ISO language `en`). Language support remains model-dependent;
unsupported combinations must not be presented as validated language support.
See the [ElevenLabs API contract](https://elevenlabs.io/docs/api-reference/text-to-speech/convert).

Set `ELEVEN_API_KEY` and `ELEVENLABS_VOICE_ID` in `.env` or the terminal. `VOICE_ID` remains
a fallback for existing setups; a nonempty `ELEVENLABS_VOICE_ID` takes precedence.
A voice per target language can be set with `ELEVENLABS_VOICE_ID_<LANG>`, for example
`ELEVENLABS_VOICE_ID_DE` and `ELEVENLABS_VOICE_ID_EN`; it takes precedence over the default voice.
Accounts with data residency use their own API host; set it with `ELEVENLABS_API_URL`
(for example `https://api.eu.residency.elevenlabs.io`). Without it, `https://api.elevenlabs.io` is used.
Provider keys are checked
when clients are created. The TTS timeout defaults to 10 seconds and controls
connection/read inactivity; it is not an absolute end-to-end deadline.

### ElevenLabs HTTP streaming

Every TTS provider implements `TTSProvider.synthesize_stream()`; the cascade
receives audio through `on_audio_chunk` while the HTTPS response is still
arriving. ElevenLabs uses `/text-to-speech/{voice_id}/stream` with
`stream=True`; chunks are read incrementally, not via `response.content`.
The ordinary `synthesize()` method remains available.
The model, target language and existing voice configuration are unchanged.

For WAV output, callback bytes are raw mono PCM16 at 24 kHz. A split sample is
carried to the next read; an incomplete final sample is rejected. Complete
segments are wrapped in WAV headers after reception. A callback failure closes
the HTTP response; shared cancellation is checked at each delivered chunk.
Socket timeouts bound inactivity, not total request duration. There is no live
speaker playback. Partial failed audio is not saved as a successful segment;
failures are propagated and no failure report is persisted.

Further behavior:
- `on_segment` exceptions explicitly record their stage and signal cancellation.
- Empty translations are logged and skipped; `skipped_segments` in the report
  retains segment IDs and reasons. They must count as missing outputs in evaluation,
  not as successful translations. The next segment continues normally.
- Runner directories use UTC microseconds and a random suffix and reject collisions.
- `runner_wall_time_ms` stops when the candidate returns (or raises), before WAV
  persistence. Older records included the write; account for this version change.
- Translation and TTS protocols declare idempotent `close()` for resource owners.
- Missing queue wait is `None` (JSON null), distinct from measured zero. The cascade
  explicitly records queue waits; callers must preserve unknown values.
- OpenAI is registered lazily in the central runner.
- Stereo downmix uses vectorized int32 arithmetic to avoid PCM16 overflow.
- DeepL source codes are normalized in the adapter; target codes remain the
  composition's responsibility.

### Cascade candidate in the runner

The streaming cascade (Deepgram Nova-3 -> DeepL -> ElevenLabs Flash v2.5) is
registered as `cascade_deepgram_deepl_elevenlabs` and runs through the central
runner like `openai_s2s`:

```sh
cd backend
uv run --locked python -m app.benchmark.runner --candidates cascade_deepgram_deepl_elevenlabs \
  --audio ../testdata/de_Kunde_001_test.wav --source de --target en
```

`app/candidates/c_deepgram_deepl_elevenlabs.py` wraps `run_cascade`, joins the segment
WAVs into one `translated_audio` (mono PCM16, 24 kHz) and joins the segment texts.
`time_to_first_audio_ms` is input send start to the first received ElevenLabs
chunk that is not silent, using the OpenAI candidate's threshold
(`i_openai.SILENCE_PEAK`). Both candidates therefore stop at the first
non-silent chunk received; neither measures actual playback. Use this value
when comparing candidates. The first chunk of any content and the first complete
segment are kept in `metadata.time_to_first_chunk_ms` and
`metadata.time_to_first_complete_segment_ms`. `metadata.completion_lag_ms` is the
time from the end of input sending to the end of the last TTS segment, as for the
Azure and OpenAI candidates. `target_language` is the requested language; the
normalized code is in `metadata.service_target_language`. `total_processing_time_ms` starts
after client setup and optional warm-up, like OpenAI's timing around
`i_openai.translate()`; `metadata.total_including_setup_ms` includes setup.
Costs are recorded per pipeline stage (see "Cascade costs per stage").
Optional `.env` settings: `ELEVENLABS_SPEED` (0.7 to 1.2, default 1.0) sets the speech
speed; `CASCADE_SEGMENT_PAUSE_MS` (default 0) inserts silence between joined segments.
Both values are recorded in the result metadata.
Unsupported TTS target languages (for example `bn`, `et`) fail before any paid
call and are recorded as errors by the runner.

### Cascade costs per stage

Each cascade result stores the usage per stage in `metadata.usage`:
`stt.audio_seconds` (audio sent to Deepgram), `mt.characters` (characters sent to
DeepL, including segments skipped afterwards), and `tts.characters` plus
`tts.audio_seconds` (text sent to ElevenLabs and audio received).

Unit prices are configured in
`app/benchmark/configs/prices/cascade_deepgram_deepl_elevenlabs.yaml` with billing
model, unit price, currency, retrieval date and source per stage. `metadata.costs`
holds the cost of each stage and the total per currency. Currencies are not
converted; `cost_usd` is set only when every stage has a price in USD. A stage
without a configured price has cost `null` and the result is marked incomplete.
Subscription and base fees are not included. Normalising to cost per conversation
minute is part of the central cost calculation.

### Azure Live Interpreter candidate

`azure_live_interpreter` (`app/candidates/c_azure_live_interpreter.py`) runs Azure AI
Speech Live Interpreter as a speech-to-speech candidate. The source language is
detected automatically (Live Interpreter has no option to set it); the target language
comes from the case. `metadata.source_language_mismatch` is `true` when a detected
language differs from the case's source language, so these runs can be filtered. Input is converted
to 16 kHz mono PCM16 and pushed in real time in 100 ms chunks. `time_to_first_audio_ms`
ends at the first non-silent synthesized chunk, using the OpenAI threshold.

Set `AZURE_SPEECH_KEY` and `AZURE_SPEECH_ENDPOINT`
(`wss://<resource>.cognitiveservices.azure.com/stt/speech/universal/v2`) in `.env`.
The voice is chosen per target language: `AZURE_SPEECH_VOICE_<LANG>` (for example
`AZURE_SPEECH_VOICE_DE=de-DE-KatjaNeural`), then `AZURE_SPEECH_VOICE`. Without a voice the
candidate stops with an error. Only standard voices are used, because the price config uses
the standard voice output price; `personal-voice` is rejected. The candidate needs the
`azure-cognitiveservices-speech` package.
Costs are calculated from the audio sent and received (`metadata.usage`, `metadata.costs`,
`cost_usd`) with the prices in `app/benchmark/configs/prices/azure_live_interpreter.yaml`.

```sh
cd backend
uv run --locked python -m app.benchmark.runner --candidates azure_live_interpreter \
  --metadata ../testdata/d1_metadata.json
```

### Soniox cascade candidate

`cascade_soniox` (`app/candidates/c_cascade_soniox.py`) takes every stage from one provider:
Soniox real-time speech recognition with built-in one-way translation (`stt-rt-v6`) and
Soniox real-time text-to-speech (`tts-rt-v2`). Soniox detects endpoints and returns the
translation of each segment; the segment is synthesized right away as its own TTS stream.
Recognition and translation come from the same call, so they share one stage (`stt_mt`);
the translation stage of the shared pipeline only forwards the text and `translation_ms`
is close to zero. Input is paced in real time like the Deepgram cascade, and TTFA and
`metadata.completion_lag_ms` are measured the same way. `target_language` is the requested
language; the normalized code is in `metadata.service_target_language`. The result also
has a timeline in seconds since the input started: `source_start` (0), `source_end`,
`first_target_audio` and `target_end` (first and last audible output chunk).

Set `SONIOX_API_KEY` in `.env`. Optional: `SONIOX_TTS_VOICE_<LANG>` (for example
`SONIOX_TTS_VOICE_DE`) or `SONIOX_TTS_VOICE` selects a built-in voice (default `Adrian`),
`SONIOX_TTS_SPEED` (0.7 to 1.3) the speech speed, and `CASCADE_SEGMENT_PAUSE_MS` the pause
between joined segments. `SONIOX_MAX_ENDPOINT_DELAY_MS` (500 to 3000, default 1500) limits how long
Soniox waits after speech ends before closing a segment. In one run of dialogue 1,
500 ms split turns at short pauses and translated them in fragments; with 1500 ms
most turns arrived as one segment, and the translation started about 1 s after the
speaker stopped (median). Before the measurement starts, the candidate opens the TTS
connection (`warm_up=True` by default), so the first segment does not include the
connection setup. While no stream is active, a keepalive message is sent every 20 s,
because Soniox closes an idle TTS connection after about 40 s. If Soniox closes the
connection before the session has finished, the run fails instead of keeping a partial
translation. Costs are recorded per stage (`stt_mt`, `tts`) with the prices in
`app/benchmark/configs/prices/cascade_soniox.yaml`.

The end of the stream is signalled right after the last audio chunk. The test files have
only 0 to 0.8 s of silence at the end, so the last segment of a turn is usually closed by
this signal and not by the endpoint delay. Live, up to `SONIOX_MAX_ENDPOINT_DELAY_MS` could
be added before the last segment. The Deepgram cascade ends the stream the same way
(`CloseStream` right after the last chunk).

```sh
cd backend
uv run --locked python -m app.benchmark.runner --candidates cascade_soniox \
  --metadata ../testdata/d1_metadata.json
```

### Terminology (glossary)

`--glossary <file>` passes domain terms to candidates that support them. The glossary
is a JSON file with one entry per term, keyed by language code. Regional codes count as
their base language (`de-DE` is read as `de`):

```json
{
  "description": "optional free text",
  "terms": [
    {"de": "Abschlagszahlung", "es": "pago a cuenta", "en": "installment payment"},
    {"de": "Zählerstand"}
  ]
}
```

For a turn `de -> es`, recognition (STT) uses all German terms and translation uses
all entries with both German and Spanish; the reverse turn uses the same file. An
invalid file (no terms, unknown language code, empty value, the same term twice in
one language) stops the run before any candidate is called. The same applies when a
candidate rejects the glossary, for example Google without `GOOGLE_TRANSLATE_GLOSSARY_ID`;
no run folder is created then.

```sh
cd backend
uv run --locked python -m app.benchmark.runner --candidates cascade_deepgram_deepl_elevenlabs \
  --metadata ../testdata/d1_metadata.json --glossary ../testdata/glossary_d1.json
```

Each line in `results.jsonl` has a `glossary` field; it is `null` when no glossary was
passed. Otherwise it holds the file name, the number of terms and the status for
recognition (`stt`) and translation (`translation`):

| Status | Meaning |
| --- | --- |
| `applied` | the candidate supports terms for this stage and the glossary has terms for the language (pair) |
| `not_supported` | the candidate does not support terms for this stage |
| `no_terms` | supported, but the glossary has no terms for this language (pair) |
| `prompt` | the terms were sent as an instruction to the model, which is not bound to follow it (translation only) |

`stt_terms` and `translation_terms` give the number of terms used for the turn. Language
codes are reduced to the base code (`de` for `de-DE`), as in the candidates. The
glossary used is copied to `glossary.json` in the run folder.

A candidate supports terms by declaring `glossary_support = GlossarySupport(stt=..., translation=...)`
(`app/benchmark/glossary.py`) and implementing `set_glossary(glossary)`; it then reads
`glossary.terms_for(language)` and `glossary.pairs_for(source, target)` per turn.
Candidates that can pass translation terms only as an instruction to the model also set
`translation_via_prompt=True`; their translation status is then `prompt`.
Candidates without this declaration are recorded as `not_supported` for both stages.

| Candidate | Recognition (`stt`) | Translation (`translation`) |
| --- | --- | --- |
| `cascade_deepgram_deepl_elevenlabs` | Deepgram Nova-3 keyterms (`keyterm` parameter, up to 500 tokens per request) | DeepL glossary for the language pair, created before the measurement and deleted afterwards |
| `cascade_soniox` | Soniox context `terms` | Soniox context `translation_terms` (source and target term) |
| `cascade_google` | Google STT speech adaptation (inline phrase set, up to 1,000 phrases) | Cloud Translation glossary set in `GOOGLE_TRANSLATE_GLOSSARY_ID`, created beforehand |
| `azure_live_interpreter` | Azure Speech phrase list (up to 70,000 characters) | `not_supported` (Live Interpreter has no translation glossary) |
| `gemini_s2s` | `not_supported` | `prompt`: term pairs in the system instruction (`systemInstruction`) |
| `gemini_4_live_translate` | `not_supported` | `prompt`: term pairs in the system instruction, after `GEMINI_4_GUIDANCE` if enabled |
| `openai_s2s` | `not_supported` | `not_supported` (the translation endpoint for `gpt-realtime-translate` only accepts the target language and the transcription model, no instructions or glossary) |
| all other candidates | `not_supported` | `not_supported` |

In all candidates with glossary support, `metadata.glossary_stt_terms` and
`metadata.glossary_translation_terms` give the number of terms sent per turn.
Soniox accepts a context of up to about 8,000 tokens and rejects larger ones with an
error.

The DeepL key needs permission to create glossaries. Keys without it get HTTP 403 when
the glossary is created, and every turn with translation terms fails. If a glossary
cannot be deleted after the turn, the turn is kept and a warning is shown; the glossary
then stays in the DeepL account.

In the Google cascade, `metadata.translate_glossary_id` gives the Cloud Translation
glossary used (`null` when the glossary file has no entries for the direction). Chirp 3
accepts at most 1,000 phrases per request and ignores boost values; a glossary with more
terms in one language is rejected before the run.

Unlike the other candidates, Cloud Translation cannot take the terms with the request.
The glossary is a resource in the Google Cloud project and has to be created once from
the same glossary file:

1. Write the glossary as CSV (one column per language, the "equivalent term sets"
   format):

   ```sh
   cd backend
   uv run --locked python -m app.benchmark.glossary ../testdata/glossary_d1.json --csv ../testdata/glossary_d1.csv
   ```

2. Upload the CSV to a Cloud Storage bucket the Cloud Translation service can read.
3. Create the glossary in the location the cascade uses (`GOOGLE_TRANSLATE_LOCATION`,
   default `europe-west1`) through the EU endpoint `translate-eu.googleapis.com`.
   Resources created through the EU endpoint cannot be used through the global
   endpoint, and the other way round. Request body for
   `POST https://translate-eu.googleapis.com/v3/projects/PROJECT_ID/locations/europe-west1/glossaries`:

   ```json
   {
     "name": "projects/PROJECT_ID/locations/europe-west1/glossaries/GLOSSARY_ID",
     "languageCodesSet": {"languageCodes": ["de", "en", "es"]},
     "inputConfig": {"gcsSource": {"inputUri": "gs://BUCKET/glossary_d1.csv"}}
   }
   ```

   The language codes are the header row of the CSV. Creating a glossary needs the
   role Cloud Translation API Editor and read access to the bucket.
4. Set `GOOGLE_TRANSLATE_GLOSSARY_ID=GLOSSARY_ID` in `.env`.

Glossary terms are matched without regard to case (`ignore_case`), so a term also
applies at the start of a sentence.

If the glossary file contains translations but `GOOGLE_TRANSLATE_GLOSSARY_ID` is not
set, the run stops before any candidate is called, so the status never reports
translation terms as applied without a glossary. A glossary with terms in one language
only works without the ID; translation is then recorded as `no_terms`. When the glossary
file changes, create a new Cloud Translation glossary and update the ID.

In Azure Live Interpreter, the terms of the source language from the dialogue metadata
are added as a phrase list (`PhraseListGrammar`), because the service detects the spoken
language itself. The Azure documentation describes phrase lists for real-time
transcription and does not mention speech translation or Live Interpreter.
The status `applied` means that the terms were passed to the service; an effect on
recognition has not been shown for Live Interpreter yet.

Gemini Live Translate has no glossary. `gemini_s2s` and `gemini_4_live_translate` send
the term pairs of the direction as a system instruction, one line per pair
(`Always translate "phone bill" as "Handyrechnung".`), built by `prompt_instruction()` in
`app/benchmark/glossary.py`. The model may not follow every line, so the translation
status is `prompt`, not `applied`. `metadata.system_instruction` gives the text sent. In
`gemini_4_live_translate` the glossary lines follow the translation guidance when
`GEMINI_4_GUIDANCE=1`. The Gemini API documentation lists instructions as unsupported for
Live Translate; a test with d1 showed that the model uses them.

### Language support

| Benchmark language | Code | DeepL text translation | ElevenLabs Flash v2.5 output |
| --- | --- | --- | --- |
| Bengali | bn | Listed by DeepL | Not supported |
| Arabic | ar | Listed by DeepL | Supported |
| Estonian | et | Listed by DeepL | Not supported |
| English | en | Listed by DeepL (target EN-US/EN-GB) | Supported |
| Russian | ru | Listed by DeepL | Supported |
| Turkish | tr | Listed by DeepL | Supported |
| Spanish | es | Listed by DeepL | Supported |
| French | fr | Listed by DeepL | Supported |

German (`de`) remains supported for the other dialogue direction. Deepgram's
Nova-3 model overview lists these source languages. Support is taken from the
provider documentation (checked 2026-12-07) and has not been validated in live runs.
The ElevenLabs adapter rejects unsupported target languages before opening a
session. Bengali/Estonian input translated into German is distinct from output
in Bengali/Estonian: the latter requires a different validated TTS model/provider.
No automatic model substitution is made, to keep benchmarks comparable.

Sources: [DeepL languages](https://support.deepl.com/hc/en-us/articles/360019925219-DeepL-Translator-languages),
[DeepL SDK language codes](https://github.com/DeepL/deepl-dotnet/blob/main/DeepL/LanguageCode.cs),
[ElevenLabs models](https://elevenlabs.io/docs/overview/models),
[Deepgram models](https://developers.deepgram.com/docs/models-languages-overview).

