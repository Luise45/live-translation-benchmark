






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


## Backend development

Use `app.*` imports consistently. Start modules from `backend`, matching the
central runner. Pytest's `pythonpath = ["."]` points to this same backend directory.
From the repository root:

```sh
uv sync --locked --project backend
cd backend
uv run --locked python -m app.benchmark.runner --help
uv run --locked python -m pytest tests --ignore=tests/test_c_openai_integration.py
uv run --locked python -m app.benchmark.streaming_deepgram_deepl ../testdata/de_Kunde_001_test.wav --source-lang de --target-lang en-US
```

Copy `.env.example` to `.env` in the repository root and fill in the provider
credentials before a live run. The candidates and the streaming CLI load it;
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

DeepL warm-up is opt-in (`--warm-up`): a `get_usage()` request runs before the
measurement clock starts, without translating text. The report records whether
it ran and its duration. This attempts to establish a reusable connection but
cannot guarantee that a later request reuses the same network connection.
Without this option, the first translation may include connection establishment.
Do not combine cold and warmed results in the same comparison.

### XY-189 provider interfaces and compatibility

The canonical composition/CLI is `app.benchmark.streaming_deepgram_deepl`.
The integration module keeps thin forwarding functions for the old public entry
point. New code should use the benchmark module. The legacy `translate_text` helper retains its argument names and defaults.
The `transcribe_streaming` wrapper now requires explicit keyword-only
`source_lang` and `target_lang`; update callers that relied on DE → EN-US defaults. The canonical composition and both CLI entry points require source
and target languages explicitly.

Internal providers and `run_streaming_cascade` now use explicit
`source_language`/`target_language` names. STT receives `audio_path: Path`,
`source_language`, the common `started_at` clock and a `cancel_event` in `stream()`.
Update custom providers to accept and honor this cancellation event. Deepgram
preserves a regional source code; the DeepL adapter maps it to its base language.
`DeepLTranslationProvider` remains a compatibility alias of `DeepLTranslator`.
The latter supports a context manager and cannot be used after closing.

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

For evaluation, `metrics_ms` exports segment times in milliseconds without
rounding away precision. `segments` contains STT/translation measurements;
`audio_segments` contains TTS measurements. Both retain segment IDs. Source
start/duration refer to the audio timeline; other timestamps refer to the common
measurement clock started after client setup and optional warm-up. Queue and
processing times are durations.

`time_to_first_audio_seconds` measures input sender start to availability of the
first **complete synthesized segment**, before disk writing. It excludes
connection setup before input starts. Earlier versions measured from run start. `first_audio_available_at_seconds` keeps the event timestamp
relative to the common measurement clock. The report includes `time_basis` and
`ttfa_basis` so results from different versions are distinguishable.
`audio_started_at_seconds` is the input pacing epoch after WebSocket setup,
recorded before the first paced chunk; it is not the first network-byte timestamp.

`total_elapsed_seconds` includes client setup, optional warm-up, connection setup,
processing and worker/session cleanup, but excludes final JSON serialization.
`setup_seconds`, `warm_up_seconds` and `measured_elapsed_seconds` make the parts
explicit. Millisecond equivalents are included in `metrics_ms`.
In this standalone report, TTFA ends at a complete segment, while the OpenAI
candidate ends at its first non-silent chunk. For comparisons between candidates,
use `time_to_first_audio_ms` from the runner (see "Cascade candidate in the runner").

`smart_format` stays on by default and is recorded in the result. Disable it with
`--no-smart-format` for a controlled comparison. Use the same documented text
normalization policy for reference and hypothesis when evaluating WER/entities;
do not adapt references to the generated output.

### Turn-level translation evaluation

`app.benchmark.streaming_evaluation.group_translations_by_turn` joins translated
fragments against explicit `ReferenceTurn` annotations before turn-level scoring.
It returns one source transcript, translated transcript, reference translation
and segment-ID list per turn. It does not infer a turn from `speech_final` and
rejects missing source timings, overlapping reference turns and segments crossing
turn boundaries rather than assigning ambiguous text silently. Missing outputs
remain empty strings so evaluation can count them as missing. Actual COMET/chrF
scoring remains the responsibility of the evaluation component.

```python
from app.benchmark.streaming_evaluation import ReferenceTurn, group_translations_by_turn

# translated_segments are returned by run_streaming_cascade.
turns = [ReferenceTurn("turn-1", 0.0, 4.0, "Hello, how can I help?")]
scoring_inputs = group_translations_by_turn(translated_segments, turns)
```

StageResult/BenchmarkResult still have consumers in the file-based cascade and
are retained. The read-only TTS audio_format property is retained because both
properties and plain attributes can fulfill that read-only protocol contract.

Run the cascade tests without external API calls:

```sh
cd backend
uv run --locked python -m pytest tests/test_streaming_cascade.py tests/test_deepgram_streaming.py tests/test_deepl.py tests/test_streaming_deepl_timing.py tests/test_streaming_evaluation.py tests/test_runner_optional_audio.py tests/test_elevenlabs.py tests/test_c_cascade.py -q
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
Provider keys are checked
when clients are created. `--tts-timeout` defaults to 10 seconds and controls
connection/read inactivity; it is not an absolute end-to-end deadline.

Audio folders use a UTC timestamp plus a random suffix to keep them readable
and prevent collisions. The orchestration layer writes files and records their
paths in `audio_results`; `SynthesizedSegment` remains independent of storage.
The older `synthesize_mp3()` helper remains because `run_cascade.py` uses it.
It still returns MP3 files; streaming composition now emits WAV segments.

Example from the repository root (credentials in `.env` or exported):

```sh
PYTHONPATH=backend python -m app.benchmark.streaming_deepgram_deepl \
  testdata/de_Kunde_001_test.wav --source-lang de --target-lang en \
  --tts --tts-timeout 10 --output results/streaming/cascade.json
```

Add `--warm-up` only for an explicitly warmed test run. The same flags work with
the compatibility module `app.integrations.i_deepgram_streaming`.

### ElevenLabs HTTP streaming

The cascade detects the optional `StreamingTTSProvider.synthesize_stream()`
capability and receives audio through `on_audio_chunk` while the HTTPS response
is still arriving. ElevenLabs uses `/text-to-speech/{voice_id}/stream` with
`stream=True`; chunks are read incrementally, not via `response.content`.
The ordinary `synthesize()` method and legacy MP3 helpers remain compatible.
The model, target language and existing voice configuration are unchanged.

For WAV output, callback bytes are raw mono PCM16 at 24 kHz. A split sample is
carried to the next read; an incomplete final sample is rejected. Complete
segments are wrapped in WAV headers after reception. A callback failure closes
the HTTP response; shared cancellation is checked at each delivered chunk.
Socket timeouts bound inactivity, not total request duration. There is no live
speaker playback. Partial failed audio is not saved as a successful segment;
failures are propagated and no failure report is persisted.

Reports include `audio_chunks` with segment ID, sequence, byte count and receipt
time, plus `time_to_first_audio_chunk_seconds` from input send start. The existing
TTFA continues to mean first **complete segment** availability. Neither measures
actual playback or first audible speech. Do not mix these endpoints in comparisons.

Further behavior:
- `on_segment` exceptions explicitly record their stage and signal cancellation.
- Empty translations are logged and skipped; `skipped_segments` in the report
  retains segment IDs and reasons. They must count as missing outputs in evaluation,
  not as successful translations. The next segment continues normally.
- Runner directories use UTC microseconds and a random suffix and reject collisions.
- `runner_wall_time_ms` stops when the candidate returns (or raises), before WAV
  persistence. Older records included the write; account for this version change.
- Turn evaluation accepts opt-in `tolerance_seconds` (for example 0.3). Default zero
  preserves strict matching. Choose the greatest overlap only if unique and within
  the boundary tolerance; equal overlaps and substantial crossings still fail.
  A turn without output has `missing: true`. Per-turn input files need no alignment.
- Legacy stage definitions moved to `core/legacy_models.py` and
  `core/legacy_interfaces.py`. Existing import paths re-export them for compatibility;
  the old file-based consumers now import the legacy module directly.
- Translation and TTS protocols declare idempotent `close()` for resource owners.
- Missing queue wait is `None` (JSON null), distinct from measured zero. The cascade
  explicitly records queue waits; callers must preserve unknown values.
- OpenAI is registered lazily in the central runner.
- Stereo downmix uses vectorized int32 arithmetic to avoid PCM16 overflow.
- DeepL source codes are normalized in the adapter; target codes remain the
  composition's responsibility. The CLI reports DeepL failures without raw messages.

### Cascade candidate in the runner

The streaming cascade (Deepgram Nova-3 -> DeepL -> ElevenLabs Flash v2.5) is
registered as `cascade_deepgram_deepl_elevenlabs` and runs through the central
runner like `openai_s2s`:

```sh
cd backend
uv run --locked python -m app.benchmark.runner --candidates cascade_deepgram_deepl_elevenlabs \
  --audio ../testdata/de_Kunde_001_test.wav --source de --target en
```

`app/candidates/c_cascade.py` wraps `run_streaming_cascade`, joins the segment
WAVs into one `translated_audio` (mono PCM16, 24 kHz) and joins the segment texts.
`time_to_first_audio_ms` is input send start to the first received ElevenLabs
chunk that is not silent, using the OpenAI candidate's threshold
(`i_openai.SILENCE_PEAK`). Both candidates therefore stop at the first
non-silent chunk received; neither measures actual playback. Use this value
when comparing candidates. The first chunk of any content and the first complete
segment are kept in `metadata.time_to_first_chunk_ms` and
`metadata.time_to_first_complete_segment_ms`. `total_processing_time_ms` starts
after client setup and optional warm-up, like OpenAI's timing around
`i_openai.translate()`; `metadata.total_including_setup_ms` includes setup.
`cost_usd` is not estimated yet.
Optional `.env` settings: `ELEVENLABS_SPEED` (0.7 to 1.2, default 1.0) sets the speech
speed; `CASCADE_SEGMENT_PAUSE_MS` (default 0) inserts silence between joined segments.
Both values are recorded in the result metadata.
Unsupported TTS target languages (for example `bn`, `et`) fail before any paid
call and are recorded as errors by the runner.

The standalone script `streaming_deepgram_deepl` remains for detailed
per-segment reports.

### Azure Live Interpreter candidate

`azure_live_interpreter` (`app/candidates/c_azure_live_interpreter.py`) runs Azure AI
Speech Live Interpreter as a speech-to-speech candidate. The source language is
detected automatically; the target language comes from the case. Input is converted
to 16 kHz mono PCM16 and pushed in real time in 100 ms chunks. `time_to_first_audio_ms`
ends at the first non-silent synthesized chunk, using the OpenAI threshold.

Set `AZURE_SPEECH_KEY` and `AZURE_SPEECH_ENDPOINT`
(`wss://<resource>.cognitiveservices.azure.com/stt/speech/universal/v2`) in `.env`.
The voice is chosen per target language: `AZURE_SPEECH_VOICE_<LANG>` (for example
`AZURE_SPEECH_VOICE_DE=de-DE-KatjaNeural`), then `AZURE_SPEECH_VOICE`, then `personal-voice`.
`personal-voice` keeps the speaker's voice but requires approved Personal Voice access;
without it, Azure rejects the request ("Personal voice is not enabled"). A standard voice
works without that approval. The candidate needs the `azure-cognitiveservices-speech` package. Costs are not
estimated yet (`metadata.cost_status`).

```sh
cd backend
uv run --locked python -m app.benchmark.runner --candidates azure_live_interpreter \
  --metadata ../testdata/d1_metadata.json
```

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

