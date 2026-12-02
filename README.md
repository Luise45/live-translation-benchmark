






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

Export the provider credentials in the terminal before a live streaming run.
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
point. New code should use the benchmark module. The standalone legacy
`translate_text` and `transcribe_streaming` helpers retain their argument names
and DE → EN-US defaults for existing callers; pass both languages explicitly in
new code. The canonical composition and both CLI entry points require source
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

Timing change in XY-190: `time_to_first_audio_seconds` now measures input sender
start to availability of the first **complete synthesized segment**, before disk
writing. It excludes connection setup before input starts. Previously it was
relative to run start. `first_audio_available_at_seconds` keeps the event timestamp
relative to the common measurement clock. The report includes `time_basis` and
`ttfa_basis` so results from different versions are distinguishable.
`audio_started_at_seconds` is the input pacing epoch after WebSocket setup,
recorded before the first paced chunk; it is not the first network-byte timestamp.

`total_elapsed_seconds` includes client setup, optional warm-up, connection setup,
processing and worker/session cleanup, but excludes final JSON serialization.
`setup_seconds`, `warm_up_seconds` and `measured_elapsed_seconds` make the parts
explicit. Millisecond equivalents are included in `metrics_ms`.
The current S2S integration times its first audio chunk; the cascade times a
complete segment. Sharing a start point alone does **not** make these endpoints
identical. Report that distinction when comparing latency.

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

Run the cascade review tests without external API calls:

```sh
cd backend
uv run --locked python -m pytest tests/test_streaming_cascade.py tests/test_deepgram_streaming.py tests/test_deepl.py tests/test_streaming_deepl_timing.py tests/test_streaming_evaluation.py tests/test_runner_optional_audio.py tests/test_elevenlabs.py -q
```


### XY-190 ElevenLabs configuration and review decisions

Streaming TTS requests `pcm_24000` and wraps the response as a complete mono,
24 kHz, PCM16 WAV file per segment. Empty or incomplete samples are rejected.
The TTS provider is configured with the target language (regional codes such as
`en-US` map to ISO language `en`). Language support remains model-dependent;
unsupported combinations must not be presented as validated language support.
See the [ElevenLabs API contract](https://elevenlabs.io/docs/api-reference/text-to-speech/convert).

Export `ELEVEN_API_KEY` and `ELEVENLABS_VOICE_ID` in the terminal. `VOICE_ID` remains
a fallback for existing setups; a nonempty `ELEVENLABS_VOICE_ID` takes precedence.
No changes to `.env` or shared settings are required. Provider keys are checked
when clients are created. `--tts-timeout` defaults to 10 seconds and controls
connection/read inactivity; it is not an absolute end-to-end deadline.

Audio folders use a UTC timestamp plus a random suffix to keep them readable
and prevent collisions. The orchestration layer writes files and records their
paths in `audio_results`; `SynthesizedSegment` remains independent of storage.
The older `synthesize_mp3()` helper remains because `run_cascade.py` uses it.
It still returns MP3 files; streaming composition now emits WAV segments.

Example from the repository root (credentials must already be exported):

```sh
PYTHONPATH=backend python -m app.benchmark.streaming_deepgram_deepl \
  testdata/de_Kunde_001_test.wav --source-lang de --target-lang en \
  --tts --tts-timeout 10 --output results/streaming/review.json
```

Add `--warm-up` only for an explicitly warmed test run. The same flags work with
the compatibility module `app.integrations.i_deepgram_streaming`.

### Follow-up from review: incremental TTS audio chunks

As proposed in the XY-190 review, chunk-level TTS delivery is a separate follow-up,
not implemented by merely switching to the `/stream` URL. The current TTS contract
returns one complete segment. The follow-up must add an audio-chunk callback or
iterator to the internal contract, forward chunks while synthesis is still running,
retain segment IDs and order, and record first-chunk latency from input send start.
It must also handle cancellation, partial PCM samples, failed partial segments,
and complete WAV assembly. Tests must prove that a chunk becomes available before
the entire TTS response is received. Until then, label the current result as
first-complete-segment latency, not first-byte or first-chunk latency.
