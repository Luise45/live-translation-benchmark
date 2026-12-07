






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
DeepL, NumPy and pytest currently have explicit major-version bounds. Other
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

Each streaming worker owns one reusable DeepL client. The composition creates
it before processing segments and closes it in `finally`, including on failure.
Client construction is outside segment latency, but inside total run time.
The first request can still include connection establishment; no paid warm-up
request is made. Each run has its own client, intended for sequential use.

### XY-189 provider interfaces and compatibility

The canonical composition/CLI is `app.benchmark.streaming_deepgram_deepl`.
The integration module keeps thin forwarding functions for the old public entry
point. New code should use the benchmark module. The standalone legacy
`translate_text` and `transcribe_streaming` helpers retain their argument names
and DE → EN-US defaults for existing callers; pass both languages explicitly in
new code.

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

`queue_wait_seconds` separates enqueue-to-translation-start waiting from API
processing. In XY-189 the same worker still handles translation and optional TTS,
so earlier synthesis can contribute to queue wait. Independent TTS workers belong
to the subsequent TTS story.

For evaluation, `metrics_ms` exports all streaming time measurements in
milliseconds, without rounding away precision. Its `segments` entries retain
segment IDs. Source start/duration refer to the audio timeline; received/completed
times refer to the run clock; queue and processing values are durations. Total run
time includes setup. Existing `_seconds`/`_s` fields remain for compatibility
rather than silently changing their meaning or breaking other candidates.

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
uv run --locked python -m pytest tests/test_streaming_cascade.py tests/test_deepgram_streaming.py tests/test_deepl.py tests/test_streaming_deepl_timing.py tests/test_streaming_evaluation.py tests/test_runner_optional_audio.py -q
```
