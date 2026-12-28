"""
Integration for Google Gemini Live Translate (Gemini Live API).

purpose:
Streams a WAV file in real-time chunks over a WebSocket to Gemini
and receives translated audio and transcripts.

Input:  WAV, 16 kHz, mono, PCM16 (the candidate prepares this)
Output: WAV, 24 kHz, mono, PCM16

called by:
- candidates/c_gemini.py

sources:
https://ai.google.dev/gemini-api/docs/live-api/live-translate
https://ai.google.dev/gemini-api/docs/models/gemini-3.5-live-translate-preview
"""

import base64
import json
import os
import threading
import time
import wave
from array import array
from pathlib import Path

import websocket

MODEL = "gemini-3.5-live-translate-preview"
URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)

INPUT_SAMPLE_RATE = 16000  # Gemini expects 16 kHz input
OUTPUT_SAMPLE_RATE = 24000  # Gemini sends 24 kHz output
SAMPLE_WIDTH = 2  # PCM16 = 2 bytes per sample
CHUNK_MS = 100  # Docs: send audio in 100 ms chunks
CHUNK_FRAMES = INPUT_SAMPLE_RATE * CHUNK_MS // 1000

# Gemini translates continuously and has no clear "finished" event.
# After the input ends we wait until no new audio arrives for IDLE_TIMEOUT_S.
IDLE_TIMEOUT_S = 4.0
MAX_WAIT_AFTER_INPUT_S = 30.0
RECV_POLL_S = 0.5  # how long one recv() waits before we check the end again
SETUP_TIMEOUT_S = 10.0  # max. wait for setupComplete after sending the setup

# Gemini keeps sending audio (silence) after the translation is finished.
# A chunk counts as speech if its loudest sample is above this value
# (PCM16 range is 0..32767, 500 is about -36 dBFS).
SPEECH_PEAK = 500


def elapsed_ms(end, start):
    """Time between two perf_counter() values in ms, or None if one is missing."""
    if end is None or start is None:
        return None
    return round((end - start) * 1000, 2)


def check_input_audio(audio_path: Path) -> float:
    """Checks that the WAV is 16 kHz, mono, PCM16 and not empty.

    Returns the duration in seconds.
    """
    with wave.open(str(audio_path), "rb") as audio:
        params = (
            audio.getnchannels(),
            audio.getsampwidth(),
            audio.getframerate(),
            audio.getcomptype(),
        )
        if params != (1, SAMPLE_WIDTH, INPUT_SAMPLE_RATE, "NONE"):
            raise ValueError("Input must be a 16 kHz, mono, PCM16 WAV file")
        if audio.getnframes() == 0:
            raise ValueError("Input recording is empty")
        return audio.getnframes() / INPUT_SAMPLE_RATE


def get_api_key() -> str:
    """Reads GEMINI_API_KEY (old "AIza..." and new "AQ...." keys both work)."""
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY in .env")
    return api_key


def receive(ws):
    """Reads one message. Returns a dict, or None on a short timeout."""
    try:
        message = ws.recv()
    except websocket.WebSocketTimeoutException:
        return None
    if not message:
        raise ConnectionError("Gemini closed the connection")
    if isinstance(message, bytes):  # Gemini may send JSON as binary frames
        message = message.decode("utf-8")
    event = json.loads(message)
    if "error" in event:
        raise RuntimeError(f"Gemini: {event['error']}")
    return event


def build_setup_message(target_language: str, *, model: str = MODEL) -> dict:
    """Setup message: model, audio output, transcripts, target language."""
    return {
        "setup": {
            "model": f"models/{model}",
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "translationConfig": {
                    "targetLanguageCode": target_language,
                    # False: stay silent if the speaker already uses the target language
                    "echoTargetLanguage": False,
                },
            },
            # transcriptions belong directly in setup, not in generationConfig
            # (Gemini answers "Unknown name ... at setup.generation_config" otherwise)
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
        }
    }


def connect(api_key: str):
    """Opens the WebSocket. The key goes in the x-goog-api-key header,
    so it is not part of the URL (and not in any logs)."""
    return websocket.create_connection(
        URL, header=[f"x-goog-api-key: {api_key}"], timeout=30
    )


def start_session(
    ws,
    target_language: str,
    *,
    model: str = MODEL,
    voice: str | None = None,
    system_instruction: str | None = None,
) -> None:
    """Sends the setup and waits until Gemini answers with setupComplete.

    Raises TimeoutError if setupComplete does not come within SETUP_TIMEOUT_S.
    """
    setup = build_setup_message(target_language, model=model)
    if system_instruction:
        setup["setup"]["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    if voice:
        setup["setup"]["generationConfig"]["speechConfig"] = {
            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
        }
    ws.send(json.dumps(setup))
    ws.settimeout(RECV_POLL_S)  # short recv() so we can check the deadline
    deadline = time.perf_counter() + SETUP_TIMEOUT_S
    while time.perf_counter() < deadline:
        event = receive(ws)
        if event is not None and "setupComplete" in event:
            return
    raise TimeoutError(f"No setupComplete from Gemini within {SETUP_TIMEOUT_S} s")


def audio_message(chunk: bytes) -> dict:
    """One audio chunk as realtimeInput message (base64 PCM16, 16 kHz)."""
    return {
        "realtimeInput": {
            "audio": {
                "data": base64.b64encode(chunk).decode("ascii"),
                "mimeType": f"audio/pcm;rate={INPUT_SAMPLE_RATE}",
            }
        }
    }


def send_audio(
    ws,
    audio_path: Path,
    timing: dict,
    stop: threading.Event,
    errors: list,
    tail_s: int = 0,
    *,
    wait_before_send: bool = False,
) -> None:
    """Thread target: sends the WAV in real time, then audioStreamEnd.

    Writes timing["input_start"] and timing["input_end"].
    Errors are stored in `errors`, because a thread cannot raise to the caller.
    """

    def send_block(message: str, duration: float) -> bool:
        nonlocal deadline
        deadline += duration
        if wait_before_send:
            if stop.wait(max(0, deadline - time.perf_counter())):
                return False
            ws.send(message)
            return True
        ws.send(message)
        return not stop.wait(max(0, deadline - time.perf_counter()))

    try:
        with wave.open(str(audio_path), "rb") as audio:
            timing["input_start"] = time.perf_counter()
            deadline = timing["input_start"]
            while not stop.is_set():
                chunk = audio.readframes(CHUNK_FRAMES)
                if not chunk:
                    break
                duration = len(chunk) / (INPUT_SAMPLE_RATE * SAMPLE_WIDTH)
                if not send_block(json.dumps(audio_message(chunk)), duration):
                    return
        if not stop.is_set():
            if tail_s:
                # Keep the original recording boundary separate from the stream end.
                timing["recording_end"] = time.perf_counter()
                silence = json.dumps(audio_message(bytes(CHUNK_FRAMES * SAMPLE_WIDTH)))
                for _ in range(tail_s * 1000 // CHUNK_MS):
                    if stop.is_set():
                        return
                    if not send_block(silence, CHUNK_MS / 1000):
                        return
            timing["input_end"] = time.perf_counter()
            ws.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))
    except Exception as exc:
        errors.append(exc)
        stop.set()


def has_speech(chunk: bytes) -> bool:
    """True if the PCM16 chunk is louder than SPEECH_PEAK (not only silence)."""
    samples = array("h", chunk[: len(chunk) // 2 * 2])
    return any(abs(sample) > SPEECH_PEAK for sample in samples)


def new_collected() -> dict:
    """Empty container for everything we receive."""
    return {
        "audio": [],
        "speech_chunks": 0,
        "source_transcript": [],
        "translated_transcript": [],
    }


def handle_event(
    event: dict, received_at: float, timing: dict, collected: dict
) -> None:
    """Takes one server event and stores audio and transcripts."""
    content = event.get("serverContent") or {}

    for part in (content.get("modelTurn") or {}).get("parts", []):
        inline = part.get("inlineData")
        if not inline:
            continue
        data = base64.b64decode(inline["data"], validate=True)
        if data:
            collected["audio"].append(data)
            if timing.get("first_output_audio") is None:
                timing["first_output_audio"] = received_at
            timing["last_output_audio"] = received_at
            speech = has_speech(data)
            if "chunks" in collected:
                collected["chunks"].append(
                    {
                        "received_at_s": received_at,
                        "frames": len(data) // SAMPLE_WIDTH,
                        "speech": speech,
                    }
                )
            if speech:
                if timing.get("first_speech_audio") is None:
                    timing["first_speech_audio"] = received_at
                timing["last_speech_audio"] = received_at
                # number of chunks up to and including the last speech chunk
                collected["speech_chunks"] = len(collected["audio"])

    source_text = (content.get("inputTranscription") or {}).get("text")
    if source_text:
        collected["source_transcript"].append(source_text)
    translated_text = (content.get("outputTranscription") or {}).get("text")
    if translated_text:
        collected["translated_transcript"].append(translated_text)


def hit_max_wait(timing: dict, now: float) -> bool:
    """True when we waited MAX_WAIT_AFTER_INPUT_S after the input ended."""
    input_end = timing.get("input_end")
    return input_end is not None and now - input_end > MAX_WAIT_AFTER_INPUT_S


def is_finished(timing: dict, now: float) -> bool:
    """True when the input is sent and no new speech came for IDLE_TIMEOUT_S.

    We look at speech, not at any audio: Gemini keeps sending silence.
    """
    input_end = timing.get("input_end")
    if input_end is None:
        return False
    if hit_max_wait(timing, now):
        return True
    last_activity = max(timing.get("last_speech_audio") or input_end, input_end)
    return now - last_activity > IDLE_TIMEOUT_S


def write_output_wav(output_path: Path, chunks: list) -> None:
    """Joins all audio chunks into one 24 kHz mono PCM16 WAV."""
    with wave.open(str(output_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(SAMPLE_WIDTH)
        audio.setframerate(OUTPUT_SAMPLE_RATE)
        audio.writeframes(b"".join(chunks))


def _last_speech(timing: dict):
    """Last audio with speech; falls back to the last audio of any kind."""
    return timing.get("last_speech_audio") or timing.get("last_output_audio")


def build_latency(timing: dict, input_duration_s: float) -> dict:
    """first_audio_latency_ms (TTFA): start of sending -> first translated speech.
    first_any_audio_latency_ms: start of sending -> first audio chunk (also silence).
    completion_lag_ms: end of sending -> last translated speech."""
    return {
        "first_audio_latency_ms": elapsed_ms(
            timing.get("first_speech_audio"), timing.get("input_start")
        ),
        "first_any_audio_latency_ms": elapsed_ms(
            timing.get("first_output_audio"), timing.get("input_start")
        ),
        "completion_lag_ms": elapsed_ms(_last_speech(timing), timing.get("input_end")),
        "input_duration_seconds": round(input_duration_s, 3),
        # time we only waited for the idle timeout (no speech came anymore)
        "idle_wait_ms": elapsed_ms(
            timing.get("session_end"), _last_speech(timing) or timing.get("input_end")
        ),
        # True: stopped at MAX_WAIT_AFTER_INPUT_S, translation may be cut off
        "timed_out": bool(timing.get("timed_out")),
    }


def translate(
    audio_path: Path,
    output_path: Path,
    target_language: str = "en",
    *,
    model: str = MODEL,
    voice: str | None = None,
    system_instruction: str | None = None,
    raw_timestamps_s: dict | None = None,
    tail_s: int = 0,
    diagnostics_dir: Path | None = None,
    wait_before_send: bool = False,
):
    """Translates one WAV file (16 kHz mono PCM16) with Gemini Live Translate.

    Returns (source_transcript, translated_transcript, latency_dict).
    """
    audio_path, output_path = Path(audio_path), Path(output_path)
    if audio_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")

    input_duration_s = check_input_audio(audio_path)
    api_key = get_api_key()

    timing = {
        "input_start": None,
        "input_end": None,
        "first_output_audio": None,
        "last_output_audio": None,
        "first_speech_audio": None,
        "last_speech_audio": None,
    }
    collected = new_collected()
    if diagnostics_dir is not None:
        diagnostics_dir.mkdir(parents=True, exist_ok=False)
        collected["chunks"] = []
    stop = threading.Event()
    sender_errors = []
    sender = None

    ws = connect(api_key)
    try:
        start_session(
            ws,
            target_language,
            model=model,
            voice=voice,
            system_instruction=system_instruction,
        )

        # from now on recv() waits only a short time, so we can check the end
        ws.settimeout(RECV_POLL_S)
        sender = threading.Thread(
            target=send_audio,
            args=(ws, audio_path, timing, stop, sender_errors, tail_s),
            kwargs={"wait_before_send": wait_before_send},
            daemon=True,
        )
        sender.start()

        while not is_finished(timing, time.perf_counter()):
            if sender_errors:
                raise RuntimeError("Audio sending failed") from sender_errors[0]
            try:
                event = receive(ws)
            except (ConnectionError, websocket.WebSocketConnectionClosedException):
                if timing["input_end"] is None:
                    raise
                break  # server closed after the input ended: normal end
            if event is not None:
                handle_event(event, time.perf_counter(), timing, collected)
    finally:
        timing["session_end"] = time.perf_counter()
        timing["timed_out"] = hit_max_wait(timing, timing["session_end"])
        stop.set()
        ws.close()
        if sender is not None:
            sender.join(timeout=5)
        if diagnostics_dir is not None:
            # Preserve even quiet chunks discarded by the benchmark speech threshold.
            if collected["audio"]:
                write_output_wav(diagnostics_dir / "received.wav", collected["audio"])
            (diagnostics_dir / "chunks.json").write_text(
                json.dumps({"timing": timing, "chunks": collected["chunks"]}, indent=2),
                encoding="utf-8",
            )

    if sender_errors:
        raise RuntimeError("Audio sending failed") from sender_errors[0]
    if not collected["audio"]:
        raise RuntimeError("Session finished without translated audio")
    if timing["first_speech_audio"] is None:
        raise RuntimeError("Gemini returned only silence (no translated speech)")

    # save only up to the last speech: the silence at the end is not part of
    # the translation (but Gemini bills it, see received_output_seconds)
    write_output_wav(output_path, collected["audio"][: collected["speech_chunks"]])
    latency = build_latency(timing, input_duration_s)
    if tail_s:
        latency["completion_lag_after_stream_ms"] = latency["completion_lag_ms"]
        latency["completion_lag_ms"] = elapsed_ms(
            _last_speech(timing), timing["recording_end"]
        )
        latency["idle_wait_ms"] = elapsed_ms(
            timing["session_end"], max(timing["input_end"], _last_speech(timing))
        )
    if raw_timestamps_s is not None:
        raw_timestamps_s.update(
            {key: value for key, value in timing.items() if key != "timed_out"}
        )
    received_bytes = sum(len(chunk) for chunk in collected["audio"])
    latency["received_output_seconds"] = round(
        received_bytes / (OUTPUT_SAMPLE_RATE * SAMPLE_WIDTH), 3
    )
    return (
        "".join(collected["source_transcript"]),
        "".join(collected["translated_transcript"]),
        latency,
    )
