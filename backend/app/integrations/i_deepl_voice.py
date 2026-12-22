"""
Integration for the DeepL Voice API (real-time speech-to-speech translation).

purpose:
Streams a WAV file in real-time chunks to DeepL Voice and receives
translated speech and transcripts.

Two steps (DeepL's flow):
1. REST: POST /v3/voice/realtime -> streaming_url + one-time token
2. WebSocket: connect to streaming_url?token=..., send audio, receive results

Input:  WAV, 16 kHz, mono, PCM16 (the candidate prepares this)
Output: WAV, 24 kHz, mono, PCM16

called by:
- candidates/c_deepl_voice.py

sources:
https://developers.deepl.com/api-reference/voice/request-session
https://developers.deepl.com/api-reference/voice/websocket-streaming
https://developers.deepl.com/docs/voice/voice-api-requirements
"""

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from array import array
from pathlib import Path

import websocket

SESSION_URL = "https://api.deepl.com/v3/voice/realtime"

INPUT_SAMPLE_RATE = 16000  # we send PCM s16le, mono, 16 kHz
OUTPUT_SAMPLE_RATE = 24000  # we ask for PCM s16le, mono, 24 kHz
SAMPLE_WIDTH = 2  # PCM16 = 2 bytes per sample
SOURCE_CONTENT_TYPE = f"audio/pcm;encoding=s16le;rate={INPUT_SAMPLE_RATE}"
TARGET_CONTENT_TYPE = f"audio/pcm;encoding=s16le;rate={OUTPUT_SAMPLE_RATE}"

# DeepL recommends chunks of 50-250 ms; we send 100 ms in real time
CHUNK_MS = 100
CHUNK_FRAMES = INPUT_SAMPLE_RATE * CHUNK_MS // 1000
SESSION_TIMEOUT_S = 15.0  # REST request for the session
RECV_POLL_S = 0.5  # how long one recv() waits before we check again
MAX_WAIT_AFTER_INPUT_S = 30.0  # safety limit if end_of_stream never comes

# A chunk counts as speech if its loudest sample is above this value.
# Same threshold as SILENCE_PEAK in i_openai.py.
SPEECH_PEAK = 200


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
    """Reads DEEPL_VOICE_API_KEY, falls back to DEEPL_API_KEY.

    The cascade uses DEEPL_API_KEY (often a Free key). Voice needs a paid
    API key, so a separate variable lets both work side by side.
    """
    api_key = (
        os.getenv("DEEPL_VOICE_API_KEY") or os.getenv("DEEPL_API_KEY") or ""
    ).strip()
    if not api_key:
        raise ValueError("Set DEEPL_VOICE_API_KEY (or DEEPL_API_KEY) in .env")
    if api_key.endswith(":fx"):
        raise ValueError(
            "This is a DeepL API Free key (ends with ':fx'). "
            "The Voice API needs a paid DeepL API subscription."
        )
    return api_key


def build_session_request(source_language: str, target_language: str) -> dict:
    """Body for POST /v3/voice/realtime.

    source_language_mode "auto": the source language is only a hint, like
    OpenAI and Gemini, which detect the source language themselves.
    """
    return {
        "source_media_content_type": SOURCE_CONTENT_TYPE,
        "source_language": source_language,
        "source_language_mode": "auto",
        "target_languages": [target_language],
        "target_media_languages": [target_language],  # one language as speech
        "target_media_content_type": TARGET_CONTENT_TYPE,
        "message_format": "json",
    }


def request_session(api_key: str, body: dict) -> tuple[str, str]:
    """POST /v3/voice/realtime. Returns (streaming_url, token)."""
    request = urllib.request.Request(
        SESSION_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"DeepL-Auth-Key {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=SESSION_TIMEOUT_S) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"DeepL session request failed: HTTP {exc.code}: {detail}"
        ) from exc
    return data["streaming_url"], data["token"]


def connect(streaming_url: str, token: str):
    """Opens the WebSocket. The one-time token is a query parameter."""
    url = f"{streaming_url}?token={urllib.parse.quote(token, safe='')}"
    return websocket.create_connection(url, timeout=30)


def receive(ws):
    """Reads one message. Returns a dict, or None on a short timeout."""
    try:
        message = ws.recv()
    except websocket.WebSocketTimeoutException:
        return None
    if not message:
        raise ConnectionError("DeepL closed the connection")
    if isinstance(message, bytes):
        message = message.decode("utf-8")
    event = json.loads(message)
    if "error" in event:
        error = event["error"] or {}
        raise RuntimeError(
            f"DeepL: {error.get('error_message')} (code {error.get('error_code')})"
        )
    return event


def audio_message(chunk: bytes) -> dict:
    """One audio chunk as source_media_chunk message (base64 PCM16, 16 kHz)."""
    return {"source_media_chunk": {"data": base64.b64encode(chunk).decode("ascii")}}


def send_audio(
    ws, audio_path: Path, timing: dict, stop: threading.Event, errors: list
) -> None:
    """Thread target: sends the WAV in real time, then end_of_source_media.

    Writes timing["input_start"] and timing["input_end"].
    Errors are stored in `errors`, because a thread cannot raise to the caller.
    """
    try:
        with wave.open(str(audio_path), "rb") as audio:
            timing["input_start"] = time.perf_counter()
            deadline = timing["input_start"]
            while not stop.is_set():
                chunk = audio.readframes(CHUNK_FRAMES)
                if not chunk:
                    break
                ws.send(json.dumps(audio_message(chunk)))
                # wait as long as the chunk lasts -> real-time speed (DeepL max: 2x)
                deadline += len(chunk) / (INPUT_SAMPLE_RATE * SAMPLE_WIDTH)
                if stop.wait(max(0, deadline - time.perf_counter())):
                    return
        if not stop.is_set():
            timing["input_end"] = time.perf_counter()
            ws.send(json.dumps({"end_of_source_media": {}}))
    except Exception as exc:
        errors.append(exc)
        stop.set()


def has_speech(chunk: bytes) -> bool:
    """True if the PCM16 chunk is louder than SPEECH_PEAK (not only silence)."""
    samples = array("h", chunk[: len(chunk) // 2 * 2])
    return any(abs(sample) > SPEECH_PEAK for sample in samples)


def new_collected() -> dict:
    """Empty container for everything we receive.

    Transcripts are dicts keyed by start_time, so a segment that DeepL
    sends again is stored only once.
    """
    return {"audio": [], "source_segments": {}, "target_segments": {}, "done": False}


def _store_concluded(segments: dict, update: dict) -> None:
    for segment in update.get("concluded") or []:
        segments[(segment.get("start_time"), segment.get("end_time"))] = segment.get(
            "text", ""
        )


def handle_event(
    event: dict, received_at: float, timing: dict, collected: dict
) -> None:
    """Takes one server event and stores audio, transcripts and the end signal."""
    media = event.get("target_media_chunk")
    if media:
        for packet in media.get("data") or []:
            data = base64.b64decode(packet, validate=True)
            if not data:
                continue
            collected["audio"].append(data)
            if timing.get("first_output_audio") is None:
                timing["first_output_audio"] = received_at
            timing["last_output_audio"] = received_at
            if has_speech(data):
                if timing.get("first_speech_audio") is None:
                    timing["first_speech_audio"] = received_at
                timing["last_speech_audio"] = received_at

    if "source_transcript_update" in event:
        _store_concluded(
            collected["source_segments"], event["source_transcript_update"]
        )
    if "target_transcript_update" in event:
        _store_concluded(
            collected["target_segments"], event["target_transcript_update"]
        )
    if "end_of_stream" in event:
        collected["done"] = True


def joined_text(segments: dict) -> str:
    """Segments in time order, joined with spaces."""
    ordered = sorted(
        segments.items(), key=lambda item: (item[0][0] or 0, item[0][1] or 0)
    )
    return " ".join(text.strip() for _, text in ordered if text and text.strip())


def hit_max_wait(timing: dict, now: float) -> bool:
    """True when we waited MAX_WAIT_AFTER_INPUT_S after the input ended."""
    input_end = timing.get("input_end")
    return input_end is not None and now - input_end > MAX_WAIT_AFTER_INPUT_S


def is_finished(timing: dict, collected: dict, now: float) -> bool:
    """DeepL sends end_of_stream as last message; MAX_WAIT is only a safety net."""
    return collected["done"] or hit_max_wait(timing, now)


def write_output_wav(output_path: Path, chunks: list) -> None:
    """Joins all audio chunks into one 24 kHz mono PCM16 WAV."""
    with wave.open(str(output_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(SAMPLE_WIDTH)
        audio.setframerate(OUTPUT_SAMPLE_RATE)
        audio.writeframes(b"".join(chunks))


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
        "completion_lag_ms": elapsed_ms(
            timing.get("last_speech_audio"), timing.get("input_end")
        ),
        "input_duration_seconds": round(input_duration_s, 3),
        # True: stopped at MAX_WAIT_AFTER_INPUT_S without end_of_stream
        "timed_out": bool(timing.get("timed_out")),
    }


def translate(
    audio_path: Path, output_path: Path, source_language: str, target_language: str
):
    """Translates one WAV file (16 kHz mono PCM16) with DeepL Voice.

    Returns (source_transcript, translated_transcript, latency_dict).
    """
    audio_path, output_path = Path(audio_path), Path(output_path)
    if audio_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")

    input_duration_s = check_input_audio(audio_path)
    api_key = get_api_key()

    # step 1: REST session (no audio is sent yet, so this is not billed)
    streaming_url, token = request_session(
        api_key, build_session_request(source_language, target_language)
    )

    timing = {
        "input_start": None,
        "input_end": None,
        "first_output_audio": None,
        "last_output_audio": None,
        "first_speech_audio": None,
        "last_speech_audio": None,
    }
    collected = new_collected()
    stop = threading.Event()
    sender_errors = []
    sender = None

    # step 2: WebSocket
    ws = connect(streaming_url, token)
    try:
        ws.settimeout(RECV_POLL_S)  # short recv() so we can check the end
        sender = threading.Thread(
            target=send_audio,
            args=(ws, audio_path, timing, stop, sender_errors),
            daemon=True,
        )
        sender.start()

        while not is_finished(timing, collected, time.perf_counter()):
            if sender_errors:
                raise RuntimeError("Audio sending failed") from sender_errors[0]
            try:
                event = receive(ws)
            except (ConnectionError, websocket.WebSocketConnectionClosedException):
                if timing["input_end"] is None:
                    raise
                break  # server closed after the input ended
            if event is not None:
                handle_event(event, time.perf_counter(), timing, collected)
    finally:
        timing["session_end"] = time.perf_counter()
        timing["timed_out"] = not collected["done"] and hit_max_wait(
            timing, timing["session_end"]
        )
        stop.set()
        ws.close()
        if sender is not None:
            sender.join(timeout=5)

    if sender_errors:
        raise RuntimeError("Audio sending failed") from sender_errors[0]
    if not collected["audio"]:
        raise RuntimeError("Session finished without translated audio")
    if timing["first_speech_audio"] is None:
        raise RuntimeError("DeepL returned only silence (no translated speech)")

    write_output_wav(output_path, collected["audio"])
    return (
        joined_text(collected["source_segments"]),
        joined_text(collected["target_segments"]),
        build_latency(timing, input_duration_s),
    )
