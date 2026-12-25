"""
Integration für OpenAI Realtime API für Übersetzungen

braucht: pip install websocket-client numpy python-dotenv

Wav --> zu --> Wav Übersetzung
Quellen und Hilfe für den Code:

https://developers.openai.com/api/docs/guides/voice-websockets?api=realtime&connection-example=python
https://developers.openai.com/api/docs/guides/realtime-conversations#handling-audio-with-websockets
https://github.com/KhalidAbdelaty/gpt-realtime-api/blob/main/test2_translation.py
https://developers.openai.com/api/docs/guides/realtime-translation#close-a-websocket-session

"""

import argparse
import base64
import json
import os
import threading
import time
import wave
from array import array
from pathlib import Path

import websocket
from dotenv import load_dotenv

# Connection setup and audio chunking: samples per second and samples per message.
# wss = WebSocket Secure connection.
URL = "wss://api.openai.com/v1/realtime/translations?model=gpt-realtime-translate"
SAMPLE_RATE = 24000  # The audio has 24,000 samples per second.
CHUNK_FRAMES = 2400  # 2400 / 24000 = 0.1 s, same chunk duration as the cascade
# BYTES_PER_SAMPLE = 2  # 16 Bit pro Messwert

# Silence detection. The value 200 is an estimate (approx. -44 dBFS).
SILENCE_PEAK = 200  # peak = <255 is silence.


# Returns True if a PCM16 chunk is silent: either empty or with a peak amplitude below SILENCE_PEAK.
def _is_silent(pcm: bytes) -> bool:
    samples = array("h")
    samples.frombytes(pcm)
    return not samples or max(abs(s) for s in samples) < SILENCE_PEAK


# Waits for the next message from the server and parses it into an event. Session created or error.
def receive(ws):
    message = ws.recv()
    if not message:
        raise RuntimeError("Connection ended before session.closed")
    event = json.loads(message)
    if event.get("type") == "error":
        error = event.get("error", {})
        raise RuntimeError(f"OpenAI: {error.get('message', error)}")
    return event


# Reads events until one of the given type arrives; all other events are skipped.
def wait_for(ws, event_type):
    while receive(ws).get("type") != event_type:
        pass


def elapsed_ms(end, start):
    if end is None or start is None:
        return None
    return round((end - start) * 1000, 2)


# - Funktion für Audio checken und Verbindung herstellen  -
"""
Die Funktion bekommt 3 Angaben, einmal die Eingabedatei, die Ausgabedatei und die Zeilsprache.
Testet ob output und input Datein gleich sind -> error.
"""


def translate(audio_path: Path, output_path: Path, target_language: str = "en"):
    if audio_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")

    # Check the audio format: it must be mono, 16-bit (two bytes per sample), 24 kHz and uncompressed.
    with wave.open(str(audio_path), "rb") as audio:
        if (
            audio.getnchannels(),
            audio.getsampwidth(),
            audio.getframerate(),
            audio.getcomptype(),
        ) != (1, 2, SAMPLE_RATE, "NONE"):
            raise ValueError("Input must be a 24 kHz, mono, PCM16 WAV file")
        # Reject files without frames, then compute the input duration in seconds from frame count and sample rate.
        if audio.getnframes() == 0:
            raise ValueError("Input recording is empty")
        input_duration = audio.getnframes() / SAMPLE_RATE
    # API-Schlüssel gelesen.
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY in .env")

    timing = {
        "input_start": None,
        "input_end": None,
        "first_output_audio": None,
        "last_output_audio": None,
    }

    # Preparation for sending and receiving: stop signal for the threads, error collection, placeholders.
    sender_errors, transcript, source_transcript, audio_chunks = [], [], [], []
    stop = threading.Event()
    sender = None
    last_speech_index = 0

    # Open the WebSocket connection and pass the API key in the Authorization header.
    ws = websocket.create_connection(
        URL,
        header=[f"Authorization: Bearer {api_key}"],
        timeout=60,
    )

    # Handles sending: streams the audio file to the server in chunks,
    # while the main thread receives responses at the same time.
    def send_audio():
        try:
            with wave.open(str(audio_path), "rb") as audio:
                # Remember when input started (baseline for latency measurement)

                timing["input_start"] = time.perf_counter()
                deadline = timing["input_start"]
                while not stop.is_set():
                    chunk = audio.readframes(CHUNK_FRAMES)
                    # Empty chunk = end of file
                    if not chunk:
                        break
                    # A chunk is only available once it has been fully "spoken"
                    deadline += len(chunk) / (SAMPLE_RATE * 2)
                    if stop.wait(max(0, deadline - time.perf_counter())):
                        return
                    ws.send(
                        json.dumps(
                            {
                                "type": "session.input_audio_buffer.append",
                                "audio": base64.b64encode(chunk).decode("ascii"),
                            }
                        )
                    )
                    # Chunk duration in seconds (2 bytes per sample)

            # Remember when input ended (baseline for completion_lag)
            if not stop.is_set():
                timing["input_end"] = time.perf_counter()
                # Ask the server to flush any pending translation, then close the session
                ws.send(json.dumps({"type": "session.close"}))
        except Exception as exc:
            sender_errors.append(exc)
            ws.abort()

    try:
        wait_for(ws, "session.created")
        # Send the translation configuration to the server.
        ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "audio": {
                            "input": {
                                "transcription": {"model": "gpt-realtime-whisper"}
                            },
                            "output": {"language": target_language},
                        }
                    },
                }
            )
        )
        wait_for(ws, "session.updated")
        # Run send_audio in a separate thread so the main thread can receive responses at the same time.
        sender = threading.Thread(target=send_audio, daemon=True)

        sender.start()
        while True:
            event = receive(ws)
            received_at = time.perf_counter()
            if event["type"] == "session.output_audio.delta":
                # The output format must match
                if (
                    event.get("sample_rate", SAMPLE_RATE) != SAMPLE_RATE
                    or event.get("channels", 1) != 1
                    or event.get("format", "pcm16") != "pcm16"
                ):
                    raise RuntimeError("Received unexpected audio format")
                # Decode Base64 back into audio bytes. Non-empty chunks are stored in the order received.
                data = base64.b64decode(event["delta"], validate=True)
                # print(f"{received_at - timing['input_start']:6.2f}s  {len(data):6d} bytes  peak={max(data) if data else 0}")
                if data:
                    audio_chunks.append(data)
                    if not _is_silent(data):
                        last_speech_index = len(audio_chunks)
                        if timing["first_output_audio"] is None:
                            timing["first_output_audio"] = received_at
                        timing["last_output_audio"] = received_at

            elif event["type"] == "session.input_transcript.delta":
                source_transcript.append(event["delta"])
            elif event["type"] == "session.output_transcript.delta":
                transcript.append(event["delta"])
            elif event["type"] == "session.closed":
                break

    except Exception:
        if sender_errors:
            raise RuntimeError("Audio sending failed") from sender_errors[0]
        raise
    finally:
        # Send the stop signal, close the connection and wait for the sender thread to finish.
        stop.set()
        ws.close()
        if sender is not None:
            sender.join(timeout=5)

    if sender_errors:
        raise RuntimeError("Audio sending failed") from sender_errors[0]
    if not last_speech_index:
        raise RuntimeError("Session finished without audible translated audio")
    # Write the translated audio to the output file.
    with wave.open(str(output_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        # join(...) concatenates the received bytes. Cutting at last_speech_index removes whole silent chunks at the end.
        # Silence at the start and between spoken parts is kept.
        audio.writeframes(b"".join(audio_chunks[:last_speech_index]))

    def since_start(key: str) -> float | None:
        """Rechnet einen Zeitstempel aus `timing` auf source_start = 0 um."""
        value = timing.get(key)
        start = timing.get("input_start")
        if value is None or start is None:
            return None
        return round(value - start, 3)

    # Compute and return the latency.
    latency = {
        "first_audio_latency_ms": elapsed_ms(
            timing["first_output_audio"], timing["input_start"]
        ),
        "completion_lag_ms": elapsed_ms(
            timing["last_output_audio"], timing["input_end"]
        ),
        "input_duration_seconds": round(input_duration, 3),
        "source_start": since_start("input_start"),
        "source_end": since_start("input_end"),
        "first_target_audio": since_start("first_output_audio"),
        "target_end": since_start("last_output_audio"),
    }
    # Return the original transcript, the translated transcript and the latency.
    return "".join(source_transcript), "".join(transcript), latency


"""
sucht nach der env Datei, liest die Eingabedatei, die Ausgabedatei und die Zielsprache ein.
ruft die Funktion translate auf und speichert die Transkripte in einer JSON Datei.

"""


# Translates all conversation turns one after another.
def translate_turns(turns, out_dir: Path):
    # Create the output folder if it does not exist yet
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for number, (speaker, audio_path, target_language) in enumerate(turns, 1):
        output_path = out_dir / f"{number:03d}_{speaker}_{target_language}.wav"

        print(f"Translating turn {number}: {speaker}")
        # Exactly one call per turn
        source, translation, latency = translate(
            audio_path,
            output_path,
            target_language,
        )
        # results is returned; main() prints speaker, original, translation and latency from it.
        results.append(
            {
                "turn": number,
                "speaker": speaker,
                "input_file": str(audio_path),
                "output_file": str(output_path),
                "target_language": target_language,
                "source_transcript": source,
                "translated_transcript": translation,
                "metrics": {
                    "latency": latency,
                    "translation_accuracy": None,
                    "critical_information": None,
                    "terminology": None,
                },
            }
        )

        # Save after every turn
        (out_dir / "conversation.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return results


def parse_args():

    parser = argparse.ArgumentParser(
        description="Translate WAV turns (24 kHz, mono, PCM16) with OpenAI realtime translation."
    )
    # --turn for each conversation turn, --out for the output folder
    parser.add_argument(
        "--turn",
        nargs=3,
        action="append",
        required=True,
        metavar=("SPEAKER", "AUDIO_FILE", "TARGET_LANG"),
        help="One conversation turn. Repeat for each turn. TARGET_LANG is the "
        "language to translate INTO (e.g. en, de).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("out"),
        help="Output directory (default: .../out)",
    )
    return parser.parse_args()


def main():
    for directory in (
        Path(__file__).resolve().parent,
        *Path(__file__).resolve().parents,
    ):
        if (directory / ".env").is_file():
            load_dotenv(directory / ".env")
            break

    args = parse_args()

    turns = []
    for speaker, audio_file, target_language in args.turn:
        audio_path = Path(audio_file)
        if not audio_path.is_file():
            raise SystemExit(f"Audio file not found: {audio_path}")
        turns.append((speaker, audio_path, target_language))

    results = translate_turns(turns, args.out)
    # Console log
    for turn in results:
        print(f"\n{turn['turn']}. {turn['speaker']}")
        print(f"Original: {turn['source_transcript']}")
        print(f"Translation: {turn['translated_transcript']}")
        print(f"Latency: {turn['metrics']['latency']}")


# Runs when the script is executed directly.
if __name__ == "__main__":
    main()
