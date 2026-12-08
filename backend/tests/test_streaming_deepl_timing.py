from app.benchmark import streaming_deepgram_deepl as cascade
from types import SimpleNamespace

import json
import queue
import time
import wave

from app.integrations import i_deepgram_streaming


def test_translation_during_audio(monkeypatch, tmp_path):
    """Checks streaming, order and non-blocking translation."""

    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")

    # Generate 1.5 seconds of synthetic audio
    audio_path = tmp_path / "test.wav"

    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 24000)

    class FakeWebSocket:
        def __init__(self):
            self.messages = queue.Queue()
            self.chunks = 0
            self.close_requested = False

        def settimeout(self, timeout):
            pass

        def send_binary(self, data):
            self.chunks += 1

            # Deliver results while audio is still being sent
            if self.chunks in (2, 3):
                text = (
                    "Guten Tag"
                    if self.chunks == 2
                    else "Wie geht es Ihnen?"
                )

                self.messages.put(json.dumps({
                    "type": "Results",
                    "is_final": True,
                    "channel": {
                        "alternatives": [
                            {"transcript": text}
                        ]
                    },
                }))

        def send(self, data):
            if json.loads(data).get("type") == "CloseStream":
                self.close_requested = True

        def recv(self):
            try:
                return self.messages.get(timeout=0.05)
            except queue.Empty:
                if self.close_requested:
                    time.sleep(0.05)
                    return ""
                raise (
                    i_deepgram_streaming.websocket
                    .WebSocketTimeoutException()
                )

        def close(self):
            pass

    monkeypatch.setattr(
        i_deepgram_streaming.websocket,
        "create_connection",
        lambda *args, **kwargs: FakeWebSocket(),
    )

    def fake_translate(text, *, source_language, target_language):
        assert source_language == "DE"
        assert target_language == "EN-US"

        # Artificially slow down the first translation
        if text == "Guten Tag":
            time.sleep(0.35)
            return "Hello"

        return "How are you?"

    lifecycle = []

    def create_translator():
        lifecycle.append("created")
        return SimpleNamespace(
            name="deepl",
            translate=fake_translate,
            close=lambda: lifecycle.append("closed"),
        )

    monkeypatch.setattr(
        cascade, "DeepLTranslationProvider", create_translator
    )

    result = i_deepgram_streaming.transcribe_streaming(
        str(audio_path),
        output_path=str(tmp_path / "result.json"),
        target_lang="EN-US", source_lang="DE",
    )

    assert lifecycle == ["created", "closed"]

    segments = result["final_results"]
    translations = result["translation_results"]

    # Both segments were translated
    assert len(segments) == 2
    assert len(translations) == 2

    # Order and mapping are correct
    assert [t["segment_id"] for t in translations] == [1, 2]
    assert [t["translated_text"] for t in translations] == [
        "Hello",
        "How are you?",
    ]

    # Second segment arrives while DeepL
    # is still translating the first segment
    assert (
        segments[1]["received_at_seconds"]
        < translations[0]["completed_at_seconds"]
    )

    # First translation finishes before audio ends
    assert (
        translations[0]["completed_at_seconds"]
        < result["audio_finished_at_seconds"]
    )

    # Translation times were recorded
    assert all(
        t["translation_seconds"] >= 0
        for t in translations
    )
