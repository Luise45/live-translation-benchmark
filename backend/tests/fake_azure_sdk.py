"""Minimal stand-in for the Azure Speech SDK, shared by the Azure Live Interpreter tests."""

import wave
from io import BytesIO
from types import SimpleNamespace


class Signal:
    def __init__(self):
        self.handlers = []

    def connect(self, handler):
        self.handlers.append(handler)

    def emit(self, event):
        for handler in self.handlers:
            handler(event)


class Done:
    def get(self):
        return None


def wav_chunk(samples: bytes, rate: int = 16000) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(samples)
    return buffer.getvalue()


def fake_sdk(scenario):
    """Build a minimal Speech SDK stand-in that replays the scenario when input ends."""
    sdk = SimpleNamespace(
        ResultReason=SimpleNamespace(TranslatedSpeech="translated"),
        CancellationReason=SimpleNamespace(Error="error", EndOfStream="eos"),
        PropertyId=SimpleNamespace(
            SpeechServiceConnection_AutoDetectSourceLanguageResult="lang"
        ),
        created={},
    )

    class Config:
        def __init__(self, subscription, endpoint):
            sdk.created["config"] = self
            self.subscription, self.endpoint, self.targets, self.voice_name = (
                subscription,
                endpoint,
                [],
                None,
            )

        def add_target_language(self, language):
            self.targets.append(language)

    class Stream:
        def __init__(self, stream_format):
            self.written, self.closed = [], False
            sdk.created["stream"] = self

        def write(self, data):
            self.written.append(data)

        def close(self):
            self.closed = True
            scenario(sdk.created["recognizer"])

    class Recognizer:
        def __init__(
            self, translation_config, audio_config, auto_detect_source_language_config
        ):
            sdk.created["recognizer"] = self
            self.recognized, self.synthesizing = Signal(), Signal()
            self.canceled, self.session_stopped = Signal(), Signal()
            self.stopped = False

        def start_continuous_recognition_async(self):
            return Done()

        def stop_continuous_recognition_async(self):
            self.stopped = True
            return Done()

    class PhraseList:
        @staticmethod
        def from_recognizer(recognizer):
            sdk.created["phrase_list"] = phrase_list = PhraseList()
            phrase_list.recognizer, phrase_list.phrases = recognizer, []
            return phrase_list

        def addPhrase(self, phrase):  # noqa: N802 (Speech SDK name)
            self.phrases.append(phrase)

    sdk.PhraseListGrammar = PhraseList
    sdk.translation = SimpleNamespace(
        SpeechTranslationConfig=Config, TranslationRecognizer=Recognizer
    )
    sdk.languageconfig = SimpleNamespace(AutoDetectSourceLanguageConfig=lambda: "auto")
    sdk.audio = SimpleNamespace(
        AudioStreamFormat=lambda **kwargs: kwargs,
        PushAudioInputStream=Stream,
        AudioConfig=lambda stream: stream,
    )
    return sdk


def recognized(text, translation, target="de"):
    return SimpleNamespace(
        result=SimpleNamespace(
            reason="translated",
            text=text,
            translations={target: translation},
            properties={"lang": "en-US"},
        )
    )


def synthesized(audio):
    return SimpleNamespace(result=SimpleNamespace(audio=audio))
