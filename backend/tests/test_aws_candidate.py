"""run AWS cascade with simulated service responses + no network calls"""

import sys
import wave
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from app.benchmark.cascade_pipeline import CascadeProcessingError
from app.candidates.c_aws import AWSCascadeCandidate
from app.core.audio_polly import pcm_to_wav
from app.integrations import i_aws
from tests.fake_aws_transcribe import install_fake_transcribe

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="Transcribe streaming requires Python 3.12."
)


@pytest.fixture
def candidate():
    return AWSCascadeCandidate(region="test-region")


@pytest.fixture
def priced_candidate(candidate):
    """use fixed test rates so changes to AWS list prices do not break tests"""
    assert candidate.price_config is not None
    stages = candidate.price_config["stages"]
    stages["stt"]["region_unit_prices"] = {"test-region": 0.06}
    stages["mt"]["unit_price"] = 20.0
    stages["tts"]["engine_unit_prices"] = {"neural": 10.0, "standard": 5.0}
    return candidate


@pytest.fixture
def audio_path(tmp_path):
    path = tmp_path / "input.wav"
    path.write_bytes(pcm_to_wav(b"\x01\x00" * 2400, 16000))
    return path


def polly_response(text, *chunks):
    body = SimpleNamespace(
        iter_chunks=lambda *, chunk_size: iter(chunks),
        close=Mock(),
    )
    return {
        "AudioStream": body,
        "ContentType": "audio/pcm",
        "RequestCharacters": len(text),
    }


@pytest.fixture
def aws_services(monkeypatch):
    stream = install_fake_transcribe(monkeypatch)
    translate = Mock(spec_set=["translate_text", "close"])
    polly = Mock(spec_set=["synthesize_speech", "close"])

    translations = {"Hello": "Hallo", "world": "Welt"}
    translate.translate_text.side_effect = lambda **request: {
        "TranslatedText": translations[request["Text"]]
    }

    def synthesize_speech(**request):
        text = request["Text"]
        # Each segment starts with silence and ends with a distinct sample.
        sample = {"Hallo": b"\xe8\x03", "Welt": b"\xd0\x07"}[text]
        return polly_response(text, b"\x00\x00", sample)

    polly.synthesize_speech.side_effect = synthesize_speech
    clients = {"translate": translate, "polly": polly}

    def create_client(service, region):
        assert region == "test-region"
        return clients[service]

    monkeypatch.setattr(i_aws, "create_aws_client", create_client)
    return stream, translate, polly


def test_translates_final_segments_and_joins_audio(candidate, audio_path, aws_services):
    stream, translate, polly = aws_services
    result = candidate.translate(audio_path, "en-GB", "de")

    assert stream.request["language_code"] == "en-GB"
    assert translate.translate_text.call_args_list == [
        call(Text="Hello", SourceLanguageCode="en", TargetLanguageCode="de"),
        call(Text="world", SourceLanguageCode="en", TargetLanguageCode="de"),
    ]
    requests = [item.kwargs for item in polly.synthesize_speech.call_args_list]
    assert [request["Text"] for request in requests] == ["Hallo", "Welt"]
    assert all(request["LanguageCode"] == "de-DE" for request in requests)

    assert result.candidate == "cascade_aws"
    assert result.source_transcript == "Hello world"
    assert result.translated_transcript == "Hallo Welt"
    assert result.output_sample_rate == 16000
    with wave.open(BytesIO(result.translated_audio), "rb") as audio:
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.getframerate() == 16000
        assert audio.getnframes() == 4
        assert audio.readframes(4) == b"\x00\x00\xe8\x03\x00\x00\xd0\x07"

    translate.close.assert_called_once_with()
    polly.close.assert_called_once_with()


def test_records_stage_timings_and_usage(candidate, audio_path, aws_services):
    result = candidate.translate(audio_path, "en-GB", "de")
    metadata = result.metadata

    segments = metadata["segments"]
    audio_segments = metadata["audio_segments"]
    assert [item["segment_id"] for item in segments] == [1, 2]
    assert [item["segment_id"] for item in audio_segments] == [1, 2]
    for segment, audio in zip(segments, audio_segments, strict=True):
        assert segment["translation_ms"] >= 0
        assert audio["synthesis_ms"] >= 0
        assert segment["received_at_ms"] <= segment["completed_at_ms"]
        assert segment["completed_at_ms"] <= audio["completed_at_ms"]

    assert result.time_to_first_audio_ms == pytest.approx(
        metadata["first_audible_audio_at_ms"] - metadata["input_started_at_ms"]
    )
    assert metadata["time_to_first_chunk_ms"] <= result.time_to_first_audio_ms
    assert result.input_audio_duration_s == pytest.approx(0.15)
    assert result.output_audio_duration_s == pytest.approx(4 / 16000)
    assert metadata["usage"]["stt"]["audio_seconds"] == pytest.approx(0.15)
    assert metadata["usage"]["mt"]["characters"] == 10
    assert metadata["usage"]["tts"]["characters"] == 9


def test_silent_audio_has_no_first_audible_time(candidate, audio_path, aws_services):
    _, _, polly = aws_services
    polly.synthesize_speech.side_effect = lambda **request: polly_response(
        request["Text"], b"\x00\x00"
    )

    result = candidate.translate(audio_path, "en-GB", "de")

    assert result.metadata["time_to_first_chunk_ms"] is not None
    assert result.metadata["first_audible_audio_at_ms"] is None
    assert result.time_to_first_audio_ms is None


def test_translation_error_closes_clients(candidate, audio_path, aws_services):
    _, translate, polly = aws_services
    translate.translate_text.side_effect = RuntimeError("Translation failed")

    with pytest.raises(CascadeProcessingError) as error:
        candidate.translate(audio_path, "en-GB", "de")

    assert error.value.stage == "translation"
    assert error.value.segment_id == 1
    polly.synthesize_speech.assert_not_called()
    translate.close.assert_called_once_with()
    polly.close.assert_called_once_with()


@pytest.mark.parametrize(
    ("engine", "expected_tts", "expected_total"),
    [
        ("neural", 0.00009, 0.00044),
        ("standard", 0.000045, 0.000395),
    ],
)
def test_costs_use_polly_engine(
    priced_candidate,
    audio_path,
    aws_services,
    monkeypatch,
    engine,
    expected_tts,
    expected_total,
):
    voice = i_aws.PollyVoice("de-DE", "test-voice", engine)
    monkeypatch.setitem(i_aws.POLLY_VOICES, "de", voice)

    result = priced_candidate.translate(audio_path, "en-GB", "de")
    costs = result.metadata["costs"]

    assert costs["complete"] is True
    assert costs["stages"]["stt"]["cost"] == pytest.approx(0.00015)
    assert costs["stages"]["mt"]["cost"] == pytest.approx(0.0002)
    assert costs["stages"]["tts"]["cost"] == pytest.approx(expected_tts)
    assert result.cost_usd == pytest.approx(expected_total)


def test_unknown_region_keeps_partial_costs(candidate, audio_path, aws_services):
    result = candidate.translate(audio_path, "en-GB", "de")
    costs = result.metadata["costs"]

    assert costs["complete"] is False
    assert costs["stages"]["stt"]["cost"] is None
    assert costs["stages"]["mt"]["cost"] > 0
    assert costs["stages"]["tts"]["cost"] > 0
    assert result.cost_usd is None


def test_missing_polly_usage_prevents_total(priced_candidate, audio_path, aws_services):
    _, _, polly = aws_services
    synthesize = polly.synthesize_speech.side_effect

    def omit_last_character_count(**request):
        response = synthesize(**request)
        if request["Text"] == "Welt":
            del response["RequestCharacters"]
        return response

    polly.synthesize_speech.side_effect = omit_last_character_count
    result = priced_candidate.translate(audio_path, "en-GB", "de")

    assert result.metadata["usage"]["tts"]["characters"] is None
    assert result.metadata["costs"]["stages"]["tts"]["cost"] is None
    assert result.metadata["costs"]["complete"] is False
    assert result.cost_usd is None
