import wave
from io import BytesIO
from unittest.mock import Mock

import pytest

from app.integrations import i_aws


@pytest.fixture
def polly_provider(monkeypatch):
    audio_stream = Mock()

    audio_stream.iter_chunks.side_effect = (
        lambda **kwargs: iter([b"\x01\x00"])
    )

    client = Mock()

    client.synthesize_speech.return_value = {
        "AudioStream": audio_stream,
        "ContentType": "audio/pcm",
        "RequestCharacters": 5,
    }

    client_factory = Mock(return_value=client)

    monkeypatch.setattr(
        i_aws,
        "create_aws_client",
        client_factory,
    )

    provider = i_aws.AWSPollyProvider(
        region="eu-central-1",
        target_language="en",
    )

    client_factory.assert_called_once_with(
        "polly",
        "eu-central-1",
    )

    yield provider, client, audio_stream

    provider.close()


@pytest.mark.parametrize(
    ("language", "expected_voice", "expected_engine"),
    [
        ("de", "Vicki", "neural"),
        ("en-GB", "Amy", "neural"),
        ("ar-XA", "Zeina", "standard"),
        ("ru", "Tatyana", "standard"),
    ],
)
def test_resolves_configured_voice(
    language,
    expected_voice,
    expected_engine,
):
    voice = i_aws.polly_voice_for_language(language)

    assert voice.voice_id == expected_voice
    assert voice.engine == expected_engine


@pytest.mark.parametrize("language", ["bg", "de-ZZ"])
def test_missing_voice_configuration_prevents_client_setup(
    monkeypatch,
    language,
):
    client_factory = Mock()

    monkeypatch.setattr(
        i_aws,
        "create_aws_client",
        client_factory,
    )

    with pytest.raises(ValueError):
        i_aws.AWSPollyProvider(
            region="eu-central-1",
            target_language=language,
        )

    client_factory.assert_not_called()


def test_streams_complete_pcm_samples_and_returns_wav(
    polly_provider,
):
    provider, client, audio_stream = polly_provider

    received_chunks = []

    def pcm_blocks():
        yield b"\x01"

        assert received_chunks == []

        yield b"\x00\x02\x00"

        assert received_chunks == [
            b"\x01\x00\x02\x00"
        ]

        yield b"\x03\x00"

        assert received_chunks[-1] == b"\x03\x00"

    audio_stream.iter_chunks.side_effect = (
        lambda **kwargs: pcm_blocks()
    )

    result = provider.synthesize_stream(
        "Hello",
        on_chunk=received_chunks.append,
    )

    assert received_chunks == [
        b"\x01\x00\x02\x00",
        b"\x03\x00",
    ]

    with wave.open(BytesIO(result), "rb") as audio:
        assert audio.getframerate() == 16000
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2

        assert audio.readframes(
            audio.getnframes()
        ) == b"".join(received_chunks)

    client.synthesize_speech.assert_called_once_with(
        Text="Hello",
        TextType="text",
        VoiceId="Joanna",
        LanguageCode="en-US",
        Engine="neural",
        OutputFormat="pcm",
        SampleRate="16000",
    )

    audio_stream.iter_chunks.assert_called_once_with(
        chunk_size=3200
    )

    audio_stream.close.assert_called_once()


def test_accumulates_reported_character_usage(
    polly_provider,
):
    provider, client, _ = polly_provider

    provider.synthesize_stream(
        "Hello",
        on_chunk=lambda _: None,
    )

    client.synthesize_speech.return_value[
        "RequestCharacters"
    ] = 7

    provider.synthesize_stream(
        "Goodbye",
        on_chunk=lambda _: None,
    )

    assert provider.request_characters == 12
    assert client.synthesize_speech.call_count == 2


def test_missing_character_usage_preserves_audio(
    polly_provider,
):
    provider, client, _ = polly_provider

    del client.synthesize_speech.return_value[
        "RequestCharacters"
    ]

    result = provider.synthesize_stream(
        "Hello",
        on_chunk=lambda _: None,
    )

    assert result.startswith(b"RIFF")
    assert provider.request_characters is None

    client.synthesize_speech.return_value[
        "RequestCharacters"
    ] = 5

    provider.synthesize_stream(
        "Hello",
        on_chunk=lambda _: None,
    )

    assert provider.request_characters is None


@pytest.mark.parametrize("text", [" ", "a" * 3001])
def test_invalid_text_prevents_synthesis_request(
    polly_provider,
    text,
):
    provider, client, _ = polly_provider

    with pytest.raises(ValueError):
        provider.synthesize_stream(
            text,
            on_chunk=lambda _: None,
        )

    client.synthesize_speech.assert_not_called()


def test_missing_audio_stream_is_rejected(
    polly_provider,
):
    provider, client, _ = polly_provider

    del client.synthesize_speech.return_value[
        "AudioStream"
    ]

    with pytest.raises(ValueError, match="no audio stream"):
        provider.synthesize_stream(
            "Hello",
            on_chunk=lambda _: None,
        )


@pytest.mark.parametrize(
    "content_type",
    ["audio/mpeg", None],
)
def test_rejects_unexpected_audio_encoding(
    polly_provider,
    content_type,
):
    provider, client, audio_stream = polly_provider

    client.synthesize_speech.return_value[
        "ContentType"
    ] = content_type

    with pytest.raises(ValueError):
        provider.synthesize_stream(
            "Hello",
            on_chunk=lambda _: None,
        )

    audio_stream.close.assert_called_once()


@pytest.mark.parametrize(
    "blocks",
    [
        [],
        [b"\x01\x00\x02"],
    ],
)
def test_rejects_empty_or_incomplete_pcm_audio(
    polly_provider,
    blocks,
):
    provider, _, audio_stream = polly_provider

    audio_stream.iter_chunks.side_effect = (
        lambda **kwargs: iter(blocks)
    )

    with pytest.raises(ValueError):
        provider.synthesize_stream(
            "Hello",
            on_chunk=lambda _: None,
        )

    audio_stream.close.assert_called_once()


def test_closes_audio_stream_when_callback_fails(
    polly_provider,
):
    provider, _, audio_stream = polly_provider

    def fail_callback(_):
        raise RuntimeError("Simulated callback failure")

    with pytest.raises(
        RuntimeError,
        match="Simulated callback failure",
    ):
        provider.synthesize_stream(
            "Hello",
            on_chunk=fail_callback,
        )

    audio_stream.close.assert_called_once()


def test_closes_audio_stream_when_reading_fails(
    polly_provider,
):
    provider, _, audio_stream = polly_provider

    received_chunks = []

    def failing_blocks():
        yield b"\x01\x00"
        raise TimeoutError("Simulated read timeout")

    audio_stream.iter_chunks.side_effect = (
        lambda **kwargs: failing_blocks()
    )

    with pytest.raises(TimeoutError):
        provider.synthesize_stream(
            "Hello",
            on_chunk=received_chunks.append,
        )

    assert received_chunks == [b"\x01\x00"]

    audio_stream.close.assert_called_once()


def test_close_is_idempotent(polly_provider):
    provider, client, _ = polly_provider

    provider.close()
    provider.close()

    client.close.assert_called_once()

    with pytest.raises(RuntimeError, match="closed"):
        provider.synthesize_stream(
            "Hello",
            on_chunk=lambda _: None,
        )
