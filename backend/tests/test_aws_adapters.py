from unittest.mock import Mock

import pytest

from app.integrations import i_aws


@pytest.fixture
def translation_provider(monkeypatch):
    client = Mock()

    client.translate_text.return_value = {
        "TranslatedText": "Hello"
    }

    monkeypatch.setattr(
        i_aws,
        "create_aws_client",
        lambda service, region: client,
    )

    provider = i_aws.AWSTranslationProvider(
        region="eu-central-1"
    )

    yield provider, client

    provider.close()


@pytest.mark.parametrize(
    ("language", "expected_code"),
    [
        ("de", "de"),
        ("EN_us", "en"),
        ("es-MX", "es-MX"),
        ("fr-CA", "fr-CA"),
        ("ar-XA", "ar"),
        ("et-EE", "et"),
    ],
)
def test_translate_language_code(language, expected_code):
    assert i_aws.translate_language_code(language) == expected_code


@pytest.mark.parametrize(
    "language",
    [
        "de-ZZ",
        "unknown",
        "",
    ],
)
def test_unsupported_language_is_rejected(language):
    with pytest.raises(ValueError):
        i_aws.translate_language_code(language)


def test_translate_returns_text_and_counts_characters(
    translation_provider,
):
    provider, client = translation_provider

    result = provider.translate(
        "Hallo",
        source_language="de",
        target_language="en",
    )

    assert result == "Hello"
    assert provider.request_characters == 5

    client.translate_text.assert_called_once_with(
        Text="Hallo",
        SourceLanguageCode="de",
        TargetLanguageCode="en",
    )


def test_identical_language_skips_request(
    translation_provider,
):
    provider, client = translation_provider

    result = provider.translate(
        "Hi",
        source_language="en",
        target_language="en-US",
    )

    assert result == "Hi"
    assert provider.request_characters == 0

    client.translate_text.assert_not_called()


@pytest.mark.parametrize(
    ("text", "source_language", "target_language"),
    [
        (" ", "de", "en"),
        ("ä" * 5001, "de", "en"),
        ("Hallo", "de-ZZ", "en"),
    ],
)
def test_invalid_input_is_rejected_before_request(
    translation_provider,
    text,
    source_language,
    target_language,
):
    provider, client = translation_provider

    with pytest.raises(ValueError):
        provider.translate(
            text,
            source_language=source_language,
            target_language=target_language,
        )

    client.translate_text.assert_not_called()


def test_empty_provider_translation_is_rejected(
    translation_provider,
):
    provider, client = translation_provider

    client.translate_text.return_value = {
        "TranslatedText": " "
    }

    with pytest.raises(ValueError, match="usable translation"):
        provider.translate(
            "Hallo",
            source_language="de",
            target_language="en",
        )


def test_provider_error_is_propagated(
    translation_provider,
):
    provider, client = translation_provider

    client.translate_text.side_effect = TimeoutError(
        "Simulated timeout"
    )

    with pytest.raises(TimeoutError):
        provider.translate(
            "Hallo",
            source_language="de",
            target_language="en",
        )

    client.translate_text.assert_called_once()


def test_close_is_idempotent(translation_provider):
    provider, client = translation_provider

    provider.close()
    provider.close()

    client.close.assert_called_once()

    with pytest.raises(RuntimeError, match="closed"):
        provider.translate(
            "Hallo",
            source_language="de",
            target_language="en",
        )

def test_client_configuration_disables_retries(monkeypatch):
    boto3 = pytest.importorskip("boto3")

    client = Mock()
    client_factory = Mock(return_value=client)

    monkeypatch.setattr(boto3, "client", client_factory)

    provider = i_aws.AWSTranslationProvider(
        region="eu-central-1"
    )

    try:
        client_factory.assert_called_once()

        args = client_factory.call_args.args
        kwargs = client_factory.call_args.kwargs

        assert args == ("translate",)
        assert kwargs["region_name"] == "eu-central-1"

        config = kwargs["config"]

        assert config.connect_timeout == 10
        assert config.read_timeout == 20
        assert config.retries["total_max_attempts"] == 1
        assert config.retries["mode"] == "standard"

    finally:
        provider.close()


def test_accumulates_input_characters_across_segments(
    translation_provider,
):
    provider, client = translation_provider

    provider.translate(
        "Hallo",
        source_language="de",
        target_language="en",
    )

    provider.translate(
        "Grüße",
        source_language="de",
        target_language="en",
    )

    assert provider.request_characters == 10
    assert client.translate_text.call_count == 2


def test_accepts_exact_utf8_request_limit(
    translation_provider,
):
    provider, client = translation_provider

    text = "ä" * 5000

    assert len(text.encode("utf-8")) == 10_000

    provider.translate(
        text,
        source_language="de",
        target_language="en",
    )

    assert provider.request_characters == 5000

    client.translate_text.assert_called_once()
