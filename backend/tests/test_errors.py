"""Unit and security tests for core/errors.py (classification, status, retry rules)."""

import logging

import pytest

from app.core import errors
from app.core.errors import (
    BENCHMARK_ERROR,
    EVALUATION_ERROR,
    FAILED,
    UNSUPPORTED,
    BenchmarkInfrastructureError,
    EvaluationError,
    InvalidProviderOutputError,
    InvalidProviderRequestError,
    ProviderAccessError,
    ProviderConnectionError,
    ProviderServiceError,
    ProviderTimeoutError,
    RateLimitError,
    UnclassifiedError,
    UnexpectedProviderError,
    UnsupportedCapabilityError,
    classify_error,
    log_benchmark_error,
    retry_delay_s,
    sanitize_detail,
    should_retry,
)

PROVIDER_ERRORS = (
    RateLimitError,
    ProviderTimeoutError,
    ProviderConnectionError,
    ProviderServiceError,
    InvalidProviderOutputError,
    UnexpectedProviderError,
)


# --- error classes ------------------------------------------------------------


@pytest.mark.parametrize(
    ("cls", "status", "category", "retry"),
    [
        (RateLimitError, FAILED, "RATE_LIMIT", True),
        (ProviderTimeoutError, FAILED, "TIMEOUT", True),
        (ProviderConnectionError, FAILED, "CONNECTION_DROP", True),
        (ProviderServiceError, FAILED, "PROVIDER_ERROR", True),
        (InvalidProviderOutputError, FAILED, "INVALID_OUTPUT", False),
        (UnexpectedProviderError, FAILED, "PROVIDER_ERROR", False),
        (UnsupportedCapabilityError, UNSUPPORTED, "UNSUPPORTED", False),
        (ProviderAccessError, BENCHMARK_ERROR, "ACCESS_DENIED", False),
        (InvalidProviderRequestError, BENCHMARK_ERROR, "INVALID_REQUEST", False),
        (BenchmarkInfrastructureError, BENCHMARK_ERROR, "BENCHMARK_ERROR", False),
        (UnclassifiedError, BENCHMARK_ERROR, "UNCLASSIFIED", False),
        (EvaluationError, EVALUATION_ERROR, "EVALUATION_ERROR", False),
    ],
)
def test_class_status_category_and_retry_rule(cls, status, category, retry):
    error = cls("detail")
    assert error.status == status
    assert error.failure_category == category
    assert error.retry_allowed is retry
    assert error.detail == "detail"
    assert error.user_message in str(error)


def test_error_without_detail_has_only_user_message():
    assert str(ProviderTimeoutError()) == ProviderTimeoutError.user_message


def test_only_provider_errors_count_as_reliability_failures():
    for cls in PROVIDER_ERRORS:
        assert cls().status == FAILED
    for cls in (
        ProviderAccessError,
        InvalidProviderRequestError,
        UnsupportedCapabilityError,
        BenchmarkInfrastructureError,
        UnclassifiedError,
        EvaluationError,
    ):
        assert cls().status != FAILED


# --- classification of the errors raised today ------------------------------


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        # timeouts and connections
        (
            TimeoutError("No setupComplete from Gemini within 15 s"),
            ProviderTimeoutError,
        ),
        (
            TimeoutError("Live Interpreter did not finish within the timeout."),
            ProviderTimeoutError,
        ),
        (ConnectionError("Gemini closed the connection"), ProviderConnectionError),
        (ConnectionError("DeepL closed the connection"), ProviderConnectionError),
        (ConnectionRefusedError("refused"), ProviderConnectionError),
        (
            RuntimeError("Connection ended before session.closed"),
            ProviderConnectionError,
        ),
        # HTTP status codes
        (
            RuntimeError("DeepL session request failed: HTTP 403: Forbidden"),
            ProviderAccessError,
        ),
        (RuntimeError("ElevenLabs HTTP 401 (invalid_api_key)"), ProviderAccessError),
        (RuntimeError("ElevenLabs HTTP 429 (too_many_requests)"), RateLimitError),
        (
            RuntimeError("DeepL session request failed: HTTP 456: Quota"),
            RateLimitError,
        ),
        (
            RuntimeError("DeepL session request failed: HTTP 404: Not found"),
            InvalidProviderRequestError,
        ),
        (RuntimeError("ElevenLabs HTTP 503 (unknown)"), ProviderServiceError),
        # provider error events
        (
            RuntimeError("Gemini: {'code': 429, 'status': 'RESOURCE_EXHAUSTED'}"),
            RateLimitError,
        ),
        (RuntimeError("Gemini: {'message': 'something odd'}"), UnexpectedProviderError),
        (RuntimeError("OpenAI: server had an error"), UnexpectedProviderError),
        (RuntimeError("Live Interpreter failed (1007)."), UnexpectedProviderError),
        # missing or invalid output
        (
            RuntimeError("Gemini returned only silence (no translated speech)"),
            InvalidProviderOutputError,
        ),
        (
            RuntimeError("Session finished without translated audio"),
            InvalidProviderOutputError,
        ),
        (
            RuntimeError("Session finished without audible translated audio"),
            InvalidProviderOutputError,
        ),
        (
            RuntimeError("ElevenLabs returned no audio data."),
            InvalidProviderOutputError,
        ),
        (
            RuntimeError("Google TTS returned no WAV data."),
            InvalidProviderOutputError,
        ),
        # our configuration and input
        (ValueError("Set GEMINI_API_KEY in .env"), BenchmarkInfrastructureError),
        (
            RuntimeError("Missing environment variable: DEEPGRAM_API_KEY"),
            BenchmarkInfrastructureError,
        ),
        (
            FileNotFoundError("Audio file not found: x.wav"),
            BenchmarkInfrastructureError,
        ),
        (ValueError("Input recording is empty"), BenchmarkInfrastructureError),
        (
            ValueError("Input must be a 16 kHz, mono, PCM16 WAV file"),
            BenchmarkInfrastructureError,
        ),
        (
            ValueError("Compressed WAV (ULAW) is not supported"),
            BenchmarkInfrastructureError,
        ),
        (
            ValueError("Expected mono PCM16 WAV, got 2 channel(s), 16 bit: x.wav"),
            BenchmarkInfrastructureError,
        ),
        # unsupported
        (ValueError("Unknown language code: 'xyz'"), UnsupportedCapabilityError),
        (
            ValueError("Language not supported by DeepL Voice: 'xx'"),
            UnsupportedCapabilityError,
        ),
        (
            ValueError("Language 'xx' is not supported by eleven_flash_v2_5."),
            UnsupportedCapabilityError,
        ),
    ],
)
def test_classify_today_errors(exc, expected):
    assert type(classify_error(exc)) is expected


def test_sdk_errors_are_classified_by_class_name():
    # SDKs are optional imports, so the classes are matched by name
    ResourceExhausted = type("ResourceExhausted", (Exception,), {})
    DeadlineExceeded = type("DeadlineExceeded", (Exception,), {})
    AuthorizationException = type("AuthorizationException", (Exception,), {})
    WebSocketConnectionClosedException = type(
        "WebSocketConnectionClosedException", (Exception,), {}
    )
    assert isinstance(classify_error(ResourceExhausted("quota")), RateLimitError)
    assert isinstance(classify_error(DeadlineExceeded("x")), ProviderTimeoutError)
    assert isinstance(classify_error(AuthorizationException("x")), ProviderAccessError)
    assert isinstance(
        classify_error(WebSocketConnectionClosedException("x")),
        ProviderConnectionError,
    )


def test_status_code_attribute_is_used():
    error = Exception("server problem")
    error.code = 503
    assert isinstance(classify_error(error), ProviderServiceError)


def test_benchmark_error_is_kept_as_it_is():
    error = RateLimitError("from integration")
    assert classify_error(error) is error


def test_wrapped_sender_error_uses_the_cause():
    try:
        try:
            raise ConnectionError("Gemini closed the connection")
        except ConnectionError as inner:
            raise RuntimeError("Audio sending failed") from inner
    except RuntimeError as outer:
        assert isinstance(classify_error(outer), ProviderConnectionError)


def test_cascade_error_keeps_stage_but_not_provider_text():
    # like app.benchmark.cascade_pipeline.CascadeProcessingError
    class CascadeProcessingError(RuntimeError):
        pass

    try:
        try:
            raise RuntimeError("ElevenLabs HTTP 429 (too_many_requests) text=Hallo")
        except RuntimeError as inner:
            raise CascadeProcessingError(
                "Streaming cascade processing failed: stage=tts "
                "segment_id=1 error_type=RuntimeError."
            ) from inner
    except CascadeProcessingError as outer:
        error = classify_error(outer)
    assert isinstance(error, RateLimitError)  # category from the cause
    assert "stage=tts" in error.detail
    assert "segment_id=1" in error.detail
    assert "text=Hallo" not in error.detail  # provider text is not stored


def test_unknown_cause_of_cascade_error_keeps_stage():
    class CascadeProcessingError(RuntimeError):
        pass

    try:
        try:
            raise ValueError("provider detail")
        except ValueError as inner:
            raise CascadeProcessingError(
                "Streaming cascade processing failed: stage=translation "
                "segment_id=1 error_type=ValueError."
            ) from inner
    except CascadeProcessingError as outer:
        error = classify_error(outer)
    assert isinstance(error, UnclassifiedError)
    assert "stage=translation" in error.detail
    assert "provider detail" not in error.detail


# --- library errors from the review (classes matched by name, SDKs not needed) --


def _error(name, base=Exception, **attributes):
    exc = type(name, (base,), {})("detail")
    for key, value in attributes.items():
        setattr(exc, key, value)
    return exc


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, ProviderAccessError),
        (403, ProviderAccessError),
        (429, RateLimitError),
        (503, ProviderServiceError),
    ],
)
def test_websocket_handshake_status_decides(status, expected):
    # websocket-client raises WebSocketBadStatusException with status_code
    error = classify_error(_error("WebSocketBadStatusException", status_code=status))
    assert type(error) is expected


def test_wrong_key_in_websocket_handshake_is_not_a_provider_failure():
    error = classify_error(_error("WebSocketBadStatusException", status_code=401))
    assert error.status == BENCHMARK_ERROR


def test_requests_connection_error_and_timeout():
    # requests.ConnectionError and requests.Timeout are OSErrors,
    # not the built-in ConnectionError / TimeoutError
    connection = _error("ConnectionError", base=OSError)
    assert not isinstance(connection, ConnectionError)
    assert isinstance(classify_error(connection), ProviderConnectionError)
    assert isinstance(
        classify_error(_error("Timeout", base=OSError)), ProviderTimeoutError
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (500, ProviderServiceError),
        (503, ProviderServiceError),
        (401, ProviderAccessError),
    ],
)
def test_requests_http_error_uses_response_status(status, expected):
    response = type("Response", (), {"status_code": status})()
    error = classify_error(_error("HTTPError", base=OSError, response=response))
    assert type(error) is expected


def test_websockets_connection_closed_error():
    error = classify_error(_error("ConnectionClosedError"))
    assert isinstance(error, ProviderConnectionError)
    assert error.status == FAILED


@pytest.mark.parametrize(
    ("status", "expected"),
    [(500, ProviderServiceError), (503, ProviderServiceError), (429, RateLimitError)],
)
def test_deepl_exception_uses_http_status_code(status, expected):
    error = classify_error(_error("DeepLException", http_status_code=status))
    assert type(error) is expected


def test_wrapped_deepgram_sender_error_uses_the_cause():
    try:
        try:
            raise ConnectionError("connection reset")
        except ConnectionError as inner:
            raise RuntimeError("Audio transmission failed.") from inner
    except RuntimeError as outer:
        assert isinstance(classify_error(outer), ProviderConnectionError)


def _cascade_error(stage, cause):
    class CascadeProcessingError(RuntimeError):
        pass

    try:
        try:
            raise cause
        except Exception as inner:
            error = CascadeProcessingError(
                f"Streaming cascade processing failed: stage={stage} "
                "segment_id=1 error_type=RuntimeError."
            )
            error.stage = stage
            raise error from inner
    except CascadeProcessingError as outer:
        return classify_error(outer)


def test_cascade_rate_limit_after_stt_is_not_retried():
    # a 429 in TTS: STT and translation were already billed
    error = _cascade_error(
        "tts", RuntimeError("ElevenLabs HTTP 429 (too_many_requests)")
    )
    assert isinstance(error, RateLimitError)
    assert error.request_started is None
    assert not should_retry(error, attempt=1, max_attempts=3)


def test_cascade_rate_limit_in_stt_may_be_retried():
    error = _cascade_error("stt", RuntimeError("Deepgram HTTP 429"))
    assert isinstance(error, RateLimitError)
    assert should_retry(error, attempt=1, max_attempts=3)


# --- unknown and internal errors are not provider errors -------------------


@pytest.mark.parametrize(
    "exc",
    [
        KeyError("result"),
        ZeroDivisionError("division by zero"),
        AttributeError("'NoneType' object has no attribute 'x'"),
        RuntimeError("something completely new"),
        ValueError("bad value"),
    ],
)
def test_unknown_errors_are_not_provider_errors(exc):
    error = classify_error(exc)
    assert isinstance(error, UnclassifiedError)
    assert not isinstance(error, PROVIDER_ERRORS)
    assert error.status == BENCHMARK_ERROR
    assert type(exc).__name__ in error.detail


# --- retry rules ---------------------------------------------------------------


def test_no_retry_by_default():
    error = ProviderTimeoutError("x", request_started=False)
    assert not should_retry(error, attempt=1, max_attempts=1)


def test_retry_when_nothing_was_processed():
    error = classify_error(TimeoutError("No setupComplete from Gemini within 15 s"))
    assert error.request_started is False
    assert should_retry(error, attempt=1, max_attempts=3)
    assert should_retry(error, attempt=2, max_attempts=3)
    assert not should_retry(error, attempt=3, max_attempts=3)


def test_no_retry_when_state_is_unknown():
    # timeout during streaming: the provider may already process (and bill) the audio
    error = classify_error(
        TimeoutError("Live Interpreter did not finish within the timeout.")
    )
    assert error.request_started is None
    assert not should_retry(error, attempt=1, max_attempts=3)


def test_no_retry_after_processing_started():
    error = ProviderConnectionError("x", request_started=True)
    assert not should_retry(error, attempt=1, max_attempts=3)


def test_rate_limit_is_retried_because_request_was_rejected():
    error = classify_error(RuntimeError("ElevenLabs HTTP 429 (too_many_requests)"))
    assert error.request_started is False
    assert should_retry(error, attempt=1, max_attempts=2)


@pytest.mark.parametrize(
    "cls",
    [
        ProviderAccessError,
        InvalidProviderRequestError,
        UnsupportedCapabilityError,
        InvalidProviderOutputError,
        UnexpectedProviderError,
        BenchmarkInfrastructureError,
        UnclassifiedError,
        EvaluationError,
    ],
)
def test_never_retried(cls):
    assert not should_retry(cls("x", request_started=False), attempt=1, max_attempts=5)


def test_retry_delay_grows_and_is_capped():
    timeout = ProviderTimeoutError()
    rate = RateLimitError()
    assert retry_delay_s(timeout, 1) == errors.RETRY_BASE_DELAY_S
    assert retry_delay_s(timeout, 2) == 2 * errors.RETRY_BASE_DELAY_S
    assert retry_delay_s(rate, 1) > retry_delay_s(timeout, 1)
    assert retry_delay_s(rate, 20) == errors.RETRY_MAX_DELAY_S


# --- security: no secrets in error texts -------------------------------------


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("wss://api.deepl.com/connect?token=abcDEF123456789", "abcDEF123456789"),
        ("Authorization: DeepL-Auth-Key 1234abcd-5678:fx failed", "1234abcd-5678:fx"),
        ("header Bearer eyJhbGciOiJIUzI1NiJ9.payload", "eyJhbGciOiJIUzI1NiJ9.payload"),
        ('{"api_key": "sk-proj-abcdefghijklmnop"}', "sk-proj-abcdefghijklmnop"),
        ("key AIzaSyA1234567890abcdefghijk used", "AIzaSyA1234567890abcdefghijk"),
        ("key AQ.Ab8RN6abcdefghijklmn rejected", "AQ.Ab8RN6abcdefghijklmn"),
    ],
)
def test_secrets_are_removed_from_details(text, secret):
    cleaned = sanitize_detail(text)
    assert secret not in cleaned
    assert errors.REDACTED in cleaned


def test_values_of_secret_environment_variables_are_removed(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "my-very-secret-value")
    error = classify_error(RuntimeError("Gemini: invalid key my-very-secret-value"))
    assert "my-very-secret-value" not in error.detail
    assert "my-very-secret-value" not in str(error)


def test_harmless_text_is_kept_and_long_text_is_cut():
    assert sanitize_detail("Set GEMINI_API_KEY in .env") == "Set GEMINI_API_KEY in .env"
    long = sanitize_detail("x" * 1000)
    assert len(long) == errors.MAX_DETAIL_LENGTH
    assert long.endswith("...")


def test_log_benchmark_error_works_and_has_no_secret(caplog):
    error = classify_error(RuntimeError("HTTP 403 token=topsecret12345"))
    with caplog.at_level(logging.WARNING):
        log_benchmark_error(logging.getLogger("test"), error)
    assert "ProviderAccessError" in caplog.text
    assert "retry_allowed=False" in caplog.text
    assert "topsecret12345" not in caplog.text
