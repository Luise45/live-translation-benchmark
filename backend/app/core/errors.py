"""
Shared error types of the benchmark, and how errors are classified.

purpose:
- one error class per kind of failure, each with a status for the scoring
  (Benchmark Metrics & Scoring Specification, chapters 8 and 13), a failure
  category for the reliability diagnostics and a retry rule
- classify_error(): maps the errors that candidates and integrations raise today
  (ValueError, RuntimeError, TimeoutError, ConnectionError, SDK errors) to these classes
- should_retry() / retry_delay_s(): when a failed run may be repeated

used by:
- benchmark/runner.py (_run_one)

does not contain:
- provider-specific code (belongs in integrations/)
- scoring (belongs in performance_checks/)

Integrations may also raise these classes directly; classify_error() keeps them as they are.
"""

import logging
import os
import re

# ---------------------------------------------------------------------------
# Status values (specification chapter 13). Only FAILED counts as a
# reliability failure; the others are excluded from the reliability rate.
# ---------------------------------------------------------------------------
SUCCESS = "SUCCESS"
FAILED = "FAILED"
UNSUPPORTED = "UNSUPPORTED"
BENCHMARK_ERROR = "BENCHMARK_ERROR"
EVALUATION_ERROR = "EVALUATION_ERROR"

MAX_DETAIL_LENGTH = 300
REDACTED = "***"


class BenchmarkError(Exception):
    """Base class. Every error carries status, category and a retry rule.

    detail: short technical cause, cleaned of secrets (see sanitize_detail).
    request_started: False = the provider did not start processing (safe to retry),
        True = processing started, None = unknown. Retries are only allowed when it
        is False, so a request is never processed (and billed) twice.
    """

    user_message = "Bei der Benchmark-Ausführung ist ein Fehler aufgetreten."
    status = BENCHMARK_ERROR
    failure_category = "BENCHMARK_ERROR"
    retry_allowed = False

    def __init__(self, detail: str = "", *, request_started: bool | None = None):
        self.detail = sanitize_detail(detail)
        self.request_started = request_started
        message = self.user_message
        if self.detail:
            message = f"{message} ({self.detail})"
        super().__init__(message)


# --- provider errors: count as reliability failures (FAILED) ---------------


class RateLimitError(BenchmarkError):
    user_message = "Die Anfrage wurde wegen eines Limits des Providers abgelehnt."
    status = FAILED
    failure_category = "RATE_LIMIT"
    retry_allowed = True

    def __init__(self, detail: str = "", *, request_started: bool | None = False):
        # The provider rejected the request, so it was not processed.
        super().__init__(detail, request_started=request_started)


class ProviderTimeoutError(BenchmarkError):
    user_message = "Die Anfrage an den Provider konnte nicht innerhalb des Zeitlimits abgeschlossen werden."
    status = FAILED
    failure_category = "TIMEOUT"
    retry_allowed = True  # only if request_started is False


class ProviderConnectionError(BenchmarkError):
    user_message = "Die Verbindung zum Provider konnte nicht hergestellt werden oder wurde unterbrochen."
    status = FAILED
    failure_category = "CONNECTION_DROP"
    retry_allowed = True  # only if request_started is False


class ProviderServiceError(BenchmarkError):
    user_message = "Beim Provider ist ein technischer Fehler aufgetreten."
    status = FAILED
    failure_category = "PROVIDER_ERROR"
    retry_allowed = True  # only if request_started is False


class InvalidProviderOutputError(BenchmarkError):
    user_message = "Der Provider hat keine gültige Audioausgabe geliefert."
    status = FAILED
    failure_category = "INVALID_OUTPUT"


class UnexpectedProviderError(BenchmarkError):
    """The provider reported an error that no other class describes."""

    user_message = "Die Anfrage an den Provider ist fehlgeschlagen."
    status = FAILED
    failure_category = "PROVIDER_ERROR"


# --- not a reliability failure ----------------------------------------------


class UnsupportedCapabilityError(BenchmarkError):
    user_message = "Die ausgewählte Pipeline unterstützt die angeforderte Sprachrichtung oder Funktion nicht."
    status = UNSUPPORTED
    failure_category = "UNSUPPORTED"


class ProviderAccessError(BenchmarkError):
    """Missing or rejected key. Specification chapter 8: a wrong benchmark key
    is not a reliability failure, so the status is BENCHMARK_ERROR."""

    user_message = "Der Zugriff auf den Provider wurde abgelehnt."
    status = BENCHMARK_ERROR
    failure_category = "ACCESS_DENIED"


class InvalidProviderRequestError(BenchmarkError):
    """The request we built was rejected as invalid (our side)."""

    user_message = "Die Anfrage an den Provider ist ungültig."
    status = BENCHMARK_ERROR
    failure_category = "INVALID_REQUEST"


class BenchmarkInfrastructureError(BenchmarkError):
    """Our own setup: configuration, input files, runner."""

    user_message = (
        "Die Benchmark-Ausführung wurde durch einen technischen Fehler unterbrochen."
    )
    status = BENCHMARK_ERROR
    failure_category = "BENCHMARK_ERROR"


class UnclassifiedError(BenchmarkError):
    """An error we cannot assign. It is NOT counted as a provider failure;
    the cause has to be checked and a rule added to classify_error()."""

    user_message = "Unbekannter Fehler, Ursache prüfen."
    status = BENCHMARK_ERROR
    failure_category = "UNCLASSIFIED"


class EvaluationError(BenchmarkError):
    user_message = "Die automatische Auswertung konnte nicht abgeschlossen werden."
    status = EVALUATION_ERROR
    failure_category = "EVALUATION_ERROR"


# ---------------------------------------------------------------------------
# Security: error texts are written to results.jsonl and logs, so they must
# not contain keys or tokens.
# ---------------------------------------------------------------------------
_SECRET_PATTERNS = [
    # key=..., token=..., api_key: ... (URLs, query strings, JSON)
    re.compile(
        r"(?i)((?:api[_-]?key|key|token|secret|password|auth)[\"']?\s*[=:]\s*[\"']?)[^\s&\"',;)]+"
    ),
    # Authorization headers: Bearer ..., DeepL-Auth-Key ...
    re.compile(r"(?i)((?:bearer|deepl-auth-key)\s+)[^\s\"',;)]+"),
    # known key formats: OpenAI sk-..., Google AIza... and AQ....
    re.compile(
        r"()\b(?:sk-[A-Za-z0-9_\-]{10,}|AIza[0-9A-Za-z_\-]{20,}|AQ\.[0-9A-Za-z_\-]{10,})"
    ),
]
_SECRET_ENV_NAME = re.compile(r"(?i)(KEY|TOKEN|SECRET|PASSWORD)")


def sanitize_detail(text: str) -> str:
    """Remove secrets from an error text and shorten it."""
    text = " ".join(str(text or "").split())
    # values of secret environment variables, e.g. GEMINI_API_KEY
    for name, value in os.environ.items():
        if value and len(value) >= 8 and _SECRET_ENV_NAME.search(name):
            text = text.replace(value, REDACTED)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(lambda m: m.group(1) + REDACTED, text)
    if len(text) > MAX_DETAIL_LENGTH:
        text = text[: MAX_DETAIL_LENGTH - 3] + "..."
    return text


# ---------------------------------------------------------------------------
# Classification of today's errors. Order matters: more specific rules first.
# Text rules use lower-case parts of the messages in integrations/ and candidates/.
# ---------------------------------------------------------------------------
_HTTP_STATUS = re.compile(r"\bHTTP[ /]?(\d{3})\b")

_SDK_CLASSES: dict[str, type[BenchmarkError]] = {
    # google.api_core.exceptions
    "Unauthenticated": ProviderAccessError,
    "PermissionDenied": ProviderAccessError,
    "Forbidden": ProviderAccessError,
    "ResourceExhausted": RateLimitError,
    "TooManyRequests": RateLimitError,
    "DeadlineExceeded": ProviderTimeoutError,
    "ServiceUnavailable": ProviderServiceError,
    "InternalServerError": ProviderServiceError,
    "BadGateway": ProviderServiceError,
    "GatewayTimeout": ProviderTimeoutError,
    "InvalidArgument": InvalidProviderRequestError,
    "BadRequest": InvalidProviderRequestError,
    # deepl SDK
    "AuthorizationException": ProviderAccessError,
    "QuotaExceededException": RateLimitError,
    "TooManyRequestsException": RateLimitError,
    "ConnectionException": ProviderConnectionError,
    # websocket-client
    "WebSocketTimeoutException": ProviderTimeoutError,
    "WebSocketConnectionClosedException": ProviderConnectionError,
    # websockets (async library)
    "ConnectionClosedError": ProviderConnectionError,
    # requests (ConnectionError is handled by name below)
    "ConnectTimeout": ProviderTimeoutError,
    "ReadTimeout": ProviderTimeoutError,
    "Timeout": ProviderTimeoutError,
}

# (text part, class). Checked in this order.
_TEXT_RULES: list[tuple[str, type[BenchmarkError]]] = [
    # our configuration
    ("missing environment variable", BenchmarkInfrastructureError),
    ("in .env", BenchmarkInfrastructureError),
    ("no project id", BenchmarkInfrastructureError),
    ("audio file not found", BenchmarkInfrastructureError),
    # input that we prepared (our side)
    ("input recording is empty", BenchmarkInfrastructureError),
    ("input must be", BenchmarkInfrastructureError),
    ("only 16-bit", BenchmarkInfrastructureError),
    ("only uncompressed", BenchmarkInfrastructureError),
    ("compressed wav", BenchmarkInfrastructureError),
    ("input and output paths", BenchmarkInfrastructureError),
    ("expected mono", BenchmarkInfrastructureError),  # c_mock: wrong test file
    # unsupported language or function
    ("unknown language code", UnsupportedCapabilityError),
    ("language not supported", UnsupportedCapabilityError),
    ("unsupported tts language", UnsupportedCapabilityError),
    ("is not supported by", UnsupportedCapabilityError),
    ("is not supported", UnsupportedCapabilityError),
    # provider limits and access (also inside provider error events)
    ("resource_exhausted", RateLimitError),
    ("rate limit", RateLimitError),
    ("too many requests", RateLimitError),
    ("quota", RateLimitError),
    ("permission_denied", ProviderAccessError),
    ("unauthenticated", ProviderAccessError),
    ("invalid api key", ProviderAccessError),
    # missing or invalid output
    ("only silence", InvalidProviderOutputError),
    ("without translated audio", InvalidProviderOutputError),
    ("without audible", InvalidProviderOutputError),
    ("returned no audio", InvalidProviderOutputError),
    ("returned no wav", InvalidProviderOutputError),
    ("unexpected audio format", InvalidProviderOutputError),
    ("different sample rates", InvalidProviderOutputError),
    ("incomplete pcm16", InvalidProviderOutputError),
    ("did not provide session metadata", InvalidProviderOutputError),
    # setup did not finish: nothing was processed yet
    ("no setupcomplete", ProviderTimeoutError),
    ("did not finish within", ProviderTimeoutError),
    ("closed the connection", ProviderConnectionError),
    ("connection ended", ProviderConnectionError),
]

# Provider error events that no rule above matched ("Gemini: {...}").
_PROVIDER_PREFIXES = (
    "gemini:",
    "deepl:",
    "openai:",
    "live interpreter failed",
    "elevenlabs http",
    "deepl session request failed",
)

# Errors before the provider received any audio: retry cannot cause double processing.
_NOT_STARTED_TEXT = (
    "no setupcomplete",
    "session request failed",
)


def _class_for_http_status(code: int) -> type[BenchmarkError] | None:
    if code in (401, 403):
        return ProviderAccessError
    if code in (429, 456):  # 456 = DeepL quota exceeded
        return RateLimitError
    if code in (408, 504):
        return ProviderTimeoutError
    if 400 <= code < 500:
        return InvalidProviderRequestError
    if 500 <= code < 600:
        return ProviderServiceError
    return None


def _http_status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)  # requests.HTTPError, websockets
    candidates = [
        getattr(exc, attribute, None)
        for attribute in ("status_code", "http_status_code", "code", "status")
    ]
    candidates.append(getattr(response, "status_code", None))
    for value in candidates:
        if isinstance(value, int) and 100 <= value < 600:
            return value
    match = _HTTP_STATUS.search(str(exc))
    return int(match.group(1)) if match else None


def classify_error(exc: BaseException) -> BenchmarkError:
    """Map any exception to a BenchmarkError subclass.

    Unknown errors become UnclassifiedError, never a provider error.
    """
    if isinstance(exc, BenchmarkError):
        return exc

    # wrapped errors: "Audio sending failed" (from sender thread), cascade stage errors
    cause = exc.__cause__
    if cause is not None and (
        "audio sending failed" in str(exc).lower()
        or "audio transmission failed" in str(exc).lower()  # Deepgram
        or type(exc).__name__ == "CascadeProcessingError"
    ):
        inner = classify_error(cause)
        if type(exc).__name__ == "CascadeProcessingError":
            if getattr(exc, "stage", None) != "stt":
                # STT (and maybe translation) already ran and were billed, so a
                # retry would pay for them twice: the state counts as unknown.
                inner.request_started = None
            # Keep only stage, segment and error type. The provider message may
            # contain request data and stays out of the results (cascade rule).
            inner.detail = sanitize_detail(f"{type(exc).__name__}: {exc}")
        return inner

    detail = f"{type(exc).__name__}: {exc}"
    text = str(exc).lower()
    # False = the provider surely did not start processing; None = unknown
    request_started = False if any(t in text for t in _NOT_STARTED_TEXT) else None

    def make(cls: type[BenchmarkError]) -> BenchmarkError:
        if cls is RateLimitError:
            return cls(detail)  # rejected = not processed
        return cls(detail, request_started=request_started)

    # 1. typed SDK and library errors (by class name, SDKs are optional imports)
    for klass in type(exc).__mro__:
        if klass.__name__ in _SDK_CLASSES:
            return make(_SDK_CLASSES[klass.__name__])

    # 2. HTTP status codes
    code = _http_status(exc)
    if code is not None:
        cls = _class_for_http_status(code)
        if cls is not None:
            return make(cls)

    # 3. known messages
    for part, cls in _TEXT_RULES:
        if part in text:
            return make(cls)

    # 4. built-in exception types
    if isinstance(exc, FileNotFoundError):
        return make(BenchmarkInfrastructureError)
    if isinstance(exc, TimeoutError):
        return make(ProviderTimeoutError)
    if isinstance(exc, ConnectionRefusedError):
        return ProviderConnectionError(detail, request_started=False)
    if isinstance(exc, ConnectionError) or any(
        klass.__name__ == "ConnectionError" for klass in type(exc).__mro__
    ):  # also requests.ConnectionError, which is an OSError
        return make(ProviderConnectionError)

    # 5. provider reported an error we do not know
    if text.startswith(_PROVIDER_PREFIXES):
        return make(UnexpectedProviderError)

    # 6. everything else: not a provider error
    return UnclassifiedError(detail)


# ---------------------------------------------------------------------------
# Retry rules
# ---------------------------------------------------------------------------
RETRY_BASE_DELAY_S = 2.0
RETRY_MAX_DELAY_S = 30.0


def should_retry(error: BenchmarkError, attempt: int, max_attempts: int) -> bool:
    """True if the failed attempt may be repeated.

    - the error class allows retries (rate limit, timeout, connection, service error)
    - the provider did not start processing (request_started is False), so the
      request is not processed or billed twice; unknown state -> no retry
    - the attempt limit is not reached (max_attempts = 1 means no retries)
    """
    return (
        error.retry_allowed
        and error.request_started is False
        and attempt < max_attempts
    )


def retry_delay_s(error: BenchmarkError, attempt: int) -> float:
    """Wait time before the next attempt; rate limits wait longer (exponential backoff)."""
    base = RETRY_BASE_DELAY_S * (2 if isinstance(error, RateLimitError) else 1)
    return min(RETRY_MAX_DELAY_S, base * 2 ** (attempt - 1))


def log_benchmark_error(
    logger: logging.Logger,
    benchmark_error: BenchmarkError,
) -> None:
    """Log status, category and retry rule; detail is already free of secrets."""
    logger.warning(
        "Benchmark error: error_type=%s status=%s category=%s retry_allowed=%s "
        "request_started=%s detail=%s",
        type(benchmark_error).__name__,
        benchmark_error.status,
        benchmark_error.failure_category,
        benchmark_error.retry_allowed,
        benchmark_error.request_started,
        benchmark_error.detail,
    )
