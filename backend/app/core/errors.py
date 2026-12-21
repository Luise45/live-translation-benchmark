"""
Shared error types of the benchmark.

purpose:
- one error class per kind of failure, each with a status for the scoring
  (Benchmark Metrics & Scoring Specification, chapters 8 and 13), a failure
  category for the reliability diagnostics and a retry rule

does not contain:
- provider-specific code (belongs in integrations/)
- scoring (belongs in performance_checks/)
"""

import logging

# ---------------------------------------------------------------------------
# Status values (specification chapter 13). Only FAILED counts as a
# reliability failure; the others are excluded from the reliability rate.
# ---------------------------------------------------------------------------
SUCCESS = "SUCCESS"
FAILED = "FAILED"
UNSUPPORTED = "UNSUPPORTED"
BENCHMARK_ERROR = "BENCHMARK_ERROR"
EVALUATION_ERROR = "EVALUATION_ERROR"


class BenchmarkError(Exception):
    """Base class. Every error carries status, category and a retry rule.

    detail: short technical cause.
    request_started: False = the provider did not start processing (safe to retry),
        True = processing started, None = unknown. Retries are only allowed when it
        is False, so a request is never processed (and billed) twice.
    """

    user_message = "Bei der Benchmark-Ausführung ist ein Fehler aufgetreten."
    status = BENCHMARK_ERROR
    failure_category = "BENCHMARK_ERROR"
    retry_allowed = False

    def __init__(self, detail: str = "", *, request_started: bool | None = None):
        self.detail = " ".join(str(detail or "").split())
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


def log_benchmark_error(
    logger: logging.Logger,
    benchmark_error: BenchmarkError,
) -> None:

    logger.warning(
        "Benchmark error: error_type=%s retry_allowed=%s",
        type(benchmark_error).__name__,
        benchmark_error.retry_allowed,
    )
