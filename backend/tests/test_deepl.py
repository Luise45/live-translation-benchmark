from app.integrations import i_deepl


def test_provider_reuses_client_and_isolates_runs(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("DEEPL_API_KEY", "test-key")
    clients = []

    class FakeClient:
        def __init__(self, api_key, **options):
            assert options == {"timeout_s": 10, "max_retries": 0}
            self.closed = False
            clients.append(self)

        def translate_text(self, text, **languages):
            assert not self.closed
            return SimpleNamespace(text="translated " + text)

        def close(self):
            self.closed = True

    monkeypatch.setattr(i_deepl.deepl, "DeepLClient", FakeClient)
    first = i_deepl.DeepLTranslationProvider()
    assert len(clients) == 1  # Constructed before the first segment.
    assert (
        first.translate("one", source_language="DE", target_language="EN-US")
        == "translated one"
    )
    assert (
        first.translate("two", source_language="DE", target_language="EN-US")
        == "translated two"
    )
    assert len(clients) == 1
    first.close()
    assert clients[0].closed

    second = i_deepl.DeepLTranslationProvider()
    second.translate("three", source_language="DE", target_language="EN-US")
    assert len(clients) == 2
    second.close()


def test_deepl_provider_forwards_parameters(monkeypatch):
    """The provider forwards text and explicit language parameters."""
    from types import SimpleNamespace

    monkeypatch.setenv("DEEPL_API_KEY", "test-placeholder")
    monkeypatch.setattr(
        i_deepl.deepl,
        "DeepLClient",
        lambda *a, **k: SimpleNamespace(close=lambda: None),
    )

    calls = []

    def fake_translate_text(self, text, *, source_language, target_language):
        calls.append((text, source_language, target_language))
        return "Bonjour"

    monkeypatch.setattr(
        i_deepl.DeepLTranslationProvider,
        "translate",
        fake_translate_text,
    )

    provider = i_deepl.DeepLTranslationProvider()

    result = provider.translate(
        "Guten Tag",
        source_language="DE",
        target_language="FR",
    )

    assert provider.name == "deepl"
    assert result == "Bonjour"
    assert calls == [("Guten Tag", "DE", "FR")]


def test_context_manager_closes_client_without_suppressing_error(monkeypatch):
    from types import SimpleNamespace

    import pytest

    monkeypatch.setenv("DEEPL_API_KEY", "test-placeholder")
    closed = []
    monkeypatch.setattr(
        i_deepl.deepl,
        "DeepLClient",
        lambda *a, **k: SimpleNamespace(
            translate_text=lambda *a, **k: SimpleNamespace(text="translated"),
            close=lambda: closed.append(True),
        ),
    )
    with pytest.raises(ValueError, match="test failure"):
        with i_deepl.DeepLTranslationProvider() as translator:
            translator.translate("text", source_language="RU", target_language="DE")
            raise ValueError("test failure")
    translator.close()  # Closing twice is safe.
    assert closed == [True]


def test_provider_requires_explicit_language_direction(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("DEEPL_API_KEY", "test-placeholder")
    monkeypatch.setattr(
        i_deepl.deepl,
        "DeepLClient",
        lambda *a, **k: SimpleNamespace(close=lambda: None),
    )
    import pytest

    with pytest.raises(TypeError):
        i_deepl.DeepLTranslationProvider().translate("text")


def test_warm_up_is_explicit_and_uses_usage_request(monkeypatch):
    from types import SimpleNamespace

    import pytest

    monkeypatch.setenv("DEEPL_API_KEY", "test-placeholder")
    calls = []
    monkeypatch.setattr(
        i_deepl.deepl,
        "DeepLClient",
        lambda *a, **k: SimpleNamespace(
            get_usage=lambda: calls.append("usage"),
            close=lambda: calls.append("close"),
        ),
    )
    with i_deepl.DeepLTranslationProvider() as provider:
        assert calls == []
        provider.warm_up()
        assert calls == ["usage"]
    assert calls == ["usage", "close"]
    with pytest.raises(RuntimeError, match="closed"):
        provider.warm_up()


def test_warm_up_does_not_fail_when_the_key_may_not_read_usage(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("DEEPL_API_KEY", "test-placeholder")

    def forbidden():
        raise i_deepl.deepl.AuthorizationException("Forbidden")

    monkeypatch.setattr(
        i_deepl.deepl,
        "DeepLClient",
        lambda *a, **k: SimpleNamespace(get_usage=forbidden, close=lambda: None),
    )
    with i_deepl.DeepLTranslationProvider() as provider:
        provider.warm_up()


def test_warm_up_still_reports_other_errors(monkeypatch):
    from types import SimpleNamespace

    import pytest

    monkeypatch.setenv("DEEPL_API_KEY", "test-placeholder")

    def unavailable():
        raise i_deepl.deepl.ConnectionException("no connection")

    monkeypatch.setattr(
        i_deepl.deepl,
        "DeepLClient",
        lambda *a, **k: SimpleNamespace(get_usage=unavailable, close=lambda: None),
    )
    with i_deepl.DeepLTranslationProvider() as provider:
        with pytest.raises(i_deepl.deepl.ConnectionException):
            provider.warm_up()
