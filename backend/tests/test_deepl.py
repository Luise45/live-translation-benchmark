
from app.integrations import i_deepl


def test_deepl_translation(monkeypatch):
    """Checks that DeepL receives the configured target language."""

    monkeypatch.setenv("DEEPL_API_KEY", "test-key")

    class FakeDeepLClient:
        def __init__(self, api_key, **kwargs):
            assert api_key == "test-key"

        def close(self):
            pass

        def translate_text(self, text, source_lang, target_lang):
            source_language, target_language = source_lang, target_lang
            assert text == "Guten Tag"
            assert source_language == "DE"
            assert target_language == "EN-US"

            class Result:
                text = "Hello"

            return Result()

    monkeypatch.setattr(
        i_deepl.deepl,
        "DeepLClient",
        FakeDeepLClient,
    )

    result = i_deepl.translate_text(
        "Guten Tag",
        target_lang="EN-US",
    )

    assert result == "Hello"


def test_streaming_reuses_client_and_isolates_runs(monkeypatch):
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
    first = i_deepl.DeepLTranslator()
    assert len(clients) == 1  # Constructed before the first segment.
    assert first.translate("one", source_language="DE", target_language="EN-US") == "translated one"
    assert first.translate("two", source_language="DE", target_language="EN-US") == "translated two"
    assert len(clients) == 1
    first.close()
    assert clients[0].closed

    second = i_deepl.DeepLTranslator()
    second.translate("three", source_language="DE", target_language="EN-US")
    assert len(clients) == 2
    second.close()


def test_standalone_translation_closes_client_on_failure(monkeypatch):
    import pytest
    from types import SimpleNamespace

    monkeypatch.setenv("DEEPL_API_KEY", "test-key")
    closed = []

    def fail(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(i_deepl.deepl, "DeepLClient", lambda *args, **kwargs:
        SimpleNamespace(translate_text=fail, close=lambda: closed.append(True)))
    with pytest.raises(RuntimeError, match="simulated failure"):
        i_deepl.translate_text("text")
    assert closed == [True]


def test_deepl_provider_forwards_parameters(monkeypatch):
    """The provider forwards text and explicit language parameters."""
    from types import SimpleNamespace
    monkeypatch.setenv("DEEPL_API_KEY", "test-placeholder")
    monkeypatch.setattr(i_deepl.deepl, "DeepLClient", lambda *a, **k: SimpleNamespace(close=lambda: None))

    calls = []

    def fake_translate_text(self, text, *, source_language, target_language):
        calls.append((text, source_language, target_language))
        return "Bonjour"

    monkeypatch.setattr(
        i_deepl.DeepLTranslator,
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
    import pytest
    from types import SimpleNamespace

    monkeypatch.setenv("DEEPL_API_KEY", "test-placeholder")
    closed = []
    monkeypatch.setattr(i_deepl.deepl, "DeepLClient", lambda *a, **k: SimpleNamespace(
        translate_text=lambda *a, **k: SimpleNamespace(text="translated"),
        close=lambda: closed.append(True),
    ))
    with pytest.raises(ValueError, match="test failure"):
        with i_deepl.DeepLTranslator() as translator:
            translator.translate("text", source_language="RU", target_language="DE")
            raise ValueError("test failure")
    translator.close()  # Closing twice is safe.
    assert closed == [True]


def test_provider_requires_explicit_language_direction(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv("DEEPL_API_KEY", "test-placeholder")
    monkeypatch.setattr(i_deepl.deepl, "DeepLClient", lambda *a, **k: SimpleNamespace(close=lambda: None))
    import pytest

    with pytest.raises(TypeError):
        i_deepl.DeepLTranslationProvider().translate("text")


def test_warm_up_is_explicit_and_uses_usage_request(monkeypatch):
    import pytest
    from types import SimpleNamespace

    monkeypatch.setenv("DEEPL_API_KEY", "test-placeholder")
    calls = []
    monkeypatch.setattr(i_deepl.deepl, "DeepLClient", lambda *a, **k: SimpleNamespace(
        get_usage=lambda: calls.append("usage"), close=lambda: calls.append("close"),
    ))
    with i_deepl.DeepLTranslator() as provider:
        assert calls == []
        provider.warm_up()
        assert calls == ["usage"]
    assert calls == ["usage", "close"]
    with pytest.raises(RuntimeError, match="closed"):
        provider.warm_up()
