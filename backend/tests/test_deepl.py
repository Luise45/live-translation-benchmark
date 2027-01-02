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


def test_glossary_is_created_used_and_deleted(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("DEEPL_API_KEY", "test-key")
    events = []

    class FakeClient:
        def __init__(self, api_key, **options):
            pass

        def create_multilingual_glossary(self, name, dictionaries):
            (dictionary,) = dictionaries
            events.append(
                (
                    "create",
                    dictionary.source_lang,
                    dictionary.target_lang,
                    dictionary.entries,
                )
            )
            return "glossary-1"

        def translate_text(self, text, **options):
            events.append(("translate", options["source_lang"], options["glossary"]))
            return SimpleNamespace(text=text)

        def delete_multilingual_glossary(self, glossary):
            events.append(("delete", glossary))

        def close(self):
            events.append(("close",))

    monkeypatch.setattr(i_deepl.deepl, "DeepLClient", FakeClient)
    provider = i_deepl.DeepLTranslationProvider()
    provider.use_glossary(
        {"Abschlagszahlung": "installment payment"},
        source_language="de",
        target_language="EN-US",
    )
    provider.translate(
        "Abschlagszahlung", source_language="DE", target_language="EN-US"
    )
    provider.close()

    assert events == [
        ("create", "de", "en", {"Abschlagszahlung": "installment payment"}),
        ("translate", "DE", "glossary-1"),
        ("delete", "glossary-1"),
        ("close",),
    ]


def test_without_glossary_translation_sends_none(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("DEEPL_API_KEY", "test-key")
    options_seen = []

    class FakeClient:
        def __init__(self, api_key, **options):
            pass

        def translate_text(self, text, **options):
            options_seen.append(options)
            return SimpleNamespace(text=text)

        def close(self):
            pass

    monkeypatch.setattr(i_deepl.deepl, "DeepLClient", FakeClient)
    provider = i_deepl.DeepLTranslationProvider()
    provider.use_glossary({}, source_language="de", target_language="en")
    provider.translate("Hallo", source_language="DE", target_language="EN-US")
    provider.close()

    assert options_seen[0]["glossary"] is None


def test_failed_glossary_deletion_warns_and_still_closes(monkeypatch):
    import pytest

    monkeypatch.setenv("DEEPL_API_KEY", "test-key")
    closed = []

    class FakeClient:
        def __init__(self, api_key, **options):
            pass

        def create_multilingual_glossary(self, name, dictionaries):
            return "glossary-1"

        def delete_multilingual_glossary(self, glossary):
            raise i_deepl.deepl.ConnectionException("no connection")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(i_deepl.deepl, "DeepLClient", FakeClient)
    provider = i_deepl.DeepLTranslationProvider()
    provider.use_glossary({"Tarif": "plan"}, source_language="de", target_language="en")
    with pytest.warns(UserWarning, match="could not be deleted"):
        provider.close()
    assert closed == [True]
