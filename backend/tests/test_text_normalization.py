"""Tests for app/benchmark/text_normalization.py."""

import pytest

from app.benchmark.text_normalization import normalize, number_word_method

# Case, accents, currency, amounts, separators


@pytest.mark.parametrize(
    "text, language, expected",
    [
        ("24,90 €", "de", "2490 eur"),
        ("Die Rechnung über 24.90 EUR", "de", "die rechnung uber 2490 eur"),
        ("die Rechnung über 24 Euro 90", "de", "die rechnung uber 2490 eur"),
        ("dos cargos de 189,50 euros", "es", "dos cargos de 18950 eur"),
        ("IBAN DE00 4826 1937 0562 8419 73", "de", "iban de00482619370562841973"),
        ("die Nummer ist 5, 8, 3, 1, 7, 4", "de", "die nummer ist 583174"),
        ("Vertrag 583174, 12 Monate", "de", "vertrag 583174, 12 monate"),
        ("25 €", "de", "2500 eur"),
        ("25,00 €", "de", "2500 eur"),
        ("189,5 €", "de", "18950 eur"),
        ("€24.90", "en", "2490 eur"),
        ("1.000 €", "de", "100000 eur"),
        ("€1,000.50", "en", "100050 eur"),
        ("1 000,50 €", "fr", "100050 eur"),
        # two digits before a unit word are no spoken cents
        ("25 Euro 12 Monate", "de", "2500 eur 12 monate"),
        ("25 euros and 12 months", "en", "2500 eur and 12 months"),
        ("25 евро 12 месяцев", "ru", "2500 eur 12 месяцев"),
        ("25 Euro 12 Tage", "de", "2500 eur 12 tage"),
        ("25 euros 12 meses", "es", "2500 eur 12 meses"),
        # words that only start like a unit keep the spoken cents
        ("24 Euro 90 tagsüber", "de", "2490 eur tagsuber"),
        ("24 Euro 90 Jahresbeitrag", "de", "2490 eur jahresbeitrag"),
        ("25 euros 50 messages", "en", "2550 eur messages"),
        ("25 avro 50 mesaj", "tr", "2550 eur mesaj"),
        ("25 euros 50 diarios", "es", "2550 eur diarios"),
        ("583-174", "de", "583174"),
        ("el Número de contrato", "es", "el numero de contrato"),
        ("  zwei   Leerzeichen ", "de", "zwei leerzeichen"),
        ("إجابة", "ar", "اجابه"),  # Arabic letter variants unified
    ],
)
def test_basic_normalisation(text, language, expected):
    assert normalize(text, language) == expected


# Number words with text2num (de, en, es, fr)


@pytest.mark.parametrize(
    "text, language, expected",
    [
        ("fünf, acht, drei, eins, sieben, vier", "de", "583174"),
        ("vierundzwanzig Euro neunzig", "de", "2490 eur"),
        ("ciento ochenta y nueve euros con cincuenta", "es", "18950 eur"),
        ("veinte GB", "es", "20 gb"),
    ],
)
def test_text2num_number_words(text, language, expected):
    assert normalize(text, language) == expected


# Dates


@pytest.mark.parametrize(
    "text, language",
    [
        ("1.11.2025", "de"),
        ("ersten November zweitausendfünfundzwanzig", "de"),
        ("1 de noviembre de 2025", "es"),
        ("primero de noviembre de dos mil veinticinco", "es"),
        ("November 1st, 2025", "en"),
        ("the first of November 2025", "en"),
        ("1er novembre 2025", "fr"),
        ("1. novembrist 2025", "et"),
        ("1 Kasım 2025", "tr"),
        ("1 ноября 2025 года", "ru"),
        ("١ نوفمبر ٢٠٢٥", "ar"),
        ("1 تشرين الثاني 2025", "ar"),
        ("১ নভেম্বর ২০২৫", "bn"),
    ],
)
def test_dates_in_all_languages(text, language):
    assert "d1101y2025" in normalize(text, language)


@pytest.mark.parametrize(
    "text, language, expected",
    [
        ("1. November", "de", "d1101"),  # no year: day and month only
        ("11/01/2025", "en", "d0111y2025"),  # always day first, so 11 January
        ("1 decision", "en", "1 decision"),  # "dec" inside a word is no month
        ("24.90.", "de", "2490."),  # month 90 does not exist, stays a number
    ],
)
def test_date_rules(text, language, expected):
    assert normalize(text, language) == expected


# Number words with num2words (ar, bn, ru, tr)


@pytest.mark.parametrize(
    "text, language, expected",
    [
        ("beş, sekiz, üç, bir, yedi, dört", "tr", "583174"),
        ("yüz seksen dokuz avro elli", "tr", "18950 eur"),
        ("bir kasım iki bin yirmi beş", "tr", "d1101y2025"),
        ("ikibinyirmibeş", "tr", "2025"),
        ("сто восемьдесят девять евро пятьдесят", "ru", "18950 eur"),
        ("по ста восьмидесяти девяти евро", "ru", "по 18900 eur"),
        ("пять, восемь, три, один, семь, четыре", "ru", "583174"),
        ("مائة وتسعة وثمانون يورو", "ar", "18900 eur"),
        ("ألفين وخمسة وعشرين", "ar", "2025"),
        ("خمسة، ثمانية، ثلاثة", "ar", "583"),
        ("একশো উননব্বই ইউরো", "bn", "18900 eur"),
        ("দুই হাজার পঁচিশ", "bn", "2025"),
    ],
)
def test_num2words_number_words(text, language, expected):
    assert normalize(text, language) == expected


@pytest.mark.parametrize(
    "text, language, expected",
    [
        ("bir sorum var", "tr", "bir sorum var"),  # "bir" is also the article "a"
        ("один вопрос", "ru", "один вопрос"),
        ("beş sekiz", "tr", "58"),  # digits read one by one: 5 and 8, not 13
        ("kolm, viis", "et", "kolm, viis"),  # Estonian: digits only
    ],
)
def test_number_word_limits(text, language, expected):
    assert normalize(text, language) == expected


@pytest.mark.parametrize(
    "language, method", [("de", "text2num"), ("tr", "num2words"), ("et", None)]
)
def test_number_word_method(language, method):
    assert number_word_method(language) == method
