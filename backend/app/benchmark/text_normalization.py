"""
Text normalisation for comparing reference values with translated text.

purpose: bring numbers, number words, dates, currencies and letter variants
into one form, so that "24,90 €" and "vierundzwanzig Euro neunzig" compare
equal. Content checks need this because candidates write the same fact in
many forms (digits or words, different separators, date formats).

used by:
- performance_checks/content.py
"""

import re
import unicodedata

from babel.dates import get_month_names
from num2words import num2words
from text_to_num import alpha2digit

# Languages written in Latin script; accents are removed only for these.
LATIN_SCRIPT_LANGUAGES = {"de", "en", "es", "et", "fr", "tr"}

# Languages whose number words are read with a lexicon built from num2words,
# because text2num does not support them; et is not available in num2words.
NUM2WORDS_LANGUAGES = {"ar", "bn", "ru", "tr"}

# Languages for which number words are converted to digits (library text2num).
NUMBER_WORD_LANGUAGES = {"de", "en", "es", "fr"}

# Currency words in the client languages, normalised to "eur".
CURRENCY_PATTERN = re.compile(r"(?<!\w)(?:euros?|eurot?|eur|avro|евро|يورو|ইউরো)(?!\w)")

# Euro part of an amount: plain digits or groups of three with a thousands
# separator ("1.000", "1 000", "1'000").
EUROS = r"\d{1,3}(?:[.,'\u066c]\d{3}|[ \u00a0\u202f]\d{3})+(?!\d)|\d+"

# Words for time spans and quantities after an amount. Two digits followed by
# one of them are no spoken cents: "25 euros and 12 months" is 25 euros.
# Long stems take any ending ("monate", "minuten"). Short stems are listed
# with their forms, so other words are no units ("tagsuber", "messages",
# "jahresbeitrag", "часто").
UNIT_WORDS = (
    r"(?:monat|woche|minut|stund|prozent|month|week|percent|semana|semaine|heure"
    r"|aasta|nadal|protsent|hafta|dakika|месяц|недел|минут"
    r"|شهر|اشهر|شهور|سنه|سنوات|يوم|ايام|اسبوع|دقيقه|ساعه|মাস|বছর|সপ্তাহ|দিন|মিনিট|ঘণ্টা)\w*"
    r"|(?:tag|tage|tagen|jahr|jahre|jahren|day|days|year|years|hour|hours"
    r"|mes|meses|dia|dias|ano|anos|hora|horas|mois|an|ans|annee|annees|jour|jours"
    r"|kuu|kuud|kuuks|paev|paeva|paevad|tund|tundi|ay|yil|yıl|gun|saat"
    r"|год|года|лет|день|дня|дней|час|часа|часов|gb)(?!\w)"
)

# Amounts in all written and spoken forms, converted to cents ("2500 eur"),
# so "25 €", "25,00 €" and "25 Euro 00" compare equal:
# - "<euros>[,<cents>] eur [<spoken cents>]": "24,90 eur", "24 eur con 90"
# - "eur <euros>[,<cents>]": "eur 24.90" (English "€24.90")
# Spoken cents are not read before a unit word ("25 eur 12 monate", see UNIT_WORDS).
AMOUNT_PATTERN = re.compile(
    r"(?<![\d.,])(?P<euros>" + EUROS + r")(?:[.,\u066b](?P<cents>\d{1,2}))?\s*eur(?!\w)"
    r"(?:\s+(?:(?:con|und|and|et|ja|ve)\s+)?(?P<spoken>\d{2})(?![\d.,]?\d)(?!\s+(?:"
    + UNIT_WORDS
    + r")))?"
    r"|(?<!\w)eur\s*(?P<euros2>"
    + EUROS
    + r")(?:[.,\u066b](?P<cents2>\d{1,2}))?(?![\d])"
)

# Separators inside one number without spaces: "583-174", "12.5", "1.000".
INNER_SEPARATOR_PATTERN = re.compile(r"(?<=\d)[.,'\-\u066b\u066c](?=\d)")

# Single digits read one by one: "5 8 3", "5, 8, 3", "5-8-3".
# Separate numbers stay apart: "583174, 12" is not joined.
SINGLE_DIGITS_PATTERN = re.compile(
    r"(?<![\d.,])\d(?:(?:\s*[,\-]\s*|\s+)\d(?!\d))+(?![.,]?\d)"
)

# IBAN written in groups: "de00 4826 1937 0562 8419 73".
IBAN_GROUPS_PATTERN = re.compile(
    r"(?<![a-z0-9])[a-z]{2}\d{2}(?:[ \-]?[a-z0-9]{4}){2,7}(?:[ \-]?[a-z0-9]{1,3})?(?![a-z0-9])"
)


# All client languages plus German; month names come from Babel (CLDR data).
# Arabic also gets the Levantine month names (e.g. "تشرين الثاني" for November).
MONTH_NAME_LOCALES = {
    "ar": ["ar", "ar_SY"],
    "bn": ["bn"],
    "de": ["de"],
    "en": ["en"],
    "es": ["es"],
    "et": ["et"],
    "fr": ["fr"],
    "ru": ["ru"],
    "tr": ["tr"],
}

# Ordinal or case endings directly after the day: "1.", "1º", "1er", "1st", "1-го".
DAY_SUFFIX = r"(?:\.|º|ª|er|re|st|nd|rd|th|-?го|-?е|-?ого)?"

# Words allowed between day and month: "1 de noviembre", "1st of November".
DAY_MONTH_LINK = r"(?:\s*(?:de|of|the|من)\s+|\s*)"

# Numeric dates, always read as day.month.year; the US form month/day/year
# would make "01.11.2025" ambiguous.
NUMERIC_DATE_PATTERN = re.compile(r"(?<![\d.,])(\d{1,2})[./](\d{1,2})[./](\d{4})(?!\d)")
NUMERIC_DATE_NO_YEAR_PATTERN = re.compile(r"(?<![\d.,])(\d{1,2})\.(\d{1,2})\.(?!\d)")


# Arabic letter variants that are written interchangeably.
ARABIC_LETTER_MAP = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "\u0640": None}
)

# Arabic short vowel marks (tashkeel), usually left out in writing.
ARABIC_DIACRITICS_PATTERN = re.compile(r"[\u064b-\u0652]")


# Languages whose month names take case endings ("novembril", "kasımda").
INFLECTED_MONTH_LANGUAGES = {"et", "tr"}


# Russian number words change with case and gender ("ста восьмидесяти").
RUSSIAN_CASES = (
    "nominative",
    "genitive",
    "dative",
    "accusative",
    "instrumental",
    "prepositional",
)
RUSSIAN_GENDERS = ("m", "f", "n")

# Word joining number words that is dropped between them ("مائة و تسعة").
NUMBER_CONJUNCTIONS = {"ar": {"و"}}

# Languages that say units before tens ("تسعة و ثمانون" = 9 and 80 = 89).
UNITS_BEFORE_TENS_LANGUAGES = {"ar"}

# Characters that separate words for the number word reader (incl. Arabic comma).
WORD_SPLIT_PATTERN = re.compile(r"([\s,;:!?()\"«»“”„.\-،؛]+)")


def _strip_accents(text: str) -> str:
    """Remove accents from Latin letters, e.g. "café" -> "cafe"."""
    decomposed = unicodedata.normalize("NFKD", text)
    return unicodedata.normalize(
        "NFC", "".join(c for c in decomposed if not unicodedata.combining(c))
    )


def _normalize_letters(text: str, language: str) -> str:
    """Case, accents and letter variants; shared by text, month names and number words."""
    text = text.casefold()
    if language in LATIN_SCRIPT_LANGUAGES:
        text = _strip_accents(text)
    if language == "ar":
        text = ARABIC_DIACRITICS_PATTERN.sub("", text).translate(ARABIC_LETTER_MAP)
    return text


def _to_ascii_digits(text: str) -> str:
    """Replace digits of other scripts with 0-9, e.g. Arabic "٢٠٢٥" -> "2025"."""
    return "".join(
        str(unicodedata.decimal(c)) if c.isdecimal() and not c.isascii() else c
        for c in text
    )


def _normalize_month_name(name: str, language: str) -> str:
    return _normalize_letters(name, language).rstrip(".")


def _month_names(language: str) -> dict[str, int]:
    """Map every month name and abbreviation of a language to its number."""
    names = {}
    for locale in MONTH_NAME_LOCALES.get(language, []):
        for width in ("wide", "abbreviated"):
            for context in ("format", "stand-alone"):
                for number, name in get_month_names(
                    width, context=context, locale=locale
                ).items():
                    names[_normalize_month_name(name, language)] = number
    return names


MONTH_NAMES = {language: _month_names(language) for language in MONTH_NAME_LOCALES}


def _month_alternation(language: str) -> str:
    """Regex alternation of all month names, longest first.

    Names must end at a word boundary ("dec" must not match "decision"),
    except in INFLECTED_MONTH_LANGUAGES, where an ending may follow.
    """
    names = sorted(MONTH_NAMES[language], key=len, reverse=True)
    ending = r"\w*" if language in INFLECTED_MONTH_LANGUAGES else r"(?!\w)"
    return "|".join(re.escape(name) + ending for name in names)


def _month_number(matched: str, language: str) -> int:
    """Month number for a matched name, also with an inflection ending."""
    name = max((n for n in MONTH_NAMES[language] if matched.startswith(n)), key=len)
    return MONTH_NAMES[language][name]


# "1 de noviembre de 2025", "1. November 2025", "1 ноября 2025 года", "1 kasım".
DAY_MONTH_PATTERNS = {
    language: re.compile(
        rf"(?<!\d)(\d{{1,2}}){DAY_SUFFIX}{DAY_MONTH_LINK}(?P<month>{_month_alternation(language)})\.?"
        r"(?:\s*,?\s*(?:(?:de|del|of)\s+)?(\d{4})(?!\d))?"
    )
    for language in MONTH_NAMES
}

# English month first: "November 1, 2025", "November 1st".
MONTH_DAY_PATTERN_EN = re.compile(
    rf"(?P<month>{_month_alternation('en')})\.?\s+(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?(?!\d)"
    r"(?:\s*,?\s*(\d{4})(?!\d))?"
)

# A day word directly before or after a month name ("ersten november",
# "uno de noviembre", "november first"). Only used for NUMBER_WORD_LANGUAGES.
DAY_WORD_PATTERNS = {
    language: re.compile(
        rf"(?<!\w)([^\W\d_]+)(?={DAY_MONTH_LINK}(?:{_month_alternation(language)}))"
    )
    for language in NUMBER_WORD_LANGUAGES
}
MONTH_DAY_WORD_PATTERN_EN = re.compile(
    rf"((?:{_month_alternation('en')})\s+(?:the\s+)?)([^\W\d_]+)"
)


def _date_token(day: int, month: int, year: str | None) -> str:
    """Canonical date form: "d<MMDD>" plus "y<YYYY>" if a year is given.

    A reference without year ("d1101") also matches a text with year
    ("d1101y2025"); a reference with year needs the year in the text.
    """
    return f" d{month:02d}{day:02d}" + (f"y{year}" if year else "") + " "


def _replace_date(match: re.Match, day: str, month: int, year: str | None) -> str:
    day_number = int(day)
    if not (1 <= day_number <= 31 and 1 <= month <= 12):
        return match.group(0)
    return _date_token(day_number, month, year)


def _convert_day_word(word: str, language: str) -> str:
    """Convert a single day word, also "first" / "uno" (below the text2num threshold)."""
    return alpha2digit(word, language, threshold=0)


def _normalize_dates(text: str, language: str) -> str:
    """Turn dates into the canonical form of _date_token."""
    if language in DAY_WORD_PATTERNS:
        text = DAY_WORD_PATTERNS[language].sub(
            lambda m: _convert_day_word(m.group(1), language), text
        )
    if language == "en":
        text = MONTH_DAY_WORD_PATTERN_EN.sub(
            lambda m: m.group(1) + _convert_day_word(m.group(2), "en"), text
        )
    text = NUMERIC_DATE_PATTERN.sub(
        lambda m: _replace_date(m, m.group(1), int(m.group(2)), m.group(3)), text
    )
    text = NUMERIC_DATE_NO_YEAR_PATTERN.sub(
        lambda m: _replace_date(m, m.group(1), int(m.group(2)), None), text
    )
    if language in DAY_MONTH_PATTERNS:
        text = DAY_MONTH_PATTERNS[language].sub(
            lambda m: _replace_date(
                m, m.group(1), _month_number(m.group("month"), language), m.group(3)
            ),
            text,
        )
    if language == "en":
        text = MONTH_DAY_PATTERN_EN.sub(
            lambda m: _replace_date(
                m, m.group(2), _month_number(m.group("month"), "en"), m.group(3)
            ),
            text,
        )
    return text


def _spelled_forms(number: int, language: str) -> list[str]:
    """All forms num2words gives for a number, normalised like the text."""
    if language == "ru":
        forms = [
            num2words(number, lang="ru", case=case, gender=gender)
            for case in RUSSIAN_CASES
            for gender in RUSSIAN_GENDERS
        ]
    else:
        forms = [num2words(number, lang=language)]
    if language == "ar":
        forms += [form.replace("مائة", "مئة") for form in forms]
        # dual forms: num2words writes "ألفا" / "مئتا", speech uses "ألفان" / "ألفين"
        forms += [
            re.sub(r"(ألف|مئت)ا$", r"\1" + ending, form)
            for form in forms
            for ending in ("ان", "ين")
        ]
        # case endings of tens and twelve: "عشرون" / "عشرين", "اثنا" / "اثني"
        forms += [
            re.sub(r"ون(?!\w)", "ين", form).replace("اثنا", "اثني") for form in forms
        ]
    if language == "bn":  # spoken forms "একশো" / "একশ" next to written "একশত"
        forms += [
            form.replace("শত", ending) for form in forms for ending in ("শো", "শ")
        ]
    return list(dict.fromkeys(_normalize_letters(form, language) for form in forms))


def _number_lexicon(language: str) -> tuple[dict[str, int], dict[str, int], set[str]]:
    """Build the number word lexicon for one language from num2words.

    words: single words with their value ("seksendokuz" -> 89, "ста" -> 100)
    phrases: forms of several words that are not built from single words,
        e.g. Arabic teens ("تسعه عشر" -> 19)
    thousands: words that multiply by 1000 ("bin", "тысячи", "الاف")
    """
    words, phrases, thousands = {}, {}, set()
    for number in range(1000):
        for form in _spelled_forms(number, language):
            parts = form.split()
            if len(parts) == 1:
                words.setdefault(form, number)
    for number in range(1000):
        for form in _spelled_forms(number, language):
            parts = [
                p
                for p in form.split()
                if p not in NUMBER_CONJUNCTIONS.get(language, set())
            ]
            if len(parts) > 1 and not all(p in words for p in parts):
                phrases[form] = number
    for factor in (1, 2, 3, 5, 21):
        for form in _spelled_forms(factor * 1000, language):
            if factor == 1 and len(form.split()) == 1:
                thousands.add(form)  # "bin", "الف": multiplier like "тысяча"
            elif len(form.split()) == 1 and form not in words:
                words[form] = factor * 1000  # one word: "ikibin", "الفان"
            elif form.split()[-1] not in words:
                thousands.add(form.split()[-1])
    return words, phrases, thousands


NUMBER_LEXICONS = {
    language: _number_lexicon(language) for language in NUM2WORDS_LANGUAGES
}

# Start of a month name, to keep "bir kasım" (1 November) as a number.
MONTH_START_PATTERNS = {
    language: re.compile(_month_alternation(language))
    for language in NUM2WORDS_LANGUAGES
}

PHRASE_PATTERNS = {
    language: re.compile(
        r"(?<!\w)("
        + "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))
        + r")(?!\w)"
    )
    for language, (_, phrases, _) in NUMBER_LEXICONS.items()
    if phrases
}


def _word_value(word: str, language: str) -> tuple[int | None, bool]:
    """Value of one word and whether it is a thousand multiplier; (None, False) if no number."""
    words, _, thousands = NUMBER_LEXICONS[language]
    if word in thousands:
        return 1000, True
    if word in words:
        return words[word], False
    if language == "tr":  # numbers are often written joined: "ikibinyirmibes"
        return _joined_value(word, words, thousands), False
    return None, False


def _joined_value(word: str, words: dict[str, int], thousands: set[str]) -> int | None:
    """Read a joined Turkish number by splitting it into known words."""
    known = {**words, **{t: 1000 for t in thousands}}
    pieces, multipliers = [], set()
    while word:
        prefix = next(
            (word[:i] for i in range(len(word), 0, -1) if word[:i] in known), None
        )
        if prefix is None:
            return None
        if prefix in thousands:
            multipliers.add(len(pieces))
        pieces.append(known[prefix])
        word = word[len(prefix) :]
    groups = _combine(pieces, "tr", multipliers)
    return groups[0] if len(pieces) > 1 and len(groups) == 1 else None


def _combine(
    values: list[int], language: str, multipliers: set[int] | None = None
) -> list[int]:
    """Combine number word values into numbers.

    "yirmi bes" -> [25], "iki bin yirmi bes" -> [2025],
    "bes sekiz uc" -> [5, 8, 3] (digits read one by one stay separate).
    multipliers: positions of thousand words.
    """
    multipliers = multipliers or set()
    numbers: list[int] = []
    total, current, started = 0, 0, False

    def flush() -> None:
        nonlocal total, current, started
        if started:
            numbers.append(total + current)
        total, current, started = 0, 0, False

    for index, value in enumerate(values):
        if index in multipliers:
            total += (current or 1) * 1000
            current, started = 0, True
        elif value >= 1000:
            if started and (total or current):
                flush()
            total, started = value, True
        elif value >= 100 and value % 100 == 0:
            if started and current == 1 or 1 < current < 10:
                current *= value  # "iki yüz" -> 200
            else:
                if started and (current or not total):
                    flush()
                current, started = current + value, True
        elif value >= 10:
            units_first = (
                language in UNITS_BEFORE_TENS_LANGUAGES
                and value % 10 == 0
                and 0 < current % 100 < 10
            )
            if started and current % 100 and not units_first:
                flush()
            current, started = current + value, True
        else:
            if started and (current % 10 or (current == 0 and not total)):
                flush()
            current, started = current + value, True
    flush()
    return numbers


def _number_words_to_digits(text: str, language: str) -> str:
    """Replace number words with digits using the num2words lexicon.

    Text must already be normalised with _normalize_letters. Neighbouring
    number words are combined by _combine. A lone "bir" / "один" (also an
    article, "a") stays a word unless a month name follows ("bir kasım").
    """
    if language in PHRASE_PATTERNS:
        phrases = NUMBER_LEXICONS[language][1]
        text = PHRASE_PATTERNS[language].sub(lambda m: str(phrases[m.group(1)]), text)
    conjunctions = NUMBER_CONJUNCTIONS.get(language, set())
    month_pattern = MONTH_START_PATTERNS.get(language)
    parts = WORD_SPLIT_PATTERN.split(text)  # words at even, separators at odd positions
    output: list[str] = []
    run: list[
        tuple[int, int, bool]
    ] = []  # number words in a row: (part index, value, is thousand)
    consumed = 0  # parts before this index are already in output

    def close_run() -> None:
        nonlocal consumed
        first, last = run[0][0], run[-1][0]
        output.extend(parts[consumed:first])
        values = [value for _, value, _ in run]
        multipliers = {i for i, (_, _, is_thousand) in enumerate(run) if is_thousand}
        following = next((p for p in parts[last + 2 :: 2] if p), "")
        before_month = month_pattern is not None and month_pattern.match(following)
        if len(values) == 1 and values[0] < 3 and not multipliers and not before_month:
            output.extend(parts[first : last + 1])
        else:
            output.append(
                " ".join(str(n) for n in _combine(values, language, multipliers))
            )
        consumed = last + 1
        run.clear()

    for index in range(0, len(parts), 2):
        word = parts[index]
        value, is_thousand = _word_value(word, language) if word else (None, False)
        if value is None and run and word[:1] in conjunctions and len(word) > 1:
            value, is_thousand = _word_value(
                word[1:], language
            )  # attached "و": "وتسعة"
        if value is not None:
            run.append((index, value, is_thousand))
        elif run and word not in conjunctions:
            close_run()
    if run:
        close_run()
    output.extend(parts[consumed:])
    return "".join(output)


def normalize(text: str, language: str) -> str:
    """Bring text into a comparable form.

    - digits of other scripts converted: "٢٠٢٥" / "২০২৫" -> "2025"
    - number words converted to digits for NUMBER_WORD_LANGUAGES:
      "vierundzwanzig" -> "24", "cinco, ocho" -> "5, 8"
    - number words for NUM2WORDS_LANGUAGES: "yüz seksen dokuz" -> "189",
      "ста восьмидесяти девяти" -> "189" (see _number_words_to_digits)
    - Arabic letter variants unified: "أ" / "إ" -> "ا", "ة" -> "ه"
    - lower case, whitespace collapsed
    - accents removed for Latin-script languages only (other scripts use
      combining marks for letters)
    - dates: "01.11.2025" / "1 de noviembre de 2025" -> "d1101y2025",
      "1. November" -> "d1101" (see _normalize_dates)
    - currency: "€", "euro", "euros", "eurot" ... -> "eur"
    - amounts in cents: "24,90 €" / "24 Euro 90" / "€24.90" -> "2490 eur",
      "25 €" / "25,00 €" -> "2500 eur"
    - separators inside one number removed: "583-174" -> "583174"
    - single digits read one by one joined: "5, 8, 3" -> "583"
    - IBAN groups joined: "DE00 4826 ..." -> "de004826..."
    - separate numbers stay apart: "583174, 12" stays "583174, 12"
    """
    text = _to_ascii_digits(unicodedata.normalize("NFC", text))
    if language in NUMBER_WORD_LANGUAGES:
        text = alpha2digit(text, language)
    text = _normalize_letters(text, language)
    if language in NUM2WORDS_LANGUAGES:
        text = _number_words_to_digits(text, language)
    text = _normalize_dates(text, language)
    text = text.replace("€", " eur ")
    text = CURRENCY_PATTERN.sub("eur", text)
    text = AMOUNT_PATTERN.sub(_amount_in_cents, text)
    text = IBAN_GROUPS_PATTERN.sub(lambda m: re.sub(r"[ \-]", "", m.group(0)), text)
    text = SINGLE_DIGITS_PATTERN.sub(lambda m: re.sub(r"\D", "", m.group(0)), text)
    text = INNER_SEPARATOR_PATTERN.sub("", text)
    return " ".join(text.split())


def _amount_in_cents(match: re.Match) -> str:
    """Write a matched amount as cents: "1.000,5 eur" -> "100050 eur"."""
    euros = match.group("euros") or match.group("euros2")
    cents = (
        match.group("cents") or match.group("cents2") or match.group("spoken") or "0"
    )
    if len(cents) == 1:
        cents += "0"
    value = int(re.sub(r"\D", "", euros)) * 100 + int(cents)
    return f" {value} eur "


def number_word_method(language: str) -> str | None:
    """How number words are read for a language: "text2num", "num2words" or None (digits only).

    "num2words" covers fewer spellings than "text2num", so
    results between these groups are not fully comparable.
    """
    if language in NUMBER_WORD_LANGUAGES:
        return "text2num"
    if language in NUM2WORDS_LANGUAGES:
        return "num2words"
    return None
