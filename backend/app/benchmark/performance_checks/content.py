"""
Content checks: do critical facts survive the translation?

purpose: check whether the facts and terms from the metadata fields
critical_information and terminology appear in the translated text.

used by:
- performance_checks/score.py
"""

import re
import unicodedata

from babel.dates import get_month_names
from num2words import num2words
from text_to_num import alpha2digit

# Minimum number of expected items per group for status VALID (decision E5).
MIN_ITEMS = 3


# Languages written in Latin script; accents are removed only for these.
LATIN_SCRIPT_LANGUAGES = {"de", "en", "es", "et", "fr", "tr"}

# Languages whose number words are read with a lexicon built from num2words
# (decision B4): covers what text2num cannot; et is not available in num2words.
NUM2WORDS_LANGUAGES = {"ar", "bn", "ru", "tr"}

# Languages for which number words are converted to digits (library text2num).
# text2num 3.x supports da, de, en, es, fr, it, nl, pt; of our languages
# ar, bn, et, ru, tr are not supported, there only digits are matched
# (decision E3). Later option: LLM judge or own word lists.
NUMBER_WORD_LANGUAGES = {"de", "en", "es", "fr"}

# Currency words in the client languages, normalised to "eur".
CURRENCY_PATTERN = re.compile(r"(?<!\w)(?:euros?|eurot?|eur|avro|евро|يورو|ইউরো)(?!\w)")

# Spaces, dots, commas, apostrophes, hyphens or Arabic separators between two digits.
DIGIT_SEPARATOR_PATTERN = re.compile(r"(?<=\d)[\s.,'\-\u066b\u066c]+(?=\d)")

# Amount spoken as "<euros> eur [con|und|and|et|ja] <cents>".
SPOKEN_AMOUNT_PATTERN = re.compile(
    r"(?<!\d)(\d+) eur (?:(?:con|und|and|et|ja|ve) )?(\d{2})(?!\d)"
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

# Numeric dates, always read as day.month.year (decision B3).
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
    """Turn dates into the canonical form of _date_token (decision B3)."""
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
    """Replace number words with digits using the num2words lexicon (decision B4).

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


def _normalize(text: str, language: str) -> str:
    """Bring text into a comparable form (decision E3a).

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
    - separators between digits removed: "24,90" / "24.90" -> "2490",
      "5, 8, 3" -> "583", "DE00 4826" -> "de004826"
    - spoken amounts: "24 eur 90" / "24 eur con 90" -> "2490 eur"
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
    text = DIGIT_SEPARATOR_PATTERN.sub("", text)
    text = SPOKEN_AMOUNT_PATTERN.sub(r"\1\2 eur", text)
    return " ".join(text.split())


def _collect_items(turn: dict) -> list[dict]:
    """Return all items to check for one turn.

    kind "value": critical fact with expected_value set
    kind "statement": critical fact with expected_value null
    kind "term": entry from terminology

    candidates: every text that counts as found (expected_value plus variants).
    A term is skipped if one of its accepted_translations is identical
    (ignoring case and spacing) to a candidate of a critical fact in the
    same turn, so the same text is not counted twice.
    """
    language = turn.get("target_language", "")
    items = []
    fact_candidates = set()
    for fact in turn.get("critical_information", []):
        expected = fact.get("expected_value")
        candidates = [
            c for c in [expected, *fact.get("accepted_target_variants", [])] if c
        ]
        items.append(
            {
                "id": fact["id"],
                "kind": "value" if expected is not None else "statement",
                "candidates": candidates,
            }
        )
        fact_candidates.update(_normalize(c, language) for c in candidates)

    for index, term in enumerate(turn.get("terminology", []), start=1):
        candidates = [c for c in term.get("accepted_translations", []) if c]
        if fact_candidates.intersection(_normalize(c, language) for c in candidates):
            continue
        items.append(
            {
                "id": f"{turn['turn_id']}_term_{index:02d}",
                "kind": "term",
                "candidates": candidates,
            }
        )
    return items


def _is_found(item: dict, normalized_text: str, language: str) -> bool:
    """True if any candidate appears in the text.

    Numbers must not be part of a longer number ("20" does not match "2026").
    Words may be part of a longer word, so inflections and compounds still
    match ("cargo" in "cargos", "rechnung" in "handyrechnung").
    """
    for candidate in item["candidates"]:
        normalized = _normalize(candidate, language)
        if not normalized:
            continue
        pattern = re.escape(normalized)
        if normalized[0].isdigit():
            pattern = r"(?<!\d)" + pattern
        if normalized[-1].isdigit():
            pattern = pattern + r"(?!\d)"
        if re.search(pattern, normalized_text):
            return True
    return False


def _number_word_method(language: str) -> str | None:
    """How number words are read for a language: "text2num", "num2words" or None (digits only).

    "num2words" covers fewer spellings than "text2num" (decision B4), so
    results between these groups are not fully comparable.
    """
    if language in NUMBER_WORD_LANGUAGES:
        return "text2num"
    if language in NUM2WORDS_LANGUAGES:
        return "num2words"
    return None


def _condition_label(condition: dict | None) -> str:
    """Return a readable label for the condition of a run.

    Used as part of the group key, so results with and without audio changes
    are counted separately. None (unmodified input) becomes "unmodified",
    otherwise "<factor>/<level>", e.g. "noise/stark".
    """
    if condition is None:
        return "unmodified"
    return f"{condition['factor']}/{condition['level']}"


def _status(expected: int) -> str:
    """Return the status for a count of expected items (decision E5).

    N/A: nothing to check in this group.
    INSUFFICIENT_DATA: fewer than MIN_ITEMS; value is reported but marked.
    VALID: enough items for a meaningful value.
    """
    if expected == 0:
        return "N/A"
    if expected < MIN_ITEMS:
        return "INSUFFICIENT_DATA"
    return "VALID"


def entities(records: list[dict], references: dict[str, dict]) -> dict:
    """Check which critical facts and terms appear in the translated text.

    Layer A: recall only (found / expected), compared without case and spacing
    differences. expected_value and accepted_target_variants count as correct.

    Text source: result.translated_transcript (decision E4, text_source "candidate").
    Records with an error are not scored (they belong to reliability).

    Returns {"aggregated": [...], "per_turn": [...]}; one aggregated entry per candidate,
    condition and language direction.
    """
    aggregated: dict[tuple, dict] = {}
    per_turn = []

    for record in records:
        reference = references.get(record["case_id"])
        result = record.get("result")
        source = (
            result["source_language"]
            if result
            else (reference or {}).get("source_language")
        )
        target = (
            result["target_language"]
            if result
            else (reference or {}).get("target_language")
        )
        key = (
            record["candidate"],
            _condition_label(record.get("condition")),
            f"{source}-{target}",
        )

        group = aggregated.setdefault(
            key,
            {
                "candidate": key[0],
                "condition": key[1],
                "direction": key[2],
                "text_source": "candidate",
                "number_words": _number_word_method(target),
                "turns_scored": 0,
                "turns_failed": 0,
                "turns_no_text": 0,
                "turns_missing_reference": 0,
                "counts": {
                    kind: {"expected": 0, "found": 0}
                    for kind in ("value", "statement", "term")
                },
            },
        )

        turn_entry = {
            "candidate": record["candidate"],
            "case_id": record["case_id"],
            "repetition": record.get("repetition"),
            "condition": key[1],
        }

        if reference is None:
            group["turns_missing_reference"] += 1
            per_turn.append({**turn_entry, "status": "MISSING"})
            continue
        if record.get("error") or result is None:
            group["turns_failed"] += 1
            per_turn.append({**turn_entry, "status": "FAILED"})
            continue
        text = result.get("translated_transcript")
        if not text:
            group["turns_no_text"] += 1
            per_turn.append({**turn_entry, "status": "N/A"})
            continue

        normalized_text = _normalize(text, target)
        missed = []
        for item in _collect_items(reference):
            counts = group["counts"][item["kind"]]
            counts["expected"] += 1
            if _is_found(item, normalized_text, target):
                counts["found"] += 1
            else:
                missed.append(item["id"])
        group["turns_scored"] += 1
        per_turn.append({**turn_entry, "status": "VALID", "missed": missed})

    for group in aggregated.values():
        for counts in group["counts"].values():
            counts["recall"] = (
                counts["found"] / counts["expected"] if counts["expected"] else None
            )
            counts["status"] = _status(counts["expected"])

    return {"aggregated": list(aggregated.values()), "per_turn": per_turn}
