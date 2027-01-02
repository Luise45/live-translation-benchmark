"""Glossary for terminology support: loading, validation and the status per run.

purpose:
- read a glossary JSON file once before a benchmark run
- give candidates the terms for one language or language pair
- record per run whether the terms were used for recognition (STT) and translation

used by:
- benchmark/runner.py
- candidates that support terminology (optional, see GlossarySupport)

File format: one entry per term, keyed by language code. Regional codes count as
their base language ("de-DE" is read as "de"). An entry may contain any number of
languages.

    {
      "description": "optional free text",
      "terms": [
        {"de": "Abschlagszahlung", "es": "pago a cuenta", "en": "installment payment"},
        {"de": "Zählerstand"}
      ]
    }

For a turn de -> es, recognition uses all German terms and translation uses all
entries with both German and Spanish. The reverse turn es -> de uses the same file.
"""

import argparse
import csv
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}(-[a-z0-9]+)*$")

# Status values per stage in the run record.
APPLIED = "applied"
# Terms sent as an instruction to the model; the model is not bound to follow it.
PROMPT = "prompt"
NOT_SUPPORTED = "not_supported"
NO_TERMS = (
    "no_terms"  # supported, but the glossary has nothing for this language (pair)
)


@dataclass(frozen=True)
class GlossarySupport:
    """Which stages of a candidate can use glossary terms.

    A candidate declares this as the class attribute glossary_support and implements
    set_glossary(glossary). Candidates without the attribute support neither stage.
    translation_via_prompt marks candidates that pass translation terms only as an
    instruction to the model; their translation status is "prompt" instead of "applied".
    """

    stt: bool = False
    translation: bool = False
    translation_via_prompt: bool = False


@dataclass(frozen=True)
class Glossary:
    """Validated glossary; entries map language codes to terms."""

    file: str
    entries: tuple[dict[str, str], ...]

    def terms_for(self, language: str) -> list[str]:
        """Terms in one language, for recognition (vocabulary boosting)."""
        language = _normalise(language)
        return [entry[language] for entry in self.entries if language in entry]

    def pairs_for(
        self, source_language: str, target_language: str
    ) -> list[tuple[str, str]]:
        """(source term, target term) pairs for one translation direction."""
        source, target = _normalise(source_language), _normalise(target_language)
        return [
            (entry[source], entry[target])
            for entry in self.entries
            if source in entry and target in entry
        ]

    def as_dict(self) -> dict:
        """The glossary content as written to glossary.json in the run folder."""
        return {"terms": [dict(entry) for entry in self.entries]}


def _normalise(language: str) -> str:
    return language.strip().lower()


def base_language(language: str) -> str:
    """Base language code, e.g. "de" for "de-DE" or "en_US"."""
    return _normalise(language).replace("_", "-").split("-")[0]


def load_glossary(path: Path) -> Glossary:
    """Read and validate a glossary file; raise ValueError with the reason if it is invalid."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ValueError(
            f"Glossary file cannot be read: {path} ({exc.strerror})"
        ) from None
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Glossary file is not valid JSON: {path} (line {exc.lineno})"
        ) from None

    if not isinstance(data, dict):
        raise ValueError(f"Glossary {path}: expected a JSON object with a 'terms' list")
    unknown = set(data) - {"terms", "description"}
    if unknown:
        raise ValueError(
            f"Glossary {path}: unknown fields {', '.join(sorted(unknown))}"
        )
    terms = data.get("terms")
    if not isinstance(terms, list) or not terms:
        raise ValueError(f"Glossary {path}: 'terms' must be a non-empty list")

    entries: list[dict[str, str]] = []
    seen: dict[str, set[str]] = {}
    for number, raw in enumerate(terms, start=1):
        if not isinstance(raw, dict) or not raw:
            raise ValueError(
                f"Glossary {path}: term {number} must be an object like "
                '{"de": "...", "en": "..."}'
            )
        entry: dict[str, str] = {}
        for language, term in raw.items():
            code = _normalise(language) if isinstance(language, str) else ""
            if not LANGUAGE_CODE.match(code):
                raise ValueError(
                    f"Glossary {path}: term {number} has an invalid language code {language!r}"
                )
            # Regional codes count as their base language ("de-DE" -> "de").
            code = base_language(code)
            if code in entry:
                raise ValueError(
                    f"Glossary {path}: term {number} has language {code!r} more than once"
                )
            if not isinstance(term, str) or not term.strip():
                raise ValueError(
                    f"Glossary {path}: term {number} has an empty value for {code!r}"
                )
            term = term.strip()
            # the same term twice in one language would make its translation ambiguous
            key = term.casefold()
            if key in seen.setdefault(code, set()):
                raise ValueError(
                    f"Glossary {path}: {term!r} ({code}) appears in more than one term"
                )
            seen[code].add(key)
            entry[code] = term
        entries.append(entry)

    return Glossary(file=Path(path).name, entries=tuple(entries))


def candidate_support(candidate: object) -> GlossarySupport:
    """The glossary support a candidate declares; none if it declares nothing."""
    support = getattr(candidate, "glossary_support", None)
    return support if isinstance(support, GlossarySupport) else GlossarySupport()


def glossary_status(
    glossary: Glossary | None,
    support: GlossarySupport,
    source_language: str,
    target_language: str,
) -> dict | None:
    """Glossary information for one run record; None when no glossary was given."""
    if glossary is None:
        return None
    # Base codes ("de" for "de-DE"), as the candidates use them per turn.
    source, target = base_language(source_language), base_language(target_language)
    stt_terms = len(glossary.terms_for(source))
    translation_terms = len(glossary.pairs_for(source, target))
    return {
        "file": glossary.file,
        "terms": len(glossary.entries),
        "stt": _stage_status(support.stt, stt_terms),
        "stt_terms": stt_terms,
        "translation": _stage_status(
            support.translation,
            translation_terms,
            applied=PROMPT if support.translation_via_prompt else APPLIED,
        ),
        "translation_terms": translation_terms,
    }


def _stage_status(supported: bool, term_count: int, applied: str = APPLIED) -> str:
    if not supported:
        return NOT_SUPPORTED
    return applied if term_count else NO_TERMS


def prompt_instruction(pairs: list[tuple[str, str]]) -> str | None:
    """Instruction text for models that accept terms only as a system instruction.

    One line per term pair, e.g. 'Always translate "Tarifwechsel" as "plan change".'
    Returns None without pairs, so no instruction is sent.
    """
    if not pairs:
        return None
    return "\n".join(
        f'Always translate "{source}" as "{target}".' for source, target in pairs
    )


def to_csv(glossary: Glossary) -> str:
    """The glossary as a CSV with one column per language and one row per term.

    This is the "equivalent term sets" format of Cloud Translation glossaries:
    a header row with the language codes, empty cells for missing languages.
    """
    languages = sorted({language for entry in glossary.entries for language in entry})
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(languages)
    for entry in glossary.entries:
        writer.writerow([entry.get(language, "") for language in languages])
    return buffer.getvalue()


def main() -> None:
    """Validate a glossary file and write it as CSV for a Cloud Translation glossary."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("glossary", type=Path, help="Glossary JSON file.")
    parser.add_argument("--csv", type=Path, required=True, help="CSV file to write.")
    args = parser.parse_args()
    try:
        glossary = load_glossary(args.glossary)
    except ValueError as exc:
        parser.error(str(exc))
    args.csv.write_text(to_csv(glossary), encoding="utf-8")
    print(f"{len(glossary.entries)} terms written to {args.csv}")


if __name__ == "__main__":
    main()
