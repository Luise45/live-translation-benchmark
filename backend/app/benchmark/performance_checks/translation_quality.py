"""
Translation quality metrics.

purpose: compare candidate translations with reference translations.

used by:
- performance_checks/score.py

uses:
- sacrebleu (chrF)
- unbabel-comet (COMET family, optional, imported inside the functions). It is not
  part of the project dependencies: unbabel-comet 2.x requires numpy<2, while this
  project requires numpy>=2. The COMET checks need a separate environment.

What is scored:
- hypothesis: translated_transcript of the candidate result
- reference: reference_translation from the dialogue metadata
- source (COMET family only): source_transcript from the dialogue metadata, so every
  candidate is scored against the same source text

Scores are reported per language direction (e.g. "de-es" and "es-de"), so a weak
direction is not hidden in an average. The direction comes from source_language and
target_language in the dialogue metadata, because candidates store provider-specific
language codes in their results; the result is only used when the metadata has none.

Open decisions, not implemented here:
- Scoring the final target audio with a fixed evaluation ASR (e.g. Whisper large-v3)
  instead of translated_transcript needs a setup decision (GPU/CPU, model size).
- XCOMET (Unbabel/XCOMET-XL) and COMETKiwi (Unbabel/wmt22-cometkiwi-da) are gated on
  Hugging Face under CC BY-NC-SA 4.0 (non-commercial). They only run when
  ALLOW_NON_COMMERCIAL_MODELS is set, until the licence is cleared.
  COMET (Unbabel/wmt22-comet-da) is Apache-2.0.
"""

import os
from functools import lru_cache

HYPOTHESIS_FIELD = "translated_transcript"
REFERENCE_FIELD = "reference_translation"
SOURCE_FIELD = "source_transcript"

COMET_MODEL = "Unbabel/wmt22-comet-da"
XCOMET_MODEL = "Unbabel/XCOMET-XL"
COMETKIWI_MODEL = "Unbabel/wmt22-cometkiwi-da"
NON_COMMERCIAL_MODELS = {XCOMET_MODEL, COMETKIWI_MODEL}


def _by_direction(
    records: list[dict], references: dict[str, dict]
) -> dict[str, list[dict]]:
    """Split the records of one candidate and condition by language direction."""
    if records and any(
        record.get("candidate") != records[0].get("candidate")
        or record.get("condition") != records[0].get("condition")
        for record in records
    ):
        raise ValueError("Evaluate each candidate and condition separately.")

    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(_direction(record, references), []).append(record)
    return dict(sorted(groups.items()))


def _direction(record: dict, references: dict[str, dict]) -> str:
    """Language direction of a record, e.g. "de-es"; "unknown" if it cannot be found."""
    case_id = record.get("case_id")
    reference = references.get(case_id, {}) if isinstance(case_id, str) else {}
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    languages = []
    for field in ("source_language", "target_language"):
        value = reference.get(field) or result.get(field)
        if not isinstance(value, str) or not value.strip():
            return "unknown"
        languages.append(value.strip().lower())
    return "-".join(languages)


def _overall_status(directions: dict[str, dict]) -> str:
    """VALID only if there is at least one direction and every direction is valid."""
    if directions and all(d["status"] == "VALID" for d in directions.values()):
        return "VALID"
    return "INSUFFICIENT_DATA"


def _env_int(name: str, default: int) -> int:
    """Whole number from .env; an empty or missing value means the default."""
    value = (os.getenv(name) or "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{name} must be a whole number, got {value!r}") from None


def _collect(
    records: list[dict], references: dict[str, dict], *, needs_source: bool
) -> dict:
    """Validate the records of one direction and pair them with references.

    Failed runs, missing translations and missing references are counted, not scored
    as zero. An empty translation is a valid output and is scored.
    """
    items: list[dict] = []
    observed_cases: set[str] = set()
    valid_cases: set[str] = set()
    failed = missing = missing_refs = invalid = 0
    unidentified_case = False

    for record in records:
        case_id = record.get("case_id")
        # the case id links a result to its reference
        if not isinstance(case_id, str) or not case_id:
            invalid += 1
            unidentified_case = True
            continue
        observed_cases.add(case_id)

        result = record.get("result")
        # failed candidate executions carry no translation
        if record.get("error") is not None or result is None:
            failed += 1
            continue
        if not isinstance(result, dict):
            invalid += 1
            continue

        hypothesis = result.get(HYPOTHESIS_FIELD)
        if hypothesis is None:
            missing += 1
            continue
        if not isinstance(hypothesis, str):
            invalid += 1
            continue

        reference_data = references.get(case_id, {})
        reference = reference_data.get(REFERENCE_FIELD)
        source = reference_data.get(SOURCE_FIELD)
        if not isinstance(reference, str) or not reference.strip():
            missing_refs += 1
            continue
        if needs_source and (not isinstance(source, str) or not source.strip()):
            missing_refs += 1
            continue

        items.append(
            {
                "case_id": case_id,
                "src": source.strip() if isinstance(source, str) else "",
                "mt": hypothesis.strip(),
                "ref": reference.strip(),
            }
        )
        valid_cases.add(case_id)

    missing_cases = sorted(observed_cases - valid_cases)
    complete = bool(items) and not missing_cases and not unidentified_case
    return {
        "items": items,
        "complete": complete,
        "counts": {
            "status": "VALID" if complete else "INSUFFICIENT_DATA",
            "valid_measurements": len(items),
            "failed_runs": failed,
            "missing_measurements": missing,
            "missing_references": missing_refs,
            "invalid_measurements": invalid,
            "cases_without_valid_translation": missing_cases,
        },
    }


def chrf(records: list[dict], references: dict[str, dict]) -> dict:
    """Return corpus-level chrF++ per language direction.

    chrF++ = sacrebleu CHRF with word_order=2: character n-grams up to 6, word
    n-grams up to 2, beta 2. The text is not normalised, so case and punctuation
    count. A direction gets a score (0-100) only when every observed case of that
    direction has a valid translation.
    """
    from sacrebleu.metrics import CHRF

    directions = {}
    for direction, group in _by_direction(records, references).items():
        collected = _collect(group, references, needs_source=False)
        items = collected["items"]
        metric = CHRF(word_order=2)
        score = (
            metric.corpus_score([i["mt"] for i in items], [[i["ref"] for i in items]])
            if items
            else None
        )
        directions[direction] = {
            "chrf": score.score if (score and collected["complete"]) else None,
            **collected["counts"],
            # sacrebleu can only build the signature after a score was computed
            "signature": str(metric.get_signature()) if score else None,
        }
    return {
        "metric": "chrF++",
        "status": _overall_status(directions),
        "directions": directions,
    }


@lru_cache(maxsize=None)
def _load_comet_model(model_name: str):
    """Download (once) and load a COMET checkpoint; the import happens only here."""
    try:
        from comet import download_model, load_from_checkpoint
    except ImportError as exc:
        # "from exc" keeps the real cause visible, e.g. a missing dependency of comet
        raise RuntimeError(
            "COMET checks need the package unbabel-comet, which is not installed in the "
            "project environment (it requires numpy<2). See README: Translation quality checks."
        ) from exc
    return load_from_checkpoint(download_model(model_name))


def _comet_family(
    records: list[dict],
    references: dict[str, dict],
    *,
    metric: str,
    model_name: str,
    use_reference: bool,
) -> dict:
    """Score one candidate and condition with a COMET-family model, per language direction."""
    if model_name in NON_COMMERCIAL_MODELS and os.getenv(
        "ALLOW_NON_COMMERCIAL_MODELS", ""
    ).strip().lower() not in ("1", "true", "yes"):
        raise RuntimeError(
            f"{model_name} is licensed for non-commercial use only (CC BY-NC-SA 4.0). "
            "Set ALLOW_NON_COMMERCIAL_MODELS=1 once the licence is cleared."
        )

    directions = {}
    for direction, group in _by_direction(records, references).items():
        collected = _collect(group, references, needs_source=True)
        directions[direction] = _comet_direction(
            collected, metric=metric, model_name=model_name, use_reference=use_reference
        )
    return {
        "metric": metric,
        "model": model_name,
        "status": _overall_status(directions),
        "directions": directions,
    }


def _comet_direction(
    collected: dict, *, metric: str, model_name: str, use_reference: bool
) -> dict:
    """Score the collected items of one language direction."""
    items = collected["items"]
    result = {metric: None, **collected["counts"], "segment_scores": []}
    # the model is slow on CPU, so it only runs when the result can be valid
    if not collected["complete"]:
        return result

    model = _load_comet_model(model_name)
    samples = [
        {"src": i["src"], "mt": i["mt"], "ref": i["ref"]}
        if use_reference
        else {"src": i["src"], "mt": i["mt"]}
        for i in items
    ]
    # gpus=0 runs on the CPU (slow); COMET_GPUS=1 uses one GPU.
    prediction = model.predict(
        samples,
        batch_size=_env_int("COMET_BATCH_SIZE", 8),
        gpus=_env_int("COMET_GPUS", 0),
    )
    scores = [float(s) for s in prediction.scores]
    result["segment_scores"] = [
        {"case_id": i["case_id"], "score": s} for i, s in zip(items, scores)
    ]
    # corpus score = mean of the segment scores (0-1), like COMET's system score
    result[metric] = sum(scores) / len(scores)
    error_spans = getattr(getattr(prediction, "metadata", None), "error_spans", None)
    if error_spans is not None:
        result["error_spans"] = [
            {"case_id": i["case_id"], "spans": spans}
            for i, spans in zip(items, error_spans)
        ]
    return result


def comet(records: list[dict], references: dict[str, dict]) -> dict:
    """Return COMET scores (reference-based, Unbabel/wmt22-comet-da, 0-1)."""
    return _comet_family(
        records,
        references,
        metric="comet",
        model_name=COMET_MODEL,
        use_reference=True,
    )


def xcomet(records: list[dict], references: dict[str, dict]) -> dict:
    """Return XCOMET scores (reference-based, with error spans, Unbabel/XCOMET-XL)."""
    return _comet_family(
        records,
        references,
        metric="xcomet",
        model_name=XCOMET_MODEL,
        use_reference=True,
    )


def cometkiwi(records: list[dict], references: dict[str, dict]) -> dict:
    """Return COMETKiwi scores (reference-free quality estimation, source + translation)."""
    return _comet_family(
        records,
        references,
        metric="cometkiwi",
        model_name=COMETKIWI_MODEL,
        use_reference=False,
    )
