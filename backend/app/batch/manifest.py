from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from io import StringIO
from pathlib import Path

from pydantic import ValidationError

from app.batch.errors import BatchErrorCode, BatchValidationError
from app.domain.internals import ManifestRow
from app.domain.schema import PredictionResult

NAME_COLUMN = "name"
RESULT_JSON_COLUMN = "result_json"


def parse_manifest_text(text: str) -> list[ManifestRow]:
    """Parse a `name,result_json` CSV. Invalid labels do not abort the batch."""
    if text.startswith("\ufeff"):
        text = text.lstrip("\ufeff")
    if not text.strip():
        raise BatchValidationError(
            BatchErrorCode.INVALID_MANIFEST,
            "Manifest CSV is empty.",
        )

    reader = csv.DictReader(StringIO(text))
    if reader.fieldnames is None:
        raise BatchValidationError(
            BatchErrorCode.INVALID_MANIFEST,
            "Manifest CSV has no header row.",
        )

    headers = [_normalize_header(value) for value in reader.fieldnames]
    if NAME_COLUMN not in headers:
        raise BatchValidationError(
            BatchErrorCode.MISSING_NAME_COLUMN,
            "Manifest CSV must contain a name column.",
        )

    rows: list[ManifestRow] = []
    for index, raw in enumerate(reader, start=2):
        mapped = {_normalize_header(key): (value or "") for key, value in raw.items() if key is not None}
        filename = mapped.get(NAME_COLUMN, "").strip()
        result_raw = mapped.get(RESULT_JSON_COLUMN, "")
        expected, label_error = parse_result_json(result_raw)
        rows.append(
            ManifestRow(
                line_number=index,
                original_filename=filename,
                result_json_raw=result_raw.strip(),
                expected=expected,
                label_error=label_error,
            )
        )
    return rows


def parse_manifest_file(path: Path) -> list[ManifestRow]:
    return parse_manifest_text(path.read_text(encoding="utf-8"))


def parse_result_json(raw: str | None) -> tuple[PredictionResult | None, str | None]:
    if raw is None:
        return None, None
    stripped = raw.strip()
    if stripped == "":
        return None, None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, f"result_json is not valid JSON: {exc.msg}"
    if payload is None:
        return None, None
    if not isinstance(payload, dict):
        return None, "result_json must be a JSON object when labels are provided."
    try:
        return PredictionResult.model_validate(payload), None
    except ValidationError as exc:
        return None, f"result_json does not match the prediction contract: {exc.errors()[0]['msg']}"


def detect_duplicate_filenames(rows: Iterable[ManifestRow]) -> set[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for row in rows:
        if not row.original_filename:
            continue
        if row.original_filename in seen:
            duplicates.add(row.original_filename)
        seen.add(row.original_filename)
    return duplicates


def _normalize_header(value: str) -> str:
    return value.strip().lstrip("\ufeff").lower()
