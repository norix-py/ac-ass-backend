"""Load labeled evaluation batches from a folder or ZIP."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from app.batch.manifest import NAME_COLUMN, parse_manifest_file
from app.batch.validation import locate_manifest, validate_batch_directory
from app.config.settings import Settings, get_settings
from app.domain.schema import PredictionResult
from app.evaluation.grouping import infer_group_id


GROUP_COLUMNS = ("group_id", "group", "call_id", "speaker_id")


@dataclass(frozen=True)
class LabeledExample:
    sample_id: str
    filename: str
    path: Path
    group_id: str
    expected: PredictionResult


@dataclass(frozen=True)
class LabeledBatch:
    root: Path
    manifest_name: str
    examples: tuple[LabeledExample, ...]
    unlabeled_filenames: tuple[str, ...]
    source: str  # directory | zip

    @property
    def n_labeled(self) -> int:
        return len(self.examples)

    @property
    def group_ids(self) -> list[str]:
        return [ex.group_id for ex in self.examples]

    @property
    def n_groups(self) -> int:
        return len({ex.group_id for ex in self.examples})


def _read_group_map(manifest_path: Path) -> dict[str, str]:
    """Optional group column from CSV (group_id / group / call_id / speaker_id)."""
    text = manifest_path.read_text(encoding="utf-8")
    if text.startswith("\ufeff"):
        text = text.lstrip("\ufeff")
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames:
        return {}
    headers = { (h or "").strip().lower(): (h or "") for h in reader.fieldnames }
    group_key = None
    for candidate in GROUP_COLUMNS:
        if candidate in headers:
            group_key = headers[candidate]
            break
    name_key = None
    for candidate in (NAME_COLUMN, "filename", "file"):
        if candidate in headers:
            name_key = headers[candidate]
            break
    if group_key is None or name_key is None:
        return {}
    mapping: dict[str, str] = {}
    for row in reader:
        name = (row.get(name_key) or "").strip()
        gid = (row.get(group_key) or "").strip()
        if name and gid:
            mapping[name] = gid
    return mapping


def load_labeled_batch(
    batch_path: Path,
    *,
    settings: Settings | None = None,
    work_dir: Path | None = None,
) -> LabeledBatch:
    """
    Load a batch directory or ZIP containing audio + labels.csv.

    Only rows with valid result_json labels are returned as LabeledExample.
    """
    settings = settings or get_settings()
    batch_path = batch_path.resolve()
    cleanup_root: Path | None = None

    if batch_path.is_file() and batch_path.suffix.lower() == ".zip":
        from app.batch.archive import extract_zip_safely

        dest = work_dir or (settings.artifacts_dir / "evaluation" / "_extract" / batch_path.stem)
        dest.mkdir(parents=True, exist_ok=True)
        extract_zip_safely(batch_path, dest)
        root = dest
        source = "zip"
        cleanup_root = None  # keep extract for prediction path access
    elif batch_path.is_dir():
        root = batch_path
        source = "directory"
    else:
        raise FileNotFoundError(f"Batch path not found: {batch_path}")

    validation = validate_batch_directory(root, settings=settings)
    if not validation.can_proceed:
        raise ValueError(validation.fatal_message or "Batch validation failed.")

    manifest_name = locate_manifest(root)
    manifest_path = root / manifest_name
    group_map = _read_group_map(manifest_path)
    rows = parse_manifest_file(manifest_path)

    examples: list[LabeledExample] = []
    unlabeled: list[str] = []
    index = 0
    seen: set[str] = set()
    for row in rows:
        name = row.original_filename
        if not name or name in seen:
            continue
        seen.add(name)
        audio_path = root / name
        if not audio_path.is_file():
            continue
        if row.expected is None:
            unlabeled.append(name)
            continue
        index += 1
        gid = infer_group_id(name, group_map.get(name))
        examples.append(
            LabeledExample(
                sample_id=f"sample_{index:03d}",
                filename=name,
                path=audio_path,
                group_id=gid,
                expected=row.expected,
            )
        )

    return LabeledBatch(
        root=root,
        manifest_name=manifest_name,
        examples=tuple(examples),
        unlabeled_filenames=tuple(unlabeled),
        source=source,
    )
