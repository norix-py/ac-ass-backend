from __future__ import annotations

import zipfile
from collections import Counter
from pathlib import Path

from app.batch.archive import (
    extract_zip_safely,
    inspect_zip_members,
    is_ignored_member,
)
from app.batch.errors import BatchErrorCode, BatchValidationError
from app.batch.manifest import detect_duplicate_filenames, parse_manifest_file
from app.batch.models import BatchValidationResult
from app.config.settings import Settings, get_settings
from app.domain.internals import BatchFileRecord, FileIssue, FileStatus
from app.domain.schema import PredictionResult


def validate_batch_directory(
    directory: Path,
    *,
    settings: Settings | None = None,
    nested_members: list[str] | None = None,
    archive_root_names: list[str] | None = None,
) -> BatchValidationResult:
    """Validate a folder that already contains root-level audio + one CSV manifest."""
    settings = settings or get_settings()
    directory = directory.resolve()
    if not directory.is_dir():
        return _fatal(BatchErrorCode.INVALID_MANIFEST, "Batch directory does not exist.")

    try:
        manifest_name = locate_manifest(directory)
        rows = parse_manifest_file(directory / manifest_name)
    except BatchValidationError as exc:
        return _fatal(exc.code, exc.message)

    allowed = set(settings.allowed_extension_list)
    issues: list[FileIssue] = []
    records_by_name: dict[str, BatchFileRecord] = {}

    for nested in nested_members or []:
        issues.append(
            FileIssue(
                original_filename=nested,
                code=BatchErrorCode.NESTED_PATH,
                message="Audio and manifest files must sit at the batch root.",
            )
        )

    empty_name_rows = [row for row in rows if not row.original_filename]
    for row in empty_name_rows:
        issues.append(
            FileIssue(
                original_filename="",
                code=BatchErrorCode.EMPTY_FILENAME,
                message=f"Manifest row {row.line_number} has an empty name.",
            )
        )

    duplicates = detect_duplicate_filenames(rows)
    for filename in sorted(duplicates):
        issues.append(
            FileIssue(
                original_filename=filename,
                code=BatchErrorCode.DUPLICATE_MANIFEST_NAME,
                message="Duplicate name in the CSV manifest. The file will not be processed.",
            )
        )

    archive_counts = Counter(archive_root_names or [])
    for filename, count in archive_counts.items():
        if count > 1:
            issues.append(
                FileIssue(
                    original_filename=filename,
                    code=BatchErrorCode.DUPLICATE_ARCHIVE_ENTRY,
                    message="Duplicate archive entry with this filename. The file will not be processed.",
                )
            )

    expected_by_name: dict[str, PredictionResult | None] = {}
    label_errors: dict[str, str] = {}
    named_rows = [row for row in rows if row.original_filename]
    first_seen: set[str] = set()
    for row in named_rows:
        if row.original_filename in first_seen:
            continue
        first_seen.add(row.original_filename)
        expected_by_name[row.original_filename] = row.expected
        if row.label_error:
            label_errors[row.original_filename] = row.label_error

    for filename, error in label_errors.items():
        issues.append(
            FileIssue(
                original_filename=filename,
                code=BatchErrorCode.INVALID_LABELS,
                message=error,
            )
        )

    root_files = _root_files(directory)
    audio_files = [name for name in root_files if name != manifest_name]
    manifest_names = set(expected_by_name)

    for filename in audio_files:
        path = directory / filename
        suffix = path.suffix.lower()
        if suffix not in allowed:
            records_by_name[filename] = _record(
                filename,
                FileStatus.UNSUPPORTED,
                path,
                path.stat().st_size,
                expected_by_name.get(filename),
                BatchErrorCode.UNSUPPORTED_EXTENSION,
                f"Unsupported audio extension: {suffix or '(none)'}",
            )
            continue

        if filename not in manifest_names:
            records_by_name[filename] = _record(
                filename,
                FileStatus.UNMATCHED,
                path,
                path.stat().st_size,
                None,
                BatchErrorCode.UNMATCHED_AUDIO,
                "Audio file has no matching manifest row.",
            )
            continue

        if filename in duplicates or archive_counts.get(filename, 1) > 1:
            records_by_name[filename] = _record(
                filename,
                FileStatus.DUPLICATE,
                path,
                path.stat().st_size,
                expected_by_name.get(filename),
                BatchErrorCode.DUPLICATE_MANIFEST_NAME
                if filename in duplicates
                else BatchErrorCode.DUPLICATE_ARCHIVE_ENTRY,
                "Duplicate filename; skipped to preserve identity.",
            )
            continue

        size = path.stat().st_size
        if size <= 0:
            records_by_name[filename] = _record(
                filename,
                FileStatus.FAILED,
                path,
                size,
                expected_by_name.get(filename),
                BatchErrorCode.EMPTY_FILE,
                "Audio file is empty.",
            )
            continue

        record = BatchFileRecord(
            original_filename=filename,
            status=FileStatus.PROCESSABLE,
            stored_path=path,
            size_bytes=size,
            expected=expected_by_name.get(filename),
        )
        if filename in label_errors:
            record.issues.append(
                FileIssue(
                    original_filename=filename,
                    code=BatchErrorCode.INVALID_LABELS,
                    message=label_errors[filename],
                )
            )
        records_by_name[filename] = record

    for filename in sorted(manifest_names):
        if filename in records_by_name:
            continue
        if filename in duplicates:
            records_by_name[filename] = _record(
                filename,
                FileStatus.DUPLICATE,
                None,
                None,
                expected_by_name.get(filename),
                BatchErrorCode.DUPLICATE_MANIFEST_NAME,
                "Duplicate name in the CSV manifest.",
            )
            continue
        records_by_name[filename] = _record(
            filename,
            FileStatus.MISSING,
            None,
            None,
            expected_by_name.get(filename),
            BatchErrorCode.MISSING_AUDIO,
            "Manifest row has no matching audio file at the batch root.",
        )

    files = sorted(records_by_name.values(), key=lambda item: item.original_filename)
    for record in files:
        issues.extend(record.issues)

    return BatchValidationResult(
        can_proceed=True,
        manifest_name=manifest_name,
        rows=rows,
        files=files,
        issues=_unique_issues(issues),
    )


def validate_batch_zip(
    zip_path: Path,
    destination: Path,
    *,
    settings: Settings | None = None,
) -> BatchValidationResult:
    settings = settings or get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        with zipfile.ZipFile(zip_path) as archive:
            root_names, nested, traversal = inspect_zip_members(archive)
        if traversal:
            return _fatal(
                BatchErrorCode.PATH_TRAVERSAL,
                "Archive contains path-traversal entries and was rejected.",
            )
        extract_zip_safely(
            zip_path,
            destination,
            max_uncompressed_bytes=max_bytes,
        )
    except zipfile.BadZipFile:
        return _fatal(BatchErrorCode.NOT_A_ZIP, "Uploaded file is not a valid ZIP archive.")
    except BatchValidationError as exc:
        return _fatal(exc.code, exc.message)

    return validate_batch_directory(
        destination,
        settings=settings,
        nested_members=nested,
        archive_root_names=root_names,
    )


def locate_manifest(directory: Path) -> str:
    csv_files = [
        path.name
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".csv"
        and not is_ignored_member(path.name)
    ]
    if not csv_files:
        raise BatchValidationError(
            BatchErrorCode.NO_MANIFEST,
            "Batch must contain a CSV manifest at the folder root.",
        )
    labels = [name for name in csv_files if name.lower() == "labels.csv"]
    if labels:
        return labels[0]
    if len(csv_files) == 1:
        return csv_files[0]
    raise BatchValidationError(
        BatchErrorCode.AMBIGUOUS_MANIFEST,
        f"Multiple CSV files found ({', '.join(sorted(csv_files))}); expected labels.csv.",
    )


def failed_file_record(
    original_filename: str,
    message: str,
    *,
    code: str = BatchErrorCode.MALFORMED_AUDIO,
    expected: PredictionResult | None = None,
    stored_path: Path | None = None,
) -> BatchFileRecord:
    """Represent a per-file failure without aborting the batch."""
    return _record(
        original_filename,
        FileStatus.FAILED,
        stored_path,
        stored_path.stat().st_size if stored_path and stored_path.exists() else None,
        expected,
        code,
        message,
    )


def _root_files(directory: Path) -> list[str]:
    names: list[str] = []
    for path in directory.iterdir():
        if not path.is_file() or is_ignored_member(path.name):
            continue
        names.append(path.name)
    return names


def _record(
    original_filename: str,
    status: FileStatus,
    stored_path: Path | None,
    size_bytes: int | None,
    expected: PredictionResult | None,
    code: str,
    message: str,
) -> BatchFileRecord:
    return BatchFileRecord(
        original_filename=original_filename,
        status=status,
        stored_path=stored_path,
        size_bytes=size_bytes,
        expected=expected,
        issues=[
            FileIssue(original_filename=original_filename, code=code, message=message)
        ],
    )


def _fatal(code: str, message: str) -> BatchValidationResult:
    return BatchValidationResult(
        can_proceed=False,
        fatal_code=code,
        fatal_message=message,
    )


def _unique_issues(issues: list[FileIssue]) -> list[FileIssue]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[FileIssue] = []
    for issue in issues:
        key = (issue.original_filename, issue.code, issue.message)
        if key in seen:
            continue
        seen.add(key)
        unique.append(issue)
    return unique
