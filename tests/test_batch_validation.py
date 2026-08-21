import csv
import io
import json
import zipfile
from pathlib import Path

from app.batch.archive import extract_zip_safely, is_path_traversal
from app.batch.errors import BatchErrorCode, BatchValidationError
from app.batch.validation import failed_file_record, validate_batch_directory, validate_batch_zip
from app.config.settings import Settings
from app.domain.internals import FileStatus

LABELED = {
    "emotional_tone": "neutral",
    "emotional_intensity": "low",
    "background_noise_present": False,
    "background_noise_type": "",
    "background_noise_severity": "none",
    "audio_quality": "clear",
    "speaker_overlap_present": False,
    "long_silence_present": False,
    "confidence": 0.4,
}


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        artifacts_dir=tmp_path,
        max_upload_mb=5,
        allowed_audio_extensions=".wav,.mp3,.m4a,.flac,.ogg",
    )


def _write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "result_json"])
        writer.writerows(rows)


def _audio(path: Path, content: bytes = b"RIFF....WAVE") -> None:
    path.write_bytes(content)


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries.items():
            archive.writestr(zipfile.ZipInfo(name), content)
    return buffer.getvalue()


def test_folder_happy_path_preserves_filenames(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / "labels.csv",
        [
            ("call_001.wav", json.dumps(LABELED)),
            ("call_002.mp3", ""),
        ],
    )
    _audio(tmp_path / "call_001.wav")
    _audio(tmp_path / "call_002.mp3")
    result = validate_batch_directory(tmp_path, settings=_settings(tmp_path))
    assert result.can_proceed is True
    assert result.manifest_name == "labels.csv"
    names = [item.original_filename for item in result.processable_files]
    assert names == ["call_001.wav", "call_002.mp3"]
    by_name = {item.original_filename: item for item in result.files}
    assert by_name["call_001.wav"].expected is not None
    assert by_name["call_002.mp3"].expected is None


def test_missing_and_unmatched_and_unsupported(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / "labels.csv",
        [
            ("call_001.wav", ""),
            ("missing.wav", ""),
        ],
    )
    _audio(tmp_path / "call_001.wav")
    _audio(tmp_path / "extra.wav")
    (tmp_path / "notes.txt").write_text("not audio", encoding="utf-8")
    result = validate_batch_directory(tmp_path, settings=_settings(tmp_path))
    assert result.can_proceed is True
    by_name = {item.original_filename: item for item in result.files}
    assert by_name["call_001.wav"].status is FileStatus.PROCESSABLE
    assert by_name["missing.wav"].status is FileStatus.MISSING
    assert by_name["extra.wav"].status is FileStatus.UNMATCHED
    assert by_name["notes.txt"].status is FileStatus.UNSUPPORTED
    codes = {issue.code for issue in result.issues}
    assert BatchErrorCode.MISSING_AUDIO in codes
    assert BatchErrorCode.UNMATCHED_AUDIO in codes
    assert BatchErrorCode.UNSUPPORTED_EXTENSION in codes


def test_duplicate_manifest_names_are_not_processable(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / "labels.csv",
        [("call_001.wav", ""), ("call_001.wav", "")],
    )
    _audio(tmp_path / "call_001.wav")
    result = validate_batch_directory(tmp_path, settings=_settings(tmp_path))
    assert result.processable_files == []
    assert result.files[0].status is FileStatus.DUPLICATE


def test_empty_audio_is_per_file_failure(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / "labels.csv",
        [("good.wav", ""), ("empty.wav", "")],
    )
    _audio(tmp_path / "good.wav")
    _audio(tmp_path / "empty.wav", b"")
    result = validate_batch_directory(tmp_path, settings=_settings(tmp_path))
    by_name = {item.original_filename: item for item in result.files}
    assert by_name["good.wav"].status is FileStatus.PROCESSABLE
    assert by_name["empty.wav"].status is FileStatus.FAILED
    assert by_name["empty.wav"].issues[0].code == BatchErrorCode.EMPTY_FILE


def test_malformed_file_record_does_not_abort_batch() -> None:
    record = failed_file_record("bad.wav", "decode failed")
    assert record.status is FileStatus.FAILED
    assert record.issues[0].code == BatchErrorCode.MALFORMED_AUDIO


def test_no_manifest_is_fatal(tmp_path: Path) -> None:
    _audio(tmp_path / "call_001.wav")
    result = validate_batch_directory(tmp_path, settings=_settings(tmp_path))
    assert result.can_proceed is False
    assert result.fatal_code == BatchErrorCode.NO_MANIFEST


def test_ambiguous_csv_without_labels_csv(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("name\ncall_001.wav\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("name\ncall_001.wav\n", encoding="utf-8")
    result = validate_batch_directory(tmp_path, settings=_settings(tmp_path))
    assert result.can_proceed is False
    assert result.fatal_code == BatchErrorCode.AMBIGUOUS_MANIFEST


def test_labels_csv_preferred_among_multiple(tmp_path: Path) -> None:
    (tmp_path / "other.csv").write_text("name\nignored.wav\n", encoding="utf-8")
    _write_csv(tmp_path / "labels.csv", [("call_001.wav", "")])
    _audio(tmp_path / "call_001.wav")
    result = validate_batch_directory(tmp_path, settings=_settings(tmp_path))
    assert result.can_proceed is True
    assert result.manifest_name == "labels.csv"
    by_name = {item.original_filename: item for item in result.files}
    assert by_name["other.csv"].status is FileStatus.UNSUPPORTED


def test_macos_junk_ignored(tmp_path: Path) -> None:
    _write_csv(tmp_path / "labels.csv", [("call_001.wav", "")])
    _audio(tmp_path / "call_001.wav")
    (tmp_path / ".DS_Store").write_bytes(b"junk")
    result = validate_batch_directory(tmp_path, settings=_settings(tmp_path))
    assert ".DS_Store" not in result.original_filenames
    assert result.processable_files[0].original_filename == "call_001.wav"


def test_invalid_labels_do_not_block_processing(tmp_path: Path) -> None:
    _write_csv(tmp_path / "labels.csv", [("call_001.wav", "{not-json}")])
    _audio(tmp_path / "call_001.wav")
    result = validate_batch_directory(tmp_path, settings=_settings(tmp_path))
    record = result.processable_files[0]
    assert record.original_filename == "call_001.wav"
    assert record.expected is None
    assert any(issue.code == BatchErrorCode.INVALID_LABELS for issue in result.issues)


def test_empty_manifest_name_is_issue_not_fatal(tmp_path: Path) -> None:
    _write_csv(tmp_path / "labels.csv", [("", ""), ("call_001.wav", "")])
    _audio(tmp_path / "call_001.wav")
    result = validate_batch_directory(tmp_path, settings=_settings(tmp_path))
    assert result.can_proceed is True
    assert any(issue.code == BatchErrorCode.EMPTY_FILENAME for issue in result.issues)
    assert result.processable_files[0].original_filename == "call_001.wav"


def test_zip_happy_path(tmp_path: Path) -> None:
    manifest = io.StringIO()
    writer = csv.writer(manifest)
    writer.writerow(["name", "result_json"])
    writer.writerow(["call_001.wav", json.dumps(LABELED)])
    zip_path = tmp_path / "batch.zip"
    zip_path.write_bytes(
        _zip_bytes(
            {
                "call_001.wav": b"RIFF....WAVE",
                "labels.csv": manifest.getvalue().encode("utf-8"),
            }
        )
    )
    dest = tmp_path / "extracted"
    result = validate_batch_zip(zip_path, dest, settings=_settings(tmp_path))
    assert result.can_proceed is True
    assert (dest / "call_001.wav").exists()
    assert result.processable_files[0].original_filename == "call_001.wav"


def test_zip_path_traversal_rejected(tmp_path: Path) -> None:
    zip_path = tmp_path / "evil.zip"
    zip_path.write_bytes(_zip_bytes({"../evil.wav": b"RIFF", "labels.csv": b"name\ncall.wav\n"}))
    result = validate_batch_zip(zip_path, tmp_path / "out", settings=_settings(tmp_path))
    assert result.can_proceed is False
    assert result.fatal_code == BatchErrorCode.PATH_TRAVERSAL
    assert not (tmp_path / "evil.wav").exists()


def test_zip_absolute_path_is_traversal() -> None:
    assert is_path_traversal("/tmp/evil.wav") is True
    assert is_path_traversal("call_001.wav") is False


def test_zip_nested_file_reported_not_extracted(tmp_path: Path) -> None:
    manifest = io.StringIO()
    writer = csv.writer(manifest)
    writer.writerow(["name", "result_json"])
    writer.writerow(["call_001.wav", ""])
    zip_path = tmp_path / "nested.zip"
    zip_path.write_bytes(
        _zip_bytes(
            {
                "call_001.wav": b"RIFF....WAVE",
                "labels.csv": manifest.getvalue().encode("utf-8"),
                "inner/hidden.wav": b"RIFF....WAVE",
            }
        )
    )
    dest = tmp_path / "extracted"
    result = validate_batch_zip(zip_path, dest, settings=_settings(tmp_path))
    assert result.can_proceed is True
    assert (dest / "call_001.wav").exists()
    assert not (dest / "inner").exists()
    assert any(issue.code == BatchErrorCode.NESTED_PATH for issue in result.issues)


def test_not_a_zip(tmp_path: Path) -> None:
    zip_path = tmp_path / "nope.zip"
    zip_path.write_bytes(b"this is not a zip")
    result = validate_batch_zip(zip_path, tmp_path / "out", settings=_settings(tmp_path))
    assert result.can_proceed is False
    assert result.fatal_code == BatchErrorCode.NOT_A_ZIP


def test_archive_too_large(tmp_path: Path) -> None:
    zip_path = tmp_path / "big.zip"
    zip_path.write_bytes(_zip_bytes({"labels.csv": b"name\nx.wav\n", "x.wav": b"a" * 100}))
    tight = Settings(artifacts_dir=tmp_path, max_upload_mb=0)
    result = validate_batch_zip(zip_path, tmp_path / "out", settings=tight)
    assert result.can_proceed is False
    assert result.fatal_code == BatchErrorCode.ARCHIVE_TOO_LARGE


def test_duplicate_archive_entries(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("labels.csv", "name,result_json\ncall_001.wav,\n")
        archive.writestr("call_001.wav", b"first")
        archive.writestr("call_001.wav", b"second")
    zip_path = tmp_path / "dup.zip"
    zip_path.write_bytes(buffer.getvalue())
    result = validate_batch_zip(zip_path, tmp_path / "out", settings=_settings(tmp_path))
    assert result.can_proceed is True
    assert result.files[0].status is FileStatus.DUPLICATE
    assert result.processable_files == []


def test_extract_zip_safely_rejects_non_zip(tmp_path: Path) -> None:
    path = tmp_path / "x.zip"
    path.write_text("nope", encoding="utf-8")
    try:
        extract_zip_safely(path, tmp_path / "out", max_uncompressed_bytes=1000)
        assert False
    except BatchValidationError as exc:
        assert exc.code == BatchErrorCode.NOT_A_ZIP
