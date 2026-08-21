import json

import pytest

from app.batch.errors import BatchErrorCode, BatchValidationError
from app.batch.manifest import (
    detect_duplicate_filenames,
    parse_manifest_text,
    parse_result_json,
)
from app.domain.schema import PredictionResult


LABELED = {
    "emotional_tone": "frustrated",
    "emotional_intensity": "medium",
    "background_noise_present": True,
    "background_noise_type": "office chatter",
    "background_noise_severity": "low",
    "audio_quality": "clear",
    "speaker_overlap_present": False,
    "long_silence_present": False,
    "confidence": 0.82,
}


def test_parse_labeled_and_unlabeled_rows() -> None:
    csv_text = (
        "name,result_json\n"
        f'call_001.wav,"{json.dumps(LABELED).replace(chr(34), chr(34)+chr(34))}"\n'
        "call_002.mp3,\n"
        "call_003.wav,\n"
    )
    rows = parse_manifest_text(csv_text)
    assert [row.original_filename for row in rows] == [
        "call_001.wav",
        "call_002.mp3",
        "call_003.wav",
    ]
    assert isinstance(rows[0].expected, PredictionResult)
    assert rows[0].expected.emotional_tone.value == "frustrated"
    assert rows[1].expected is None
    assert rows[2].expected is None
    assert rows[1].label_error is None


def test_parse_manifest_with_bom_and_name_only_column() -> None:
    rows = parse_manifest_text("\ufeffname\ncall_001.wav\n")
    assert len(rows) == 1
    assert rows[0].original_filename == "call_001.wav"
    assert rows[0].expected is None


def test_missing_name_column_is_fatal() -> None:
    with pytest.raises(BatchValidationError) as exc:
        parse_manifest_text("filename,result_json\ncall_001.wav,\n")
    assert exc.value.code == BatchErrorCode.MISSING_NAME_COLUMN


def test_empty_manifest_is_fatal() -> None:
    with pytest.raises(BatchValidationError) as exc:
        parse_manifest_text("   ")
    assert exc.value.code == BatchErrorCode.INVALID_MANIFEST


def test_blank_result_json_is_unlabeled() -> None:
    expected, error = parse_result_json("  ")
    assert expected is None
    assert error is None
    expected, error = parse_result_json("null")
    assert expected is None
    assert error is None


def test_invalid_result_json_is_row_error_not_fatal() -> None:
    csv_text = "name,result_json\ncall_001.wav,{not-json}\ncall_002.wav,\n"
    rows = parse_manifest_text(csv_text)
    assert rows[0].expected is None
    assert rows[0].label_error is not None
    assert rows[1].label_error is None


def test_result_json_array_rejected() -> None:
    _, error = parse_result_json("[]")
    assert error is not None


def test_result_json_fails_contract_invariants() -> None:
    bad = dict(LABELED)
    bad["background_noise_present"] = False
    _, error = parse_result_json(json.dumps(bad))
    assert error is not None
    assert "contract" in error


def test_duplicate_filenames_detected() -> None:
    rows = parse_manifest_text(
        "name,result_json\ncall_001.wav,\ncall_002.wav,\ncall_001.wav,\n"
    )
    assert detect_duplicate_filenames(rows) == {"call_001.wav"}


def test_original_filename_preserves_extension_and_case() -> None:
    rows = parse_manifest_text("name,result_json\nCall_001.WAV,\n")
    assert rows[0].original_filename == "Call_001.WAV"
