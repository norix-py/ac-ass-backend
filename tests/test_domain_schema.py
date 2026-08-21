import json

from pydantic import ValidationError

from app.domain.schema import (
    CONTRACT_FIELDS,
    AnalysisResult,
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
    PredictionResult,
)


def valid_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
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
    payload.update(overrides)
    return payload


def test_contract_has_exactly_nine_fields() -> None:
    assert CONTRACT_FIELDS == (
        "emotional_tone",
        "emotional_intensity",
        "background_noise_present",
        "background_noise_type",
        "background_noise_severity",
        "audio_quality",
        "speaker_overlap_present",
        "long_silence_present",
        "confidence",
    )
    assert tuple(PredictionResult.model_fields) == CONTRACT_FIELDS


def test_example_output_from_spec_parses() -> None:
    result = PredictionResult.model_validate(valid_payload())
    dumped = result.to_contract_dict()
    assert dumped["emotional_tone"] == "frustrated"
    assert dumped["confidence"] == 0.82
    assert set(dumped) == set(CONTRACT_FIELDS)


def test_analysis_result_is_prediction_result_alias() -> None:
    assert AnalysisResult is PredictionResult


def test_all_emotional_tones_accepted() -> None:
    for tone in EmotionalTone:
        result = PredictionResult.model_validate(valid_payload(emotional_tone=tone.value))
        assert result.emotional_tone == tone


def test_all_intensity_and_quality_values_accepted() -> None:
    for intensity in EmotionalIntensity:
        PredictionResult.model_validate(valid_payload(emotional_intensity=intensity.value))
    for quality in AudioQuality:
        PredictionResult.model_validate(valid_payload(audio_quality=quality.value))


def test_confidence_bounds() -> None:
    PredictionResult.model_validate(valid_payload(confidence=0.0))
    PredictionResult.model_validate(valid_payload(confidence=1.0))
    try:
        PredictionResult.model_validate(valid_payload(confidence=-0.01))
        assert False
    except ValidationError:
        pass
    try:
        PredictionResult.model_validate(valid_payload(confidence=1.01))
        assert False
    except ValidationError:
        pass


def test_unknown_enum_rejected() -> None:
    try:
        PredictionResult.model_validate(valid_payload(emotional_tone="angry"))
        assert False
    except ValidationError:
        pass


def test_extra_fields_forbidden() -> None:
    payload = valid_payload(loudness=0.9)
    try:
        PredictionResult.model_validate(payload)
        assert False
    except ValidationError:
        pass


def test_noise_absent_requires_empty_type_and_none_severity() -> None:
    result = PredictionResult.model_validate(
        valid_payload(
            background_noise_present=False,
            background_noise_type="",
            background_noise_severity="none",
        )
    )
    assert result.background_noise_type == ""
    assert result.background_noise_severity is BackgroundNoiseSeverity.NONE


def test_noise_absent_rejects_type() -> None:
    try:
        PredictionResult.model_validate(
            valid_payload(
                background_noise_present=False,
                background_noise_type="office chatter",
                background_noise_severity="none",
            )
        )
        assert False
    except ValidationError:
        pass


def test_noise_absent_rejects_non_none_severity() -> None:
    try:
        PredictionResult.model_validate(
            valid_payload(
                background_noise_present=False,
                background_noise_type="",
                background_noise_severity="low",
            )
        )
        assert False
    except ValidationError:
        pass


def test_noise_present_requires_type_and_severity() -> None:
    try:
        PredictionResult.model_validate(
            valid_payload(
                background_noise_present=True,
                background_noise_type="",
                background_noise_severity="low",
            )
        )
        assert False
    except ValidationError:
        pass
    try:
        PredictionResult.model_validate(
            valid_payload(
                background_noise_present=True,
                background_noise_type="road noise",
                background_noise_severity="none",
            )
        )
        assert False
    except ValidationError:
        pass


def test_emotion_independent_of_quality_and_loudness_proxy() -> None:
    distressed_clear = PredictionResult.model_validate(
        valid_payload(
            emotional_tone="distressed",
            emotional_intensity="high",
            audio_quality="clear",
            background_noise_present=False,
            background_noise_type="",
            background_noise_severity="none",
        )
    )
    satisfied_impaired = PredictionResult.model_validate(
        valid_payload(
            emotional_tone="satisfied",
            emotional_intensity="low",
            audio_quality="severely_impaired",
            background_noise_present=False,
            background_noise_type="",
            background_noise_severity="none",
        )
    )
    assert distressed_clear.audio_quality is AudioQuality.CLEAR
    assert satisfied_impaired.emotional_tone is EmotionalTone.SATISFIED


def test_poor_quality_does_not_require_background_noise() -> None:
    result = PredictionResult.model_validate(
        valid_payload(
            audio_quality="severely_impaired",
            background_noise_present=False,
            background_noise_type="",
            background_noise_severity="none",
        )
    )
    assert result.background_noise_present is False


def test_round_trip_json() -> None:
    original = PredictionResult.model_validate(valid_payload())
    restored = PredictionResult.model_validate(json.loads(original.model_dump_json()))
    assert restored == original
