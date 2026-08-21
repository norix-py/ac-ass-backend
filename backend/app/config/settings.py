from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.security.passwords import (
    DEFAULT_DEV_PASSWORD,
    DEFAULT_SESSION_SECRET,
    hash_password,
)


class Settings(BaseSettings):
    """Typed runtime configuration loaded from AUTOACE_* environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="AUTOACE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AutoAce Tone & Noise Analyzer"
    app_env: str = "development"
    log_level: str = "INFO"
    log_json: bool = True
    # When true, exception messages and filenames may appear in logs.
    # Keep false for confidential deployments.
    log_sensitive_debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "http://localhost:5173,http://localhost:8080"
    artifacts_dir: Path = Path("artifacts")
    database_url: str = "sqlite:///artifacts/app.db"
    max_upload_mb: int = 512
    allowed_audio_extensions: str = ".wav,.mp3,.m4a,.flac,.ogg"
    auth_username: str = "evaluator"
    # Prefer AUTH_PASSWORD_HASH in every non-local environment.
    # AUTH_PASSWORD is a plaintext bootstrap accepted only outside production.
    auth_password: str = ""
    auth_password_hash: str = ""
    session_secret: str = DEFAULT_SESSION_SECRET
    session_max_age_seconds: int = 60 * 60 * 12
    # None => Secure cookies when app_env == production
    cookie_secure: bool | None = None
    # Audio retention / cleanup (hours; 0 = keep until manually removed)
    audio_retention_hours: float = 72.0
    delete_upload_zip_after_extract: bool = True
    cleanup_audio_after_batch: bool = False
    purge_expired_batches_on_startup: bool = True
    # Batch processing worker pool size (1 = sequential, reliable default).
    batch_worker_concurrency: int = 1
    # SQLite busy timeout (ms) so concurrent request + worker play nicer.
    database_busy_timeout_ms: int = 30000

    # Self-hosted cost model (estimates — not invoices)
    cost_machine_usd_per_hour: float = 0.08
    cost_gpu_usd_per_hour: float = 0.45
    cost_utilization: float = 1.0
    cost_ceiling_usd_per_audio_minute: float = 0.003
    # Threading hint for CPU-bound numpy stages (0 = leave library defaults)
    inference_cpu_threads: int = 0

    pipeline_version: str = "baseline-v1"
    inference_enabled: bool = Field(
        default=True,
        description="Baseline V1 deterministic inference is enabled.",
    )
    inference_provider: str = "baseline_v1"

    # Canonical analysis stream
    analysis_sample_rate: int = 16000

    # Segmentation (overlapping windows for long calls)
    segment_enabled: bool = True
    segment_max_duration_seconds: float = 30.0
    segment_hop_seconds: float = 15.0
    segment_min_duration_seconds: float = 1.0
    segment_boundary_guard_seconds: float = 0.25

    # Feature extraction thresholds
    feature_frame_length: int = 1024
    feature_hop_length: int = 512
    feature_silence_rms_threshold: float = 0.01
    feature_snr_noise_percentile: float = 20.0
    feature_rolloff_percentile: float = 0.85

    # Baseline V1 decision thresholds
    baseline_noise_snr_present_db: float = 18.0
    baseline_noise_flatness_present: float = 0.28
    baseline_noise_severity_high_snr_db: float = 6.0
    baseline_noise_severity_medium_snr_db: float = 12.0
    baseline_noise_type_default: str = "unspecified background noise"
    baseline_quality_clipping_slight: float = 0.01
    baseline_quality_clipping_severe: float = 0.05
    baseline_quality_low_rms: float = 0.008
    baseline_quality_bandwidth_ratio_muffled: float = 0.12
    baseline_quality_discontinuity_slight: float = 0.02
    baseline_quality_discontinuity_severe: float = 0.08
    baseline_long_silence_seconds: float = 4.0
    baseline_overlap_score_threshold: float = 0.42
    baseline_overlap_min_active_ratio: float = 0.15
    baseline_intensity_medium_score: float = 0.45
    baseline_intensity_high_score: float = 0.7
    baseline_tone_non_neutral_score: float = 0.55
    baseline_prosody_energy_cv_cue: float = 0.85
    baseline_prosody_pitch_cv_cue: float = 0.55
    baseline_prosody_zcr_cv_cue: float = 0.7
    baseline_prosody_speaking_rate_cue: float = 3.5

    # Non-emotion pathway (noise / quality / overlap / silence) — independent of tone
    non_emotion_event_enabled: bool = True
    # heuristic | transformers | hybrid | stub | off — production stays heuristic unless audit promotes
    non_emotion_event_engine: str = "heuristic"
    non_emotion_event_model: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    non_emotion_noise_type_min_confidence: float = 0.45
    non_emotion_noise_unspecified_label: str = "unspecified background noise"
    non_emotion_silence_absolute_seconds: float = 5.0
    non_emotion_silence_relative_fraction: float = 0.18
    non_emotion_silence_min_call_seconds: float = 8.0
    non_emotion_silence_conversational_pause_seconds: float = 2.0
    non_emotion_silence_ignore_edge_seconds: float = 1.5
    non_emotion_overlap_min_duration_seconds: float = 0.35
    non_emotion_overlap_score_threshold: float = 0.30
    non_emotion_quality_min_slight_cues: int = 2
    non_emotion_quality_distortion_crest: float = 18.0
    non_emotion_quality_bandwidth_ratio_muffled: float = 0.12

    # Fusion / calibration (ensemble weights + soft decision knobs)
    # Predeclared hybrid defaults (ser_priority). Not label-searched.
    fusion_weight_linguistic: float = 0.25
    fusion_weight_acoustic_ser: float = 0.55
    fusion_weight_prosody: float = 0.20
    fusion_temperature: float = 1.0
    fusion_distressed_min_mass: float = 0.36
    fusion_satisfied_min_mass: float = 0.26
    fusion_disagreement_penalty: float = 0.30
    fusion_agreement_bonus: float = 0.12

    # Linguistic pathway (local ASR + text emotion). Production System D: on.
    linguistic_enabled: bool = True
    transcription_engine: str = "faster_whisper"  # faster_whisper | stub
    transcription_model_size: str = "base"
    transcription_device: str = "auto"  # auto | cpu | cuda
    transcription_compute_type: str = "int8"
    transcription_language: str | None = None
    text_emotion_engine: str = "transformers"  # transformers | stub
    text_emotion_model: str = "j-hartmann/emotion-english-distilroberta-base"
    text_emotion_device: str = "auto"
    text_emotion_mapping_preset: str = "default"  # default | cardiff_sentiment
    # Segment-wise semantic scoring + robust aggregation (positive-aware).
    text_emotion_segment_aggregation: bool = True

    # Acoustic speech-emotion (pretrained). Production System D: on.
    acoustic_ser_enabled: bool = True
    acoustic_ser_engine: str = "transformers"  # transformers | stub
    acoustic_ser_model: str = "superb/wav2vec2-base-superb-er"
    acoustic_ser_device: str = "auto"  # auto | cpu | cuda
    acoustic_ser_mapping_preset: str = "superb_er"  # superb_er | ravdess_like
    acoustic_ser_max_segment_seconds: float = 30.0
    acoustic_ser_duration_power: float = 0.7
    acoustic_ser_escalation_boost: float = 2.5
    acoustic_ser_escalation_threshold: float = 0.35
    acoustic_ser_max_segment_weight_fraction: float = 0.45

    # Experiment / evaluation harness: when true, required provider failures
    # raise instead of silently falling back to baseline-neutral evidence.
    # Production inference may keep this false for resilience.
    strict_models: bool = False

    # Speaker-aware customer emotion (local channel separation / diarization)
    speaker_analysis_enabled: bool = True
    speaker_channel_corr_max: float = 0.35
    speaker_channel_exclusive_min: float = 0.12
    # Explicit role metadata when available (do not assume speaker_0 is customer)
    speaker_customer_speaker_id: str | None = None
    speaker_agent_speaker_id: str | None = None
    speaker_customer_channel_index: int | None = None
    speaker_allow_longer_talker_heuristic: bool = True
    speaker_longer_talker_confidence_cap: float = 0.45
    speaker_role_uncertainty_confidence_factor: float = 0.65

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        level = value.upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if level not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return level

    @field_validator("analysis_sample_rate")
    @classmethod
    def validate_sample_rate(cls, value: int) -> int:
        if value < 8000:
            raise ValueError("analysis_sample_rate must be >= 8000")
        return value

    @field_validator("audio_retention_hours")
    @classmethod
    def validate_retention(cls, value: float) -> float:
        if value < 0:
            raise ValueError("audio_retention_hours must be >= 0")
        return value

    @model_validator(mode="after")
    def resolve_auth_credentials(self) -> Settings:
        """
        Ensure a bcrypt hash is available for login checks.

        - Production: AUTH_PASSWORD_HASH required; plaintext password forbidden.
        - Development/test: plaintext AUTH_PASSWORD may bootstrap an in-memory hash.
        - If neither is set outside production, fall back to the documented local
          default so `pytest` / local compose still boot (production still fails closed).
        """
        if self.auth_password_hash:
            if self.app_env == "production" and self.auth_password:
                raise ValueError(
                    "Unset AUTOACE_AUTH_PASSWORD in production; use AUTOACE_AUTH_PASSWORD_HASH only."
                )
            return self

        if self.app_env == "production":
            raise ValueError(
                "AUTOACE_AUTH_PASSWORD_HASH is required when AUTOACE_APP_ENV=production."
            )

        plaintext = self.auth_password or (
            DEFAULT_DEV_PASSWORD if self.app_env in {"development", "test"} else ""
        )
        if not plaintext:
            raise ValueError(
                "Set AUTOACE_AUTH_PASSWORD_HASH (preferred) or AUTOACE_AUTH_PASSWORD for local use."
            )
        # Derive hash in-process; plaintext stays in memory only for this process.
        # Lower cost for ephemeral bootstrap hashes (deployment must supply a real hash).
        object.__setattr__(self, "auth_password_hash", hash_password(plaintext, rounds=4))
        return self

    @property
    def resolved_password_hash(self) -> str:
        return self.auth_password_hash

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def allowed_extension_list(self) -> list[str]:
        return [
            ext.strip().lower() if ext.strip().startswith(".") else f".{ext.strip().lower()}"
            for ext in self.allowed_audio_extensions.split(",")
            if ext.strip()
        ]

    def segment_config(self):
        from app.audio.segment import SegmentConfig

        return SegmentConfig(
            enabled=self.segment_enabled,
            max_duration_seconds=self.segment_max_duration_seconds,
            hop_seconds=self.segment_hop_seconds,
            min_duration_seconds=self.segment_min_duration_seconds,
            boundary_guard_seconds=self.segment_boundary_guard_seconds,
        )

    def feature_config(self):
        from app.features.acoustic import FeatureConfig

        return FeatureConfig(
            frame_length=self.feature_frame_length,
            hop_length=self.feature_hop_length,
            rolloff_percentile=self.feature_rolloff_percentile,
            silence_rms_threshold=self.feature_silence_rms_threshold,
            snr_noise_percentile=self.feature_snr_noise_percentile,
        )

    def transcription_config(self):
        from app.inference.linguistic.transcription import TranscriptionConfig

        return TranscriptionConfig(
            enabled=self.linguistic_enabled,
            engine=self.transcription_engine if self.linguistic_enabled else "stub",
            model_size=self.transcription_model_size,
            device=self.transcription_device,
            compute_type=self.transcription_compute_type,
            language=self.transcription_language,
        )

    def text_emotion_config(self):
        from app.inference.linguistic.emotion_text import TextEmotionConfig

        return TextEmotionConfig(
            enabled=self.linguistic_enabled,
            engine=self.text_emotion_engine if self.linguistic_enabled else "stub",
            model_name=self.text_emotion_model,
            device=self.text_emotion_device,
            mapping_preset=self.text_emotion_mapping_preset,
            segment_aggregation=self.text_emotion_segment_aggregation,
        )

    def acoustic_ser_config(self):
        from app.inference.acoustic_ser.engine import AcousticSerConfig

        return AcousticSerConfig(
            enabled=self.acoustic_ser_enabled,
            engine=self.acoustic_ser_engine if self.acoustic_ser_enabled else "stub",
            model_name=self.acoustic_ser_model,
            device=self.acoustic_ser_device,
            mapping_preset=self.acoustic_ser_mapping_preset,
            max_segment_seconds=self.acoustic_ser_max_segment_seconds,
            duration_power=self.acoustic_ser_duration_power,
            escalation_boost=self.acoustic_ser_escalation_boost,
            escalation_threshold=self.acoustic_ser_escalation_threshold,
            max_segment_weight_fraction=self.acoustic_ser_max_segment_weight_fraction,
        )

    def non_emotion_thresholds(self):
        from app.inference.non_emotion.thresholds import NonEmotionThresholds

        # Prefer explicit non-emotion silence absolute; fall back to baseline knob.
        absolute = self.non_emotion_silence_absolute_seconds or self.baseline_long_silence_seconds
        conversational = min(
            self.non_emotion_silence_conversational_pause_seconds,
            max(0.1, 0.55 * absolute),
        )
        return NonEmotionThresholds(
            noise_floor_snr_present_db=self.baseline_noise_snr_present_db,
            noise_flatness_nonspeech=self.baseline_noise_flatness_present,
            noise_severity_high_snr_db=self.baseline_noise_severity_high_snr_db,
            noise_severity_medium_snr_db=self.baseline_noise_severity_medium_snr_db,
            noise_type_min_confidence=self.non_emotion_noise_type_min_confidence,
            noise_unspecified_label=self.non_emotion_noise_unspecified_label
            or self.baseline_noise_type_default,
            quality_clipping_slight=self.baseline_quality_clipping_slight,
            quality_clipping_severe=self.baseline_quality_clipping_severe,
            quality_low_rms=self.baseline_quality_low_rms,
            quality_bandwidth_ratio_muffled=self.non_emotion_quality_bandwidth_ratio_muffled,
            quality_discontinuity_slight=self.baseline_quality_discontinuity_slight,
            quality_discontinuity_severe=self.baseline_quality_discontinuity_severe,
            quality_distortion_crest=self.non_emotion_quality_distortion_crest,
            quality_min_slight_cues=self.non_emotion_quality_min_slight_cues,
            overlap_score_threshold=self.non_emotion_overlap_score_threshold,
            overlap_min_active_ratio=self.baseline_overlap_min_active_ratio,
            overlap_min_duration_seconds=self.non_emotion_overlap_min_duration_seconds,
            silence_absolute_seconds=absolute,
            silence_relative_fraction=self.non_emotion_silence_relative_fraction,
            silence_min_call_seconds=self.non_emotion_silence_min_call_seconds,
            silence_conversational_pause_seconds=conversational,
            silence_ignore_edge_seconds=self.non_emotion_silence_ignore_edge_seconds,
            event_enabled=self.non_emotion_event_enabled,
            event_engine=self.non_emotion_event_engine,
            event_model_name=self.non_emotion_event_model,
        )

    def calibration_config(self):
        from app.inference.fusion import CalibrationConfig, EnsembleWeights

        return CalibrationConfig(
            weights=EnsembleWeights(
                linguistic=self.fusion_weight_linguistic,
                acoustic_ser=self.fusion_weight_acoustic_ser,
                prosody=self.fusion_weight_prosody,
            ).normalized(),
            temperature=self.fusion_temperature,
            distressed_min_mass=self.fusion_distressed_min_mass,
            satisfied_min_mass=self.fusion_satisfied_min_mass,
            disagreement_penalty=self.fusion_disagreement_penalty,
            agreement_bonus=self.fusion_agreement_bonus,
        )

    def speaker_pipeline_config(self):
        from app.inference.speakers.aggregation import CustomerAggregationConfig
        from app.inference.speakers.pipeline import SpeakerPipelineConfig
        from app.inference.speakers.roles import RoleResolutionConfig

        return SpeakerPipelineConfig(
            enabled=self.speaker_analysis_enabled,
            channel_corr_max=self.speaker_channel_corr_max,
            channel_exclusive_min=self.speaker_channel_exclusive_min,
            roles=RoleResolutionConfig(
                customer_speaker_id=self.speaker_customer_speaker_id,
                agent_speaker_id=self.speaker_agent_speaker_id,
                customer_channel_index=self.speaker_customer_channel_index,
                allow_longer_talker_heuristic=self.speaker_allow_longer_talker_heuristic,
                longer_talker_confidence_cap=self.speaker_longer_talker_confidence_cap,
            ),
            aggregation=CustomerAggregationConfig(
                role_uncertainty_confidence_factor=self.speaker_role_uncertainty_confidence_factor,
            ),
            per_segment_prosody=True,
        )

    def cost_assumptions(self):
        from app.instrumentation.cost import CostAssumptions

        return CostAssumptions(
            machine_usd_per_hour=self.cost_machine_usd_per_hour,
            gpu_usd_per_hour=self.cost_gpu_usd_per_hour,
            utilization=self.cost_utilization,
        )

    def ensure_runtime_dirs(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "batches").mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "experiments").mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "evaluation").mkdir(parents=True, exist_ok=True)

    def validate_deployment_security(self) -> None:
        """Fail closed for production misconfiguration."""
        if self.app_env != "production":
            return
        if (
            not self.session_secret
            or self.session_secret == DEFAULT_SESSION_SECRET
            or len(self.session_secret) < 32
        ):
            raise RuntimeError(
                "AUTOACE_SESSION_SECRET must be a unique value (>=32 chars) in production."
            )
        if not self.auth_password_hash:
            raise RuntimeError("AUTOACE_AUTH_PASSWORD_HASH is required in production.")
        if self.auth_password:
            raise RuntimeError("Do not set plaintext AUTOACE_AUTH_PASSWORD in production.")
        if not self.cors_origin_list:
            raise RuntimeError("AUTOACE_CORS_ORIGINS must list explicit origins in production.")
        if any(origin == "*" for origin in self.cors_origin_list):
            raise RuntimeError("Wildcard CORS origins are not allowed with credentialed cookies.")

    def worker_safe_dump(self) -> dict[str, Any]:
        """Serialize settings for background workers without auth secrets."""
        dump = self.model_dump(mode="json")
        dump["auth_password"] = ""
        # Placeholder bcrypt so Settings validation succeeds; workers never authenticate.
        dump["auth_password_hash"] = (
            "$2b$04$Le78Us3Bh3h1.lHbOA1GSelBfxe0/5kYiqdeVc6RcRjVxAg.oTd9m"
        )
        dump["session_secret"] = "worker-unused-secret-not-for-auth-xxxx"
        return dump


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.validate_deployment_security()
    settings.ensure_runtime_dirs()
    return settings
