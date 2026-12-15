"""Fail-closed registration for an incomplete, private real-audio pair.

This layer intentionally precedes the Phase 2-F three-role fixture admission
workflow.  It records path-free identities and model-free observations without
pretending that an ORIGINAL_SOURCE is a clean corrected target or that a
CURRENT_CORRUPTED recording is a repaired Candidate.

The module never opens audio, starts a process, loads a model, or initializes
CUDA.  Callers must supply identities and observations obtained under an
explicit private-audio allowlist.
"""

from __future__ import annotations

from array import array
from dataclasses import InitVar, dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from hashlib import sha256
import json
import math
import re
import sys

from .audio import PCM16Audio
from .errors import ValidationError


PAIR_CANDIDATE_SCHEMA_VERSION = "vocal-repairer.real-fixture-pair-candidate/1.0"
PAIR_F0_SCHEMA_VERSION = "vocal-repairer.pairwise-f0-diagnostic/1.0"
BOUNDARY_STATUS_SCHEMA_VERSION = "vocal-repairer.pair-boundary-status/1.0"
PROBLEM_SPAN_CANDIDATE_SCHEMA_VERSION = (
    "vocal-repairer.problem-span-candidate-evidence/1.0"
)

_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_TIMESTAMP = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})$"
)

ALIGNMENT_METHOD_ID = "vocal-repairer.log-rms-envelope-xcorr/1.0"
ALIGNMENT_RUNTIME_IDENTITY_SEMANTICS = "DECLARATIVE_IDENTITY_HASH_NOT_CODE_DIGEST"
ALIGNMENT_LOG_FLOOR = 1e-12
ALIGNMENT_ENVELOPE_FRAME_POLICY = "NON_OVERLAPPING_FULL_FRAMES_ONLY"
ALIGNMENT_CORRELATION_METHOD = "PEARSON_MEAN_CENTERED"
ALIGNMENT_LAG_CONVENTION = "POSITIVE_CURRENT_CORRUPTED_DELAY"
ALIGNMENT_TIE_BREAK_POLICY = "MAX_CORRELATION_THEN_MIN_ABS_LAG_THEN_MIN_SIGNED_LAG"

F0_EXTRACTOR_ID = "vocal_repairer.synthetic_pcm_controls"
F0_EXTRACTOR_VERSION = "1.0.0"
F0_EXTRACTOR_PARAMETERS: dict[str, object] = {
    "hop_milliseconds": 10,
    "window_milliseconds": 40,
    "voiced_rms_threshold": 0.005,
    "minimum_f0_hz": 50.0,
    "maximum_f0_hz": 1200.0,
    "algorithm": "positive_zero_crossing_median_period",
    "final_window": "clip_to_render_span_no_padding",
}
F0_DIAGNOSTIC_AGGREGATION: dict[str, object] = {
    "frame_alignment": "INDEX_ALIGNED_AFTER_COARSE_SAMPLE_DELAY_CROP",
    "shared_voiced_frames": "BOTH_VUV_VALUES_EQUAL_ONE",
    "shared_voiced_coverage": "SHARED_VOICED_COUNT_DIVIDED_BY_ALL_FRAME_COUNT",
    "mean_absolute_error_cents": (
        "MEAN_ABS_1200_LOG2_OBSERVED_OVER_REFERENCE_ON_SHARED_VOICED_FRAMES"
    ),
    "contour_similarity": "PEARSON_LOG2_F0_ON_SHARED_VOICED_FRAMES",
    "vuv_mismatch_rate": "UNEQUAL_VUV_COUNT_DIVIDED_BY_ALL_FRAME_COUNT",
    "invalid_frame_count": "NONFINITE_OR_NONPOSITIVE_SHARED_VOICED_F0_COUNT",
}

LOCALIZATION_METHOD_ID = (
    "vocal-repairer.model-free-localization.multires-periodicity-zcr-diff/1.0"
)
LOCALIZATION_RUNTIME_IDENTITY_SEMANTICS = (
    "DECLARATIVE_IDENTITY_HASH_NOT_CODE_DIGEST"
)
LOCALIZATION_PARAMETERS: dict[str, object] = {
    "timeline_role": "CURRENT_CORRUPTED",
    "sample_rate": 48_000,
    "analysis_window": {
        "start_sample": 309_600,
        "end_sample": 340_800,
        "end_exclusive": True,
    },
    "onset_search_window": {
        "start_sample": 316_800,
        "end_sample": 324_480,
        "end_exclusive": True,
    },
    "frame_hop_samples": 240,
    "short_window_samples": [720, 960, 1_200],
    "periodicity_window_samples": [1_440, 1_920, 2_400],
    "periodicity_lag_samples": {"minimum": 60, "maximum": 600, "step": 4},
    "features": [
        "ZERO_CROSSING_RATE",
        "NORMALIZED_FIRST_DIFFERENCE_ENERGY",
        "NORMALIZED_AUTOCORRELATION_PERIODICITY",
    ],
    "onset_rule": {
        "consecutive_frames": 3,
        "minimum_zero_crossing_rate": 0.15,
        "minimum_normalized_first_difference_energy": 0.25,
        "maximum_periodicity": 0.60,
    },
    "return_rule": {
        "consecutive_frames": 6,
        "maximum_zero_crossing_rate": 0.15,
        "maximum_normalized_first_difference_energy": 0.25,
        "minimum_periodicity": 0.80,
    },
    "edge_point_estimator": "MEDIAN_TRIAL_CENTER_SAMPLE",
    "edge_support_estimator": "TRIAL_MIN_TO_MAX_PLUS_ONE_HOP",
    "threshold_semantics": "FIXED_UNFITTED_DESCRIPTIVE_RULES_NOT_QUALITY_THRESHOLDS",
}


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(payload).hexdigest().upper()


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValidationError(f"{field} must be uppercase SHA-256")


def _require_identifier(value: str, field: str) -> None:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValidationError(f"{field} is invalid")


def _require_nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} is required")


def _require_finite(value: float, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValidationError(f"{field} must be finite")


def _require_int(value: int, field: str, *, minimum: int | None = None) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValidationError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise ValidationError(f"{field} must be at least {minimum}")


def _require_bool(value: bool, field: str) -> None:
    if not isinstance(value, bool):
        raise ValidationError(f"{field} must be boolean")


def _require_timestamp(value: str, field: str) -> None:
    _require_nonempty(value, field)
    if not _TIMESTAMP.fullmatch(value):
        raise ValidationError(f"{field} is invalid")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{field} is invalid") from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"{field} requires a timezone")


def _canonical_decimal_from_ratio(numerator: int, denominator: int) -> str:
    return format((Decimal(numerator) / Decimal(denominator)).normalize(), "f")


def _localization_runtime_sha256() -> str:
    return _canonical_sha256(
        {
            "method_id": LOCALIZATION_METHOD_ID,
            "implementation": "PRIVATE_EPHEMERAL_STDLIB_FEATURE_ANALYSIS",
            "stdlib_only": True,
            "model_required": False,
            "production_eligible": False,
        }
    )


def _alignment_runtime_sha256() -> str:
    return _canonical_sha256(
        {
            "method_id": ALIGNMENT_METHOD_ID,
            "implementation": (
                "vocal_repairer.real_fixture_candidates.estimate_log_rms_envelope_alignment"
            ),
            "stdlib_only": True,
            "model_required": False,
            "production_eligible": False,
        }
    )


def _alignment_parameters(
    *,
    sample_rate: int,
    frame_size_samples: int,
    search_lag_start_samples: int,
    search_lag_end_samples: int,
    log_floor: float,
    envelope_frame_policy: str,
    correlation_method: str,
    lag_convention: str,
    tie_break_policy: str,
) -> dict[str, object]:
    return {
        "sample_rate": sample_rate,
        "frame_size_samples": frame_size_samples,
        "frame_step_samples": frame_size_samples,
        "search_lag_start_samples": search_lag_start_samples,
        "search_lag_end_samples": search_lag_end_samples,
        "log_floor": log_floor,
        "envelope": "NATURAL_LOG_OF_NORMALIZED_PCM16_RMS",
        "envelope_frame_policy": envelope_frame_policy,
        "correlation_method": correlation_method,
        "lag_convention": lag_convention,
        "tie_break_policy": tie_break_policy,
    }


def _f0_runtime_sha256() -> str:
    return _canonical_sha256(
        {
            "extractor_id": F0_EXTRACTOR_ID,
            "extractor_version": F0_EXTRACTOR_VERSION,
            "stdlib_only": True,
            "production_eligible": False,
        }
    )


def _pcm16_payload_sha256(audio: PCM16Audio) -> str:
    samples = array("h", audio.samples)
    if sys.byteorder != "little":
        samples.byteswap()
    return sha256(samples.tobytes()).hexdigest().upper()


def _log_rms_envelope(audio: PCM16Audio, frame_size_samples: int) -> tuple[float, ...]:
    frame_count = audio.frame_count // frame_size_samples
    if frame_count < 2:
        raise ValidationError("alignment requires at least two complete envelope frames")
    result: list[float] = []
    for frame_index in range(frame_count):
        start = frame_index * frame_size_samples
        end = start + frame_size_samples
        mean_square = sum(
            (float(sample) / 32768.0) ** 2 for sample in audio.samples[start:end]
        ) / frame_size_samples
        result.append(math.log(max(math.sqrt(mean_square), ALIGNMENT_LOG_FLOOR)))
    return tuple(result)


def _pearson_correlation(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValidationError("alignment correlation inputs are not comparable")
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    left_delta = tuple(value - left_mean for value in left)
    right_delta = tuple(value - right_mean for value in right)
    denominator = math.sqrt(
        sum(value * value for value in left_delta)
        * sum(value * value for value in right_delta)
    )
    if denominator == 0.0:
        raise ValidationError("alignment correlation is undefined for a constant envelope")
    return sum(a * b for a, b in zip(left_delta, right_delta, strict=True)) / denominator


class RealPairRole(StrEnum):
    ORIGINAL_SOURCE = "ORIGINAL_SOURCE"
    CURRENT_CORRUPTED = "CURRENT_CORRUPTED"


class PairIdentityStatus(StrEnum):
    PAIR_ASSET_IDENTITY_VERIFIED = "PAIR_ASSET_IDENTITY_VERIFIED"


class Phase2FFixtureAdmissionStatus(StrEnum):
    BLOCKED_INCOMPLETE_BUNDLE = "BLOCKED_INCOMPLETE_BUNDLE"


class FormalRightsStatus(StrEnum):
    UNKNOWN = "UNKNOWN"


class AnnotationPreparationStatus(StrEnum):
    PENDING = "PENDING"


class DiagnosticEvidenceStatus(StrEnum):
    MEASURED = "MEASURED"
    NOT_EVALUATED = "NOT_EVALUATED"


@dataclass(frozen=True, slots=True)
class ExactAudioDuration:
    numerator_samples: int
    denominator_sample_rate: int
    seconds_decimal: str

    def __post_init__(self) -> None:
        _require_int(self.numerator_samples, "duration numerator", minimum=1)
        _require_int(self.denominator_sample_rate, "duration denominator", minimum=1)
        if self.denominator_sample_rate not in (44_100, 48_000):
            raise ValidationError("duration denominator must be a canonical sample rate")
        if not isinstance(self.seconds_decimal, str) or not re.fullmatch(
            r"(?:0|[1-9][0-9]*)(?:\.[0-9]*[1-9])?",
            self.seconds_decimal,
        ):
            raise ValidationError("duration decimal must use canonical non-exponent notation")
        try:
            observed = Decimal(self.seconds_decimal)
        except (InvalidOperation, TypeError) as exc:
            raise ValidationError("duration decimal is invalid") from exc
        expected = Decimal(self.numerator_samples) / Decimal(self.denominator_sample_rate)
        if observed != expected:
            raise ValidationError("duration decimal does not equal sample_count/sample_rate")
        canonical = format(expected.normalize(), "f")
        if self.seconds_decimal != canonical:
            raise ValidationError("duration decimal is not canonical")

    def to_dict(self) -> dict[str, object]:
        return {
            "numerator_samples": self.numerator_samples,
            "denominator_sample_rate": self.denominator_sample_rate,
            "seconds_decimal": self.seconds_decimal,
        }


@dataclass(frozen=True, slots=True)
class DerivedPcmReceipt:
    parent_file_sha256: str
    media_tool_profile_id: str
    media_tool_sha256: str
    transform_id: str
    channel_transform: str
    output_encoding: str
    sample_rate: int
    channels: int
    sample_count_per_channel: int
    payload_sha256: str
    canonical_wav_sha256: str
    resampled: bool = False
    persisted: bool = False

    def __post_init__(self) -> None:
        _require_sha256(self.parent_file_sha256, "derived PCM parent hash")
        _require_sha256(self.media_tool_sha256, "derived PCM media-tool hash")
        _require_sha256(self.payload_sha256, "derived PCM payload hash")
        _require_sha256(self.canonical_wav_sha256, "derived PCM canonical WAV hash")
        for value, field in (
            (self.media_tool_profile_id, "media-tool profile"),
            (self.transform_id, "transform ID"),
            (self.channel_transform, "channel transform"),
        ):
            _require_nonempty(value, field)
        if self.output_encoding != "PCM_S16LE_RAW":
            raise ValidationError("pair diagnostic PCM must use PCM_S16LE_RAW")
        _require_int(self.sample_rate, "derived PCM sample rate", minimum=1)
        _require_int(self.channels, "derived PCM channels", minimum=1)
        if self.sample_rate not in (44_100, 48_000) or self.channels != 1:
            raise ValidationError("pair diagnostic PCM must be canonical-rate mono")
        _require_int(self.sample_count_per_channel, "derived PCM sample count", minimum=1)
        _require_bool(self.resampled, "derived PCM resampled flag")
        _require_bool(self.persisted, "derived PCM persisted flag")
        if self.resampled:
            raise ValidationError("Phase 2-G pair observation cannot silently resample")
        if self.persisted:
            raise ValidationError("private derived PCM cannot be persisted in the repository")

    @property
    def receipt_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def _body(self) -> dict[str, object]:
        return {
            "parent_file_sha256": self.parent_file_sha256,
            "media_tool_profile_id": self.media_tool_profile_id,
            "media_tool_sha256": self.media_tool_sha256,
            "transform_id": self.transform_id,
            "channel_transform": self.channel_transform,
            "output_encoding": self.output_encoding,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "sample_count_per_channel": self.sample_count_per_channel,
            "payload_sha256": self.payload_sha256,
            "canonical_wav_sha256": self.canonical_wav_sha256,
            "resampled": self.resampled,
            "persisted": self.persisted,
        }

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "receipt_sha256": self.receipt_sha256}


@dataclass(frozen=True, slots=True)
class RealPairAssetIdentity:
    asset_id: str
    role: RealPairRole
    filename: str
    file_sha256: str
    byte_size: int
    container_format: str
    codec_name: str
    sample_format: str
    bits_per_raw_sample: int
    sample_rate: int
    channels: int
    sample_count_per_channel: int
    duration: ExactAudioDuration
    lossless: bool
    metadata_present: bool
    private_storage: bool
    derived_pcm: DerivedPcmReceipt

    def __post_init__(self) -> None:
        _require_identifier(self.asset_id, "asset ID")
        if not isinstance(self.role, RealPairRole):
            raise ValidationError("pair asset role is unsupported")
        _require_nonempty(self.filename, "asset filename")
        if any(marker in self.filename for marker in ("/", "\\", ":")) or self.filename in {".", ".."}:
            raise ValidationError("asset filename must be a path-free leaf name")
        _require_sha256(self.file_sha256, "asset file hash")
        _require_int(self.byte_size, "asset byte size", minimum=1)
        if self.container_format != "FLAC" or self.codec_name != "FLAC":
            raise ValidationError("Phase 2-G observed pair must remain identified as FLAC")
        _require_int(self.bits_per_raw_sample, "asset raw bit depth", minimum=1)
        if self.sample_format != "S32" or self.bits_per_raw_sample != 24:
            raise ValidationError("observed FLAC decoding metadata is inconsistent")
        _require_int(self.sample_rate, "asset sample rate", minimum=1)
        _require_int(self.channels, "asset channels", minimum=1)
        _require_int(self.sample_count_per_channel, "asset sample count", minimum=1)
        if self.sample_rate not in (44_100, 48_000) or self.channels not in (1, 2):
            raise ValidationError("pair asset sample format is unsupported")
        if not isinstance(self.duration, ExactAudioDuration):
            raise ValidationError("asset duration must be sample-exact")
        if self.sample_count_per_channel != self.duration.numerator_samples:
            raise ValidationError("asset duration and sample count differ")
        if self.sample_rate != self.duration.denominator_sample_rate:
            raise ValidationError("asset duration and sample rate differ")
        _require_bool(self.lossless, "asset lossless flag")
        _require_bool(self.metadata_present, "asset metadata-present flag")
        _require_bool(self.private_storage, "asset private-storage flag")
        if not self.lossless or not self.private_storage:
            raise ValidationError("observed pair must remain lossless and private")
        if not isinstance(self.derived_pcm, DerivedPcmReceipt):
            raise ValidationError("asset derived PCM receipt is invalid")
        if self.derived_pcm.parent_file_sha256 != self.file_sha256:
            raise ValidationError("derived PCM is not bound to its source file")
        if (
            self.derived_pcm.sample_rate != self.sample_rate
            or self.derived_pcm.sample_count_per_channel != self.sample_count_per_channel
        ):
            raise ValidationError("derived PCM changed the source sample timeline")

    def to_dict(self) -> dict[str, object]:
        return {
            "asset_id": self.asset_id,
            "role": self.role.value,
            "filename": self.filename,
            "file_sha256": self.file_sha256,
            "byte_size": self.byte_size,
            "container_format": self.container_format,
            "codec_name": self.codec_name,
            "sample_format": self.sample_format,
            "bits_per_raw_sample": self.bits_per_raw_sample,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "sample_count_per_channel": self.sample_count_per_channel,
            "duration": self.duration.to_dict(),
            "lossless": self.lossless,
            "metadata_present": self.metadata_present,
            "private_storage": self.private_storage,
            "derived_pcm": self.derived_pcm.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PairAlignmentObservation:
    sample_rate_match: bool
    sample_count_match: bool
    duration_match: bool
    channel_count_match: bool
    resampling_required: bool
    time_stretch_required: bool
    channel_normalization_required: bool
    channel_normalization_policy: str
    acoustic_alignment_status: str
    method_id: str
    original_derived_pcm_receipt_sha256: str
    current_derived_pcm_receipt_sha256: str
    runtime_sha256: str
    runtime_identity_semantics: str
    parameters_sha256: str
    sample_rate: int
    frame_size_samples: int
    search_lag_start_samples: int
    search_lag_end_samples: int
    log_floor: float
    envelope_frame_policy: str
    correlation_method: str
    lag_convention: str
    tie_break_policy: str
    zero_lag_correlation: float
    best_correlation: float
    current_corrupted_delay_samples: int
    estimate_is_ground_truth: bool

    def __post_init__(self) -> None:
        for value, field in (
            (self.sample_rate_match, "sample-rate match flag"),
            (self.sample_count_match, "sample-count match flag"),
            (self.duration_match, "duration match flag"),
            (self.channel_count_match, "channel-count match flag"),
            (self.resampling_required, "resampling-required flag"),
            (self.time_stretch_required, "time-stretch-required flag"),
            (self.channel_normalization_required, "channel-normalization-required flag"),
            (self.estimate_is_ground_truth, "alignment ground-truth flag"),
        ):
            _require_bool(value, field)
        if not (self.sample_rate_match and self.sample_count_match and self.duration_match):
            raise ValidationError("pair must share one structural sample timeline")
        if self.channel_count_match or not self.channel_normalization_required:
            raise ValidationError("stereo/mono pair requires explicit channel normalization")
        if self.resampling_required or self.time_stretch_required:
            raise ValidationError("matching timelines cannot require resampling or time stretch")
        if self.channel_normalization_policy != "EXPLICIT_ROLE_SPECIFIC_MONO_TRANSFORM":
            raise ValidationError("channel normalization policy is not explicit")
        if self.acoustic_alignment_status != "COARSE_ALGORITHMIC_ESTIMATE":
            raise ValidationError("acoustic alignment must remain a coarse estimate")
        if self.method_id != ALIGNMENT_METHOD_ID:
            raise ValidationError("alignment method is unsupported")
        for value, field in (
            (self.original_derived_pcm_receipt_sha256, "Original Source alignment receipt hash"),
            (self.current_derived_pcm_receipt_sha256, "Current Corrupted alignment receipt hash"),
            (self.runtime_sha256, "alignment runtime hash"),
            (self.parameters_sha256, "alignment parameter hash"),
        ):
            _require_sha256(value, field)
        if self.original_derived_pcm_receipt_sha256 == self.current_derived_pcm_receipt_sha256:
            raise ValidationError("alignment requires two distinct derived PCM receipts")
        if self.runtime_identity_semantics != ALIGNMENT_RUNTIME_IDENTITY_SEMANTICS:
            raise ValidationError("alignment runtime identity semantics are unsupported")
        if self.runtime_sha256 != _alignment_runtime_sha256():
            raise ValidationError("alignment runtime identity is not the qualified implementation")
        _require_int(self.sample_rate, "alignment sample rate", minimum=1)
        _require_int(self.frame_size_samples, "alignment frame size", minimum=1)
        _require_int(self.search_lag_start_samples, "alignment search start")
        _require_int(self.search_lag_end_samples, "alignment search end")
        _require_int(self.current_corrupted_delay_samples, "alignment delay")
        if self.sample_rate not in (44_100, 48_000):
            raise ValidationError("alignment sample rate is unsupported")
        if self.frame_size_samples != self.sample_rate // 100:
            raise ValidationError("alignment frame size must be exactly 10 milliseconds")
        if (
            self.search_lag_start_samples != -self.sample_rate
            or self.search_lag_end_samples != self.sample_rate
        ):
            raise ValidationError("alignment search must remain exactly plus or minus one second")
        if self.search_lag_start_samples >= self.search_lag_end_samples:
            raise ValidationError("alignment search grid is invalid")
        if any(
            value % self.frame_size_samples
            for value in (
                self.search_lag_start_samples,
                self.search_lag_end_samples,
                self.current_corrupted_delay_samples,
            )
        ):
            raise ValidationError("alignment lags must remain on the envelope frame grid")
        if not self.search_lag_start_samples <= self.current_corrupted_delay_samples <= self.search_lag_end_samples:
            raise ValidationError("alignment estimate is outside its search range")
        _require_finite(self.log_floor, "alignment log floor")
        if self.log_floor != ALIGNMENT_LOG_FLOOR:
            raise ValidationError("alignment log floor is unsupported")
        if self.envelope_frame_policy != ALIGNMENT_ENVELOPE_FRAME_POLICY:
            raise ValidationError("alignment envelope frame policy is unsupported")
        if self.correlation_method != ALIGNMENT_CORRELATION_METHOD:
            raise ValidationError("alignment correlation method is unsupported")
        if self.lag_convention != ALIGNMENT_LAG_CONVENTION:
            raise ValidationError("alignment lag convention is unsupported")
        if self.tie_break_policy != ALIGNMENT_TIE_BREAK_POLICY:
            raise ValidationError("alignment tie-break policy is unsupported")
        expected_parameters_sha256 = _canonical_sha256(
            _alignment_parameters(
                sample_rate=self.sample_rate,
                frame_size_samples=self.frame_size_samples,
                search_lag_start_samples=self.search_lag_start_samples,
                search_lag_end_samples=self.search_lag_end_samples,
                log_floor=self.log_floor,
                envelope_frame_policy=self.envelope_frame_policy,
                correlation_method=self.correlation_method,
                lag_convention=self.lag_convention,
                tie_break_policy=self.tie_break_policy,
            )
        )
        if self.parameters_sha256 != expected_parameters_sha256:
            raise ValidationError("alignment parameter hash does not match its declared parameters")
        _require_finite(self.zero_lag_correlation, "zero-lag correlation")
        _require_finite(self.best_correlation, "best correlation")
        if not (-1.0 <= self.zero_lag_correlation <= 1.0 and -1.0 <= self.best_correlation <= 1.0):
            raise ValidationError("alignment correlation is outside [-1, 1]")
        if self.best_correlation < self.zero_lag_correlation:
            raise ValidationError("best alignment correlation is not the observed maximum")
        if self.estimate_is_ground_truth:
            raise ValidationError("algorithmic acoustic alignment cannot become ground truth")

    @property
    def observation_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def _body(self) -> dict[str, object]:
        return {
            "sample_rate_match": self.sample_rate_match,
            "sample_count_match": self.sample_count_match,
            "duration_match": self.duration_match,
            "channel_count_match": self.channel_count_match,
            "resampling_required": self.resampling_required,
            "time_stretch_required": self.time_stretch_required,
            "channel_normalization_required": self.channel_normalization_required,
            "channel_normalization_policy": self.channel_normalization_policy,
            "acoustic_alignment_status": self.acoustic_alignment_status,
            "method_id": self.method_id,
            "original_derived_pcm_receipt_sha256": self.original_derived_pcm_receipt_sha256,
            "current_derived_pcm_receipt_sha256": self.current_derived_pcm_receipt_sha256,
            "runtime_sha256": self.runtime_sha256,
            "runtime_identity_semantics": self.runtime_identity_semantics,
            "parameters_sha256": self.parameters_sha256,
            "sample_rate": self.sample_rate,
            "frame_size_samples": self.frame_size_samples,
            "search_lag_start_samples": self.search_lag_start_samples,
            "search_lag_end_samples": self.search_lag_end_samples,
            "parameters": _alignment_parameters(
                sample_rate=self.sample_rate,
                frame_size_samples=self.frame_size_samples,
                search_lag_start_samples=self.search_lag_start_samples,
                search_lag_end_samples=self.search_lag_end_samples,
                log_floor=self.log_floor,
                envelope_frame_policy=self.envelope_frame_policy,
                correlation_method=self.correlation_method,
                lag_convention=self.lag_convention,
                tie_break_policy=self.tie_break_policy,
            ),
            "zero_lag_correlation": self.zero_lag_correlation,
            "best_correlation": self.best_correlation,
            "current_corrupted_delay_samples": self.current_corrupted_delay_samples,
            "estimate_is_ground_truth": self.estimate_is_ground_truth,
        }

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "observation_sha256": self.observation_sha256}


def estimate_log_rms_envelope_alignment(
    original_source: PCM16Audio,
    current_corrupted: PCM16Audio,
    *,
    original_receipt: DerivedPcmReceipt,
    current_receipt: DerivedPcmReceipt,
) -> PairAlignmentObservation:
    """Estimate one coarse delay from allowlisted, already-derived mono PCM.

    No file, process, model, network, or CUDA access occurs here. Positive lag means
    CURRENT_CORRUPTED is delayed relative to ORIGINAL_SOURCE. The result remains an
    algorithmic observation and never becomes an annotation or ground truth.
    """

    if not isinstance(original_source, PCM16Audio) or not isinstance(current_corrupted, PCM16Audio):
        raise ValidationError("alignment inputs must be PCM16Audio")
    if original_source.channels != 1 or current_corrupted.channels != 1:
        raise ValidationError("alignment inputs must be explicit mono derivatives")
    if (
        original_source.sample_rate != current_corrupted.sample_rate
        or original_source.frame_count != current_corrupted.frame_count
    ):
        raise ValidationError("alignment inputs must share one structural sample timeline")
    for audio, receipt, role in (
        (original_source, original_receipt, "Original Source"),
        (current_corrupted, current_receipt, "Current Corrupted"),
    ):
        if not isinstance(receipt, DerivedPcmReceipt):
            raise ValidationError(f"{role} alignment receipt is invalid")
        if (
            receipt.sample_rate != audio.sample_rate
            or receipt.channels != audio.channels
            or receipt.sample_count_per_channel != audio.frame_count
            or receipt.payload_sha256 != _pcm16_payload_sha256(audio)
        ):
            raise ValidationError(f"{role} alignment PCM does not match its receipt")

    sample_rate = original_source.sample_rate
    frame_size_samples = sample_rate // 100
    original_envelope = _log_rms_envelope(original_source, frame_size_samples)
    current_envelope = _log_rms_envelope(current_corrupted, frame_size_samples)
    maximum_lag_frames = sample_rate // frame_size_samples

    correlations: list[tuple[int, float]] = []
    for lag_frames in range(-maximum_lag_frames, maximum_lag_frames + 1):
        if lag_frames < 0:
            left = original_envelope[-lag_frames:]
            right = current_envelope[: len(current_envelope) + lag_frames]
        elif lag_frames > 0:
            left = original_envelope[: len(original_envelope) - lag_frames]
            right = current_envelope[lag_frames:]
        else:
            left = original_envelope
            right = current_envelope
        correlations.append((lag_frames, _pearson_correlation(left, right)))

    zero_lag_correlation = next(value for lag, value in correlations if lag == 0)
    best_lag_frames, best_correlation = min(
        correlations,
        key=lambda item: (-item[1], abs(item[0]), item[0]),
    )
    parameters = _alignment_parameters(
        sample_rate=sample_rate,
        frame_size_samples=frame_size_samples,
        search_lag_start_samples=-sample_rate,
        search_lag_end_samples=sample_rate,
        log_floor=ALIGNMENT_LOG_FLOOR,
        envelope_frame_policy=ALIGNMENT_ENVELOPE_FRAME_POLICY,
        correlation_method=ALIGNMENT_CORRELATION_METHOD,
        lag_convention=ALIGNMENT_LAG_CONVENTION,
        tie_break_policy=ALIGNMENT_TIE_BREAK_POLICY,
    )
    return PairAlignmentObservation(
        sample_rate_match=True,
        sample_count_match=True,
        duration_match=True,
        channel_count_match=False,
        resampling_required=False,
        time_stretch_required=False,
        channel_normalization_required=True,
        channel_normalization_policy="EXPLICIT_ROLE_SPECIFIC_MONO_TRANSFORM",
        acoustic_alignment_status="COARSE_ALGORITHMIC_ESTIMATE",
        method_id=ALIGNMENT_METHOD_ID,
        original_derived_pcm_receipt_sha256=original_receipt.receipt_sha256,
        current_derived_pcm_receipt_sha256=current_receipt.receipt_sha256,
        runtime_sha256=_alignment_runtime_sha256(),
        runtime_identity_semantics=ALIGNMENT_RUNTIME_IDENTITY_SEMANTICS,
        parameters_sha256=_canonical_sha256(parameters),
        sample_rate=sample_rate,
        frame_size_samples=frame_size_samples,
        search_lag_start_samples=-sample_rate,
        search_lag_end_samples=sample_rate,
        log_floor=ALIGNMENT_LOG_FLOOR,
        envelope_frame_policy=ALIGNMENT_ENVELOPE_FRAME_POLICY,
        correlation_method=ALIGNMENT_CORRELATION_METHOD,
        lag_convention=ALIGNMENT_LAG_CONVENTION,
        tie_break_policy=ALIGNMENT_TIE_BREAK_POLICY,
        zero_lag_correlation=zero_lag_correlation,
        best_correlation=best_correlation,
        current_corrupted_delay_samples=best_lag_frames * frame_size_samples,
        estimate_is_ground_truth=False,
    )


@dataclass(frozen=True, slots=True)
class AnnotationPreparation:
    status: AnnotationPreparationStatus
    declared_lyrics: str
    user_reported_issue: str
    problem_instance_count: str
    semantic_span: None = None
    coarse_phone_span: None = None
    acoustic_contamination_span: None = None
    stable_left_anchor: None = None
    stable_right_anchor: None = None
    blend_span: None = None
    finalized: bool = False
    ground_truth_claim: str = "NONE"

    def __post_init__(self) -> None:
        if self.status is not AnnotationPreparationStatus.PENDING:
            raise ValidationError("real pair annotation must remain PENDING")
        _require_nonempty(self.declared_lyrics, "declared lyrics")
        _require_nonempty(self.user_reported_issue, "user-reported issue")
        if self.problem_instance_count != "UNKNOWN":
            raise ValidationError("problem count cannot be inferred from the two recordings")
        if any(
            value is not None
            for value in (
                self.semantic_span,
                self.coarse_phone_span,
                self.acoustic_contamination_span,
                self.stable_left_anchor,
                self.stable_right_anchor,
                self.blend_span,
            )
        ):
            raise ValidationError("pending annotation cannot contain guessed sample spans")
        _require_bool(self.finalized, "annotation finalized flag")
        if self.finalized or self.ground_truth_claim != "NONE":
            raise ValidationError("pending annotation cannot claim finalized ground truth")

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "declared_lyrics": self.declared_lyrics,
            "user_reported_issue": self.user_reported_issue,
            "problem_instance_count": self.problem_instance_count,
            "semantic_span": self.semantic_span,
            "coarse_phone_span": self.coarse_phone_span,
            "acoustic_contamination_span": self.acoustic_contamination_span,
            "stable_left_anchor": self.stable_left_anchor,
            "stable_right_anchor": self.stable_right_anchor,
            "blend_span": self.blend_span,
            "finalized": self.finalized,
            "ground_truth_claim": self.ground_truth_claim,
        }


@dataclass(frozen=True, slots=True)
class PairSafetyGates:
    identity_registration_permitted: bool = True
    annotation_preparation_permitted: bool = True
    private_model_free_pair_diagnostic_permitted: bool = True
    formal_fixture_admission_permitted: bool = False
    boundary_evaluation_permitted: bool = False
    real_repair_benchmark_admission_permitted: bool = False
    calibration_permitted: bool = False
    threshold_fitting_permitted: bool = False
    model_inference_permitted: bool = False
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False
    load_authority: str = "DENIED"
    network_isolation: str = "PARTIAL_BLOCKED"
    phase_2a10_blocker: str = "PHASE_2A10_BLOCKER_NETWORK_ISOLATION"

    def __post_init__(self) -> None:
        for value, field in (
            (self.identity_registration_permitted, "identity-registration gate"),
            (self.annotation_preparation_permitted, "annotation-preparation gate"),
            (
                self.private_model_free_pair_diagnostic_permitted,
                "private model-free diagnostic gate",
            ),
            (self.formal_fixture_admission_permitted, "formal fixture-admission gate"),
            (self.boundary_evaluation_permitted, "boundary-evaluation gate"),
            (
                self.real_repair_benchmark_admission_permitted,
                "real repair benchmark-admission gate",
            ),
            (self.calibration_permitted, "calibration gate"),
            (self.threshold_fitting_permitted, "threshold-fitting gate"),
            (self.model_inference_permitted, "model-inference gate"),
            (self.checkpoint_loading_permitted, "checkpoint-loading gate"),
            (self.production_approved, "production-approval gate"),
        ):
            _require_bool(value, field)
        if not (
            self.identity_registration_permitted
            and self.annotation_preparation_permitted
            and self.private_model_free_pair_diagnostic_permitted
        ):
            raise ValidationError("Phase 2-G must allow only its bounded preparation and diagnostic work")
        if any(
            (
                self.formal_fixture_admission_permitted,
                self.boundary_evaluation_permitted,
                self.real_repair_benchmark_admission_permitted,
                self.calibration_permitted,
                self.threshold_fitting_permitted,
                self.model_inference_permitted,
                self.checkpoint_loading_permitted,
                self.production_approved,
            )
        ):
            raise ValidationError("incomplete pair cannot open a production or benchmark gate")
        if (
            self.load_authority != "DENIED"
            or self.network_isolation != "PARTIAL_BLOCKED"
            or self.phase_2a10_blocker != "PHASE_2A10_BLOCKER_NETWORK_ISOLATION"
        ):
            raise ValidationError("existing production/network gates must remain closed")

    def to_dict(self) -> dict[str, object]:
        return {
            "identity_registration_permitted": self.identity_registration_permitted,
            "annotation_preparation_permitted": self.annotation_preparation_permitted,
            "private_model_free_pair_diagnostic_permitted": self.private_model_free_pair_diagnostic_permitted,
            "formal_fixture_admission_permitted": self.formal_fixture_admission_permitted,
            "boundary_evaluation_permitted": self.boundary_evaluation_permitted,
            "real_repair_benchmark_admission_permitted": self.real_repair_benchmark_admission_permitted,
            "calibration_permitted": self.calibration_permitted,
            "threshold_fitting_permitted": self.threshold_fitting_permitted,
            "model_inference_permitted": self.model_inference_permitted,
            "checkpoint_loading_permitted": self.checkpoint_loading_permitted,
            "production_approved": self.production_approved,
            "load_authority": self.load_authority,
            "network_isolation": self.network_isolation,
            "phase_2a10_blocker": self.phase_2a10_blocker,
        }


@dataclass(frozen=True, slots=True)
class RealFixturePairCandidate:
    fixture_candidate_id: str
    intended_fixture_id: str
    recording_id: str
    fixture_version: str
    display_name: str
    assets: tuple[RealPairAssetIdentity, ...]
    alignment: PairAlignmentObservation
    annotation_preparation: AnnotationPreparation
    created_at: str
    pair_identity_status: PairIdentityStatus = PairIdentityStatus.PAIR_ASSET_IDENTITY_VERIFIED
    phase2f_fixture_admission_status: Phase2FFixtureAdmissionStatus = (
        Phase2FFixtureAdmissionStatus.BLOCKED_INCOMPLETE_BUNDLE
    )
    relationship_type: str = "USER_CONFIRMED_RVC_BEFORE_AFTER"
    role_assignment_authority: str = "USER_EXPLICIT_CONFIRMATION"
    original_source_is_clean_target: bool = False
    clean_target_audio: str = "NOT_PROVIDED"
    corrected_guide_audio: str = "NOT_PROVIDED"
    candidate_output_audio: str = "NOT_PROVIDED"
    private_local_analysis_authority: str = "USER_EXPLICIT_AUTHORIZATION"
    formal_rights_status: FormalRightsStatus = FormalRightsStatus.UNKNOWN
    redistribution_permitted: bool = False
    repository_audio_storage_permitted: bool = False
    repository_detailed_trajectory_storage_permitted: bool = False
    calibration_eligibility: str = "INELIGIBLE"
    gates: PairSafetyGates = PairSafetyGates()
    blocker_codes: tuple[str, ...] = (
        "CLEAN_TARGET_AUDIO_NOT_PROVIDED",
        "CORRECTED_GUIDE_NOT_PROVIDED",
        "RIGHTS_PROVENANCE_NOT_VERIFIED",
        "FINALIZED_HUMAN_ANNOTATION_NOT_PROVIDED",
        "REPAIRED_CANDIDATE_NOT_PROVIDED",
    )

    def __post_init__(self) -> None:
        _require_identifier(self.fixture_candidate_id, "fixture candidate ID")
        _require_identifier(self.intended_fixture_id, "intended fixture ID")
        _require_identifier(self.recording_id, "recording ID")
        _require_nonempty(self.fixture_version, "fixture version")
        _require_nonempty(self.display_name, "display name")
        _require_timestamp(self.created_at, "creation timestamp")
        if not isinstance(self.assets, tuple) or any(
            not isinstance(asset, RealPairAssetIdentity) for asset in self.assets
        ):
            raise ValidationError("real fixture candidate assets must be an immutable identity tuple")
        if len(self.assets) != 2:
            raise ValidationError("real fixture candidate requires exactly two explicitly allowed assets")
        expected_order = (RealPairRole.ORIGINAL_SOURCE, RealPairRole.CURRENT_CORRUPTED)
        if tuple(asset.role for asset in self.assets) != expected_order:
            raise ValidationError(
                "real fixture candidate assets must be ordered Original Source then Current Corrupted"
            )
        if len({asset.asset_id for asset in self.assets}) != 2 or len({asset.file_sha256 for asset in self.assets}) != 2:
            raise ValidationError("real fixture candidate assets must have distinct identities")
        original, current = self.assets
        if not (
            original.sample_rate == current.sample_rate
            and original.sample_count_per_channel == current.sample_count_per_channel
            and original.duration == current.duration
        ):
            raise ValidationError("pair candidate structural timeline differs")
        if original.channels == current.channels:
            raise ValidationError("recorded Phase 2-G pair must preserve its observed channel mismatch")
        if not isinstance(self.alignment, PairAlignmentObservation):
            raise ValidationError("pair alignment observation is invalid")
        if (
            self.alignment.sample_rate != original.sample_rate
            or self.alignment.original_derived_pcm_receipt_sha256
            != original.derived_pcm.receipt_sha256
            or self.alignment.current_derived_pcm_receipt_sha256
            != current.derived_pcm.receipt_sha256
        ):
            raise ValidationError("pair alignment is not bound to the registered derived PCM receipts")
        if not isinstance(self.annotation_preparation, AnnotationPreparation):
            raise ValidationError("pair annotation preparation is invalid")
        if self.pair_identity_status is not PairIdentityStatus.PAIR_ASSET_IDENTITY_VERIFIED:
            raise ValidationError("pair candidate identity state is unsupported")
        if self.phase2f_fixture_admission_status is not Phase2FFixtureAdmissionStatus.BLOCKED_INCOMPLETE_BUNDLE:
            raise ValidationError("incomplete pair cannot enter the Phase 2-F admitted-fixture state")
        if self.relationship_type != "USER_CONFIRMED_RVC_BEFORE_AFTER":
            raise ValidationError("pair relationship must be explicitly user-confirmed")
        if self.role_assignment_authority != "USER_EXPLICIT_CONFIRMATION":
            raise ValidationError("pair roles cannot be inferred from filenames")
        for value, field in (
            (self.original_source_is_clean_target, "Original Source clean-target flag"),
            (self.redistribution_permitted, "redistribution permission"),
            (self.repository_audio_storage_permitted, "repository audio-storage permission"),
            (
                self.repository_detailed_trajectory_storage_permitted,
                "repository detailed-trajectory permission",
            ),
        ):
            _require_bool(value, field)
        if self.original_source_is_clean_target:
            raise ValidationError("Original Source cannot be promoted to clean target")
        if any(
            value != "NOT_PROVIDED"
            for value in (self.clean_target_audio, self.corrected_guide_audio, self.candidate_output_audio)
        ):
            raise ValidationError("missing target/guide/Candidate assets cannot be invented")
        if (
            self.private_local_analysis_authority != "USER_EXPLICIT_AUTHORIZATION"
            or self.formal_rights_status is not FormalRightsStatus.UNKNOWN
            or self.redistribution_permitted
            or self.repository_audio_storage_permitted
            or self.repository_detailed_trajectory_storage_permitted
        ):
            raise ValidationError("private analysis authority cannot be promoted to formal redistribution rights")
        if self.calibration_eligibility != "INELIGIBLE":
            raise ValidationError("incomplete pair cannot be calibration eligible")
        if not isinstance(self.gates, PairSafetyGates):
            raise ValidationError("pair safety gates are invalid")
        if not isinstance(self.blocker_codes, tuple) or any(
            not isinstance(code, str) or not code for code in self.blocker_codes
        ):
            raise ValidationError("pair blocker codes must be an immutable non-empty string tuple")
        if not self.blocker_codes or len(self.blocker_codes) != len(set(self.blocker_codes)):
            raise ValidationError("pair blocker codes must be non-empty and unique")

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": PAIR_CANDIDATE_SCHEMA_VERSION,
            "fixture_candidate_id": self.fixture_candidate_id,
            "intended_fixture_id": self.intended_fixture_id,
            "recording_id": self.recording_id,
            "fixture_version": self.fixture_version,
            "display_name": self.display_name,
            "scope_policy": {
                "selection_mode": "EXPLICIT_USER_ALLOWLIST_ONLY",
                "expected_asset_count": 2,
                "directory_enumeration_permitted": False,
                "out_of_scope_asset_access_permitted": False,
            },
            "assets": [asset.to_dict() for asset in self.assets],
            "pair_relationship": {
                "relationship_type": self.relationship_type,
                "role_assignment_authority": self.role_assignment_authority,
                "original_source_asset_id": next(
                    asset.asset_id for asset in self.assets if asset.role is RealPairRole.ORIGINAL_SOURCE
                ),
                "current_corrupted_asset_id": next(
                    asset.asset_id for asset in self.assets if asset.role is RealPairRole.CURRENT_CORRUPTED
                ),
                "original_source_is_clean_target": self.original_source_is_clean_target,
            },
            "alignment": self.alignment.to_dict(),
            "annotation_preparation": self.annotation_preparation.to_dict(),
            "pair_identity_status": self.pair_identity_status.value,
            "phase2f_fixture_admission_status": self.phase2f_fixture_admission_status.value,
            "clean_target_audio": self.clean_target_audio,
            "corrected_guide_audio": self.corrected_guide_audio,
            "candidate_output_audio": self.candidate_output_audio,
            "rights": {
                "private_local_analysis_authority": self.private_local_analysis_authority,
                "formal_rights_status": self.formal_rights_status.value,
                "redistribution_permitted": self.redistribution_permitted,
                "repository_audio_storage_permitted": self.repository_audio_storage_permitted,
                "repository_detailed_trajectory_storage_permitted": (
                    self.repository_detailed_trajectory_storage_permitted
                ),
            },
            "calibration_eligibility": self.calibration_eligibility,
            "blocker_codes": list(self.blocker_codes),
            "created_at": self.created_at,
            "gates": self.gates.to_dict(),
        }

    @property
    def record_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "record_sha256": self.record_sha256}


@dataclass(frozen=True, slots=True)
class PairwiseF0Diagnostic:
    diagnostic_id: str
    fixture_candidate_id: str
    pair_record_sha256: str
    original_source_file_sha256: str
    current_corrupted_file_sha256: str
    original_derived_pcm_receipt_sha256: str
    current_derived_pcm_receipt_sha256: str
    alignment_observation_sha256: str
    sample_rate: int
    reference_start_sample: int
    observed_start_sample: int
    overlap_sample_count: int
    frame_count: int
    original_f0_payload_sha256: str
    current_f0_payload_sha256: str
    original_vuv_payload_sha256: str
    current_vuv_payload_sha256: str
    original_voiced_frame_count: int
    current_voiced_frame_count: int
    shared_voiced_frame_count: int
    shared_voiced_coverage: float
    mean_absolute_error_cents: float | None
    contour_similarity: float | None
    invalid_frame_count: int
    vuv_mismatch_rate: float | None
    extractor_id: str
    extractor_version: str
    runtime_sha256: str
    parameters_sha256: str
    created_at: str
    pair: InitVar[RealFixturePairCandidate]

    def __post_init__(self, pair: RealFixturePairCandidate) -> None:
        _require_identifier(self.diagnostic_id, "diagnostic ID")
        _require_identifier(self.fixture_candidate_id, "fixture candidate ID")
        for value, field in (
            (self.pair_record_sha256, "pair record hash"),
            (self.original_source_file_sha256, "Original Source file hash"),
            (self.current_corrupted_file_sha256, "Current Corrupted file hash"),
            (self.original_derived_pcm_receipt_sha256, "Original Source derived PCM receipt hash"),
            (self.current_derived_pcm_receipt_sha256, "Current Corrupted derived PCM receipt hash"),
            (self.alignment_observation_sha256, "alignment observation hash"),
            (self.original_f0_payload_sha256, "Original Source F0 payload hash"),
            (self.current_f0_payload_sha256, "Current Corrupted F0 payload hash"),
            (self.original_vuv_payload_sha256, "Original Source VUV payload hash"),
            (self.current_vuv_payload_sha256, "Current Corrupted VUV payload hash"),
            (self.runtime_sha256, "extractor runtime hash"),
            (self.parameters_sha256, "extractor parameter hash"),
        ):
            _require_sha256(value, field)
        if self.original_source_file_sha256 == self.current_corrupted_file_sha256:
            raise ValidationError("pairwise diagnostic requires distinct source recordings")
        _require_int(self.sample_rate, "pairwise F0 sample rate", minimum=1)
        if self.sample_rate not in (44_100, 48_000):
            raise ValidationError("pairwise F0 sample rate is unsupported")
        for value, field in (
            (self.reference_start_sample, "reference start"),
            (self.observed_start_sample, "observed start"),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValidationError(f"{field} must be a non-negative sample")
        for value, field in (
            (self.overlap_sample_count, "overlap sample count"),
            (self.frame_count, "F0 frame count"),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValidationError(f"{field} must be positive")
        for value, field in (
            (self.original_voiced_frame_count, "Original Source voiced frames"),
            (self.current_voiced_frame_count, "Current Corrupted voiced frames"),
            (self.shared_voiced_frame_count, "shared voiced frames"),
            (self.invalid_frame_count, "invalid frame count"),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= self.frame_count:
                raise ValidationError(f"{field} is outside the F0 frame grid")
        if self.shared_voiced_frame_count > min(
            self.original_voiced_frame_count,
            self.current_voiced_frame_count,
        ):
            raise ValidationError("shared voiced frames exceed one input's voiced coverage")
        _require_finite(self.shared_voiced_coverage, "shared voiced coverage")
        if not math.isclose(
            self.shared_voiced_coverage,
            self.shared_voiced_frame_count / self.frame_count,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValidationError("shared voiced coverage does not match frame counts")
        for value, field in (
            (self.mean_absolute_error_cents, "mean absolute F0 error"),
            (self.contour_similarity, "F0 contour similarity"),
            (self.vuv_mismatch_rate, "VUV mismatch rate"),
        ):
            if value is not None:
                _require_finite(value, field)
        if self.mean_absolute_error_cents is not None and self.mean_absolute_error_cents < 0:
            raise ValidationError("mean absolute F0 error cannot be negative")
        if self.contour_similarity is not None and not -1.0 <= self.contour_similarity <= 1.0:
            raise ValidationError("F0 contour similarity is outside [-1, 1]")
        if self.vuv_mismatch_rate is not None and not 0.0 <= self.vuv_mismatch_rate <= 1.0:
            raise ValidationError("VUV mismatch rate is outside [0, 1]")
        _require_nonempty(self.extractor_id, "extractor ID")
        _require_nonempty(self.extractor_version, "extractor version")
        _require_timestamp(self.created_at, "diagnostic timestamp")
        if self.extractor_id != F0_EXTRACTOR_ID or self.extractor_version != F0_EXTRACTOR_VERSION:
            raise ValidationError("pairwise F0 extractor identity is unsupported")
        if self.runtime_sha256 != _f0_runtime_sha256():
            raise ValidationError("pairwise F0 runtime identity is not the qualified extractor")
        if self.parameters_sha256 != _canonical_sha256(F0_EXTRACTOR_PARAMETERS):
            raise ValidationError("pairwise F0 parameter hash does not match the qualified profile")
        self._validate_against_pair(pair)

    def _validate_against_pair(self, pair: RealFixturePairCandidate) -> None:
        if not isinstance(pair, RealFixturePairCandidate):
            raise ValidationError("pairwise F0 diagnostic requires its validated real pair")
        original, current = pair.assets
        expected_delay = pair.alignment.current_corrupted_delay_samples
        expected_reference_start = max(0, -expected_delay)
        expected_observed_start = max(0, expected_delay)
        expected_overlap = min(
            original.sample_count_per_channel - expected_reference_start,
            current.sample_count_per_channel - expected_observed_start,
        )
        if expected_overlap < 1:
            raise ValidationError("pair alignment leaves no F0 comparison overlap")
        hop_samples = pair.alignment.sample_rate // 100
        expected_frame_count = (expected_overlap + hop_samples - 1) // hop_samples
        bindings = (
            (self.fixture_candidate_id, pair.fixture_candidate_id),
            (self.pair_record_sha256, pair.record_sha256),
            (self.original_source_file_sha256, original.file_sha256),
            (self.current_corrupted_file_sha256, current.file_sha256),
            (
                self.original_derived_pcm_receipt_sha256,
                original.derived_pcm.receipt_sha256,
            ),
            (
                self.current_derived_pcm_receipt_sha256,
                current.derived_pcm.receipt_sha256,
            ),
            (self.alignment_observation_sha256, pair.alignment.observation_sha256),
            (self.sample_rate, original.sample_rate),
            (self.reference_start_sample, expected_reference_start),
            (self.observed_start_sample, expected_observed_start),
            (self.overlap_sample_count, expected_overlap),
            (self.frame_count, expected_frame_count),
        )
        if any(observed != expected for observed, expected in bindings):
            raise ValidationError("pairwise F0 diagnostic is not bound to the supplied real pair")
        if not pair.gates.private_model_free_pair_diagnostic_permitted:
            raise ValidationError("pair does not permit a private model-free diagnostic")

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": PAIR_F0_SCHEMA_VERSION,
            "diagnostic_id": self.diagnostic_id,
            "fixture_candidate_id": self.fixture_candidate_id,
            "pair_record_sha256": self.pair_record_sha256,
            "comparison_kind": "ORIGINAL_SOURCE_VS_CURRENT_CORRUPTED_PRE_REPAIR_DIAGNOSTIC",
            "reference_role": RealPairRole.ORIGINAL_SOURCE.value,
            "observed_role": RealPairRole.CURRENT_CORRUPTED.value,
            "repair_candidate": False,
            "clean_target": False,
            "ground_truth": False,
            "status": DiagnosticEvidenceStatus.MEASURED.value,
            "calibration_status": "UNCALIBRATED",
            "pass_claim": "NONE",
            "production_eligible": False,
            "source_identity": {
                "original_source_file_sha256": self.original_source_file_sha256,
                "current_corrupted_file_sha256": self.current_corrupted_file_sha256,
                "original_derived_pcm_receipt_sha256": self.original_derived_pcm_receipt_sha256,
                "current_derived_pcm_receipt_sha256": self.current_derived_pcm_receipt_sha256,
                "alignment_observation_sha256": self.alignment_observation_sha256,
            },
            "observation_window": {
                "sample_rate": self.sample_rate,
                "reference_start_sample": self.reference_start_sample,
                "observed_start_sample": self.observed_start_sample,
                "overlap_sample_count": self.overlap_sample_count,
            },
            "private_detail_policy": {
                "detailed_vectors_persisted": False,
                "storage": "PRIVATE_EPHEMERAL_NOT_PERSISTED",
                "repository_contains_aggregate_and_payload_hashes_only": True,
            },
            "aggregation": {
                "parameters_sha256": _canonical_sha256(F0_DIAGNOSTIC_AGGREGATION),
                **F0_DIAGNOSTIC_AGGREGATION,
            },
            "observations": {
                "frame_count": self.frame_count,
                "original_f0_payload_sha256": self.original_f0_payload_sha256,
                "current_f0_payload_sha256": self.current_f0_payload_sha256,
                "original_vuv_payload_sha256": self.original_vuv_payload_sha256,
                "current_vuv_payload_sha256": self.current_vuv_payload_sha256,
                "original_voiced_frame_count": self.original_voiced_frame_count,
                "current_voiced_frame_count": self.current_voiced_frame_count,
                "shared_voiced_frame_count": self.shared_voiced_frame_count,
                "shared_voiced_coverage": self.shared_voiced_coverage,
                "mean_absolute_error_cents": self.mean_absolute_error_cents,
                "contour_similarity": self.contour_similarity,
                "invalid_frame_count": self.invalid_frame_count,
                "vuv_mismatch_rate": self.vuv_mismatch_rate,
            },
            "runtime": {
                "extractor_id": self.extractor_id,
                "extractor_version": self.extractor_version,
                "runtime_sha256": self.runtime_sha256,
                "runtime_identity_semantics": "DECLARATIVE_IDENTITY_HASH_NOT_CODE_DIGEST",
                "parameters_sha256": self.parameters_sha256,
                "parameters": dict(F0_EXTRACTOR_PARAMETERS),
                "model_required": False,
            },
            "created_at": self.created_at,
        }

    @property
    def evidence_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "evidence_sha256": self.evidence_sha256}


@dataclass(frozen=True, slots=True)
class CandidateSampleSpan:
    timeline_role: RealPairRole
    start_sample: int
    end_sample: int
    sample_rate: int

    def __post_init__(self) -> None:
        if self.timeline_role is not RealPairRole.CURRENT_CORRUPTED:
            raise ValidationError("localization candidates must use the Current Corrupted timeline")
        _require_int(self.start_sample, "candidate span start", minimum=0)
        _require_int(self.end_sample, "candidate span end", minimum=0)
        _require_int(self.sample_rate, "candidate span sample rate", minimum=1)
        if self.sample_rate != 48_000:
            raise ValidationError("Phase 2-G localization uses the observed 48 kHz timeline")
        if self.end_sample <= self.start_sample:
            raise ValidationError("candidate span must be non-empty and half-open")

    def contains(self, other: CandidateSampleSpan) -> bool:
        return self.start_sample <= other.start_sample and other.end_sample <= self.end_sample

    def to_dict(self) -> dict[str, object]:
        return {
            "timeline_role": self.timeline_role.value,
            "sample_rate": self.sample_rate,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "end_exclusive": True,
            "duration_samples": self.end_sample - self.start_sample,
            "start_seconds_decimal": _canonical_decimal_from_ratio(
                self.start_sample,
                self.sample_rate,
            ),
            "end_seconds_decimal": _canonical_decimal_from_ratio(
                self.end_sample,
                self.sample_rate,
            ),
        }


@dataclass(frozen=True, slots=True)
class HumanProblemStartHint:
    seconds_decimal: str
    nominal_sample: int
    sample_rate: int
    authority: str = "USER_EXPLICIT_CONFIRMATION"
    observation_method: str = "HUMAN_EAR_AND_AUDACITY_DISPLAY"
    semantics: str = "APPROXIMATE_SEMANTIC_START_HINT"
    approximate: bool = True
    exact_acoustic_boundary_claim: bool = False
    coarse_phone_boundary_claim: bool = False
    acoustic_contamination_boundary_claim: bool = False
    blend_boundary_claim: bool = False
    human_end_status: str = "NOT_PROVIDED_PENDING"
    human_end_sample: None = None

    def __post_init__(self) -> None:
        _require_int(self.nominal_sample, "human hint sample", minimum=0)
        _require_int(self.sample_rate, "human hint sample rate", minimum=1)
        if self.sample_rate != 48_000:
            raise ValidationError("human hint must use the Current Corrupted 48 kHz timeline")
        if not isinstance(self.seconds_decimal, str) or not re.fullmatch(
            r"(?:0|[1-9][0-9]*)(?:\.[0-9]*[1-9])?",
            self.seconds_decimal,
        ):
            raise ValidationError("human hint seconds must use canonical decimal notation")
        try:
            seconds = Decimal(self.seconds_decimal)
        except (InvalidOperation, TypeError) as exc:
            raise ValidationError("human hint seconds are invalid") from exc
        if seconds * Decimal(self.sample_rate) != Decimal(self.nominal_sample):
            raise ValidationError("human hint seconds and nominal sample differ")
        if self.seconds_decimal != _canonical_decimal_from_ratio(
            self.nominal_sample,
            self.sample_rate,
        ):
            raise ValidationError("human hint seconds are not canonical")
        if (
            self.authority != "USER_EXPLICIT_CONFIRMATION"
            or self.observation_method != "HUMAN_EAR_AND_AUDACITY_DISPLAY"
            or self.semantics != "APPROXIMATE_SEMANTIC_START_HINT"
        ):
            raise ValidationError("human hint provenance cannot be inferred or promoted")
        for value, field in (
            (self.approximate, "human hint approximate flag"),
            (self.exact_acoustic_boundary_claim, "exact acoustic-boundary claim"),
            (self.coarse_phone_boundary_claim, "coarse phone-boundary claim"),
            (
                self.acoustic_contamination_boundary_claim,
                "acoustic-contamination boundary claim",
            ),
            (self.blend_boundary_claim, "blend-boundary claim"),
        ):
            _require_bool(value, field)
        if not self.approximate or any(
            (
                self.exact_acoustic_boundary_claim,
                self.coarse_phone_boundary_claim,
                self.acoustic_contamination_boundary_claim,
                self.blend_boundary_claim,
            )
        ):
            raise ValidationError("approximate human hint cannot claim an exact derived boundary")
        if self.human_end_status != "NOT_PROVIDED_PENDING" or self.human_end_sample is not None:
            raise ValidationError("human problem end must remain pending until the user provides it")

    def to_dict(self) -> dict[str, object]:
        return {
            "timeline_role": RealPairRole.CURRENT_CORRUPTED.value,
            "authority": self.authority,
            "observation_method": self.observation_method,
            "semantics": self.semantics,
            "seconds_decimal": self.seconds_decimal,
            "nominal_sample": self.nominal_sample,
            "sample_rate": self.sample_rate,
            "sample_conversion": "EXACT_DECIMAL_MULTIPLICATION",
            "approximate": self.approximate,
            "exact_acoustic_boundary_claim": self.exact_acoustic_boundary_claim,
            "coarse_phone_boundary_claim": self.coarse_phone_boundary_claim,
            "acoustic_contamination_boundary_claim": (
                self.acoustic_contamination_boundary_claim
            ),
            "blend_boundary_claim": self.blend_boundary_claim,
            "human_end_status": self.human_end_status,
            "human_end_sample": self.human_end_sample,
        }


@dataclass(frozen=True, slots=True)
class LocalizationEdgeEstimate:
    edge_kind: str
    acoustic_label: str
    point_sample: int
    trial_center_samples: tuple[int, ...]
    ensemble_support: CandidateSampleSpan
    sample_rate: int
    status: str = "PROPOSED_MODEL_FREE_UNCALIBRATED"
    support_semantics: str = "TRIAL_MIN_TO_MAX_PLUS_ONE_HOP_NOT_CONFIDENCE_INTERVAL"

    def __post_init__(self) -> None:
        expected = {
            "APERIODIC_INTRUSION_ONSET": "APERIODIC_HIGH_FREQUENCY_INTRUSION_CANDIDATE",
            "STABLE_PERIODIC_RETURN": (
                "RETURN_TO_STABLE_PERIODIC_VOWEL_LIKE_REGION_CANDIDATE"
            ),
        }
        if expected.get(self.edge_kind) != self.acoustic_label:
            raise ValidationError("localization edge kind and acoustic label differ")
        _require_int(self.point_sample, "localization edge point", minimum=0)
        _require_int(self.sample_rate, "localization edge sample rate", minimum=1)
        if self.sample_rate != 48_000:
            raise ValidationError("localization edge must use the observed 48 kHz timeline")
        if not isinstance(self.trial_center_samples, tuple) or len(self.trial_center_samples) != 3:
            raise ValidationError("localization edge requires exactly three resolution trials")
        for value in self.trial_center_samples:
            _require_int(value, "localization trial center", minimum=0)
        ordered = sorted(self.trial_center_samples)
        if self.point_sample != ordered[1]:
            raise ValidationError("localization edge point must be the three-trial median")
        if not isinstance(self.ensemble_support, CandidateSampleSpan):
            raise ValidationError("localization edge support is invalid")
        if (
            self.ensemble_support.start_sample != ordered[0]
            or self.ensemble_support.end_sample != ordered[-1] + 240
        ):
            raise ValidationError("localization edge support does not match ensemble dispersion")
        if self.status != "PROPOSED_MODEL_FREE_UNCALIBRATED":
            raise ValidationError("localization edge cannot be promoted before human review")
        if self.support_semantics != "TRIAL_MIN_TO_MAX_PLUS_ONE_HOP_NOT_CONFIDENCE_INTERVAL":
            raise ValidationError("edge resolution cannot be promoted to calibrated uncertainty")

    def to_dict(self) -> dict[str, object]:
        return {
            "edge_kind": self.edge_kind,
            "acoustic_label": self.acoustic_label,
            "status": self.status,
            "point_sample": self.point_sample,
            "point_seconds_decimal": _canonical_decimal_from_ratio(
                self.point_sample,
                self.sample_rate,
            ),
            "trial_center_samples": list(self.trial_center_samples),
            "ensemble_support": self.ensemble_support.to_dict(),
            "support_semantics": self.support_semantics,
        }


@dataclass(frozen=True, slots=True)
class ModelFreeSpanCandidate:
    candidate_kind: str
    span: CandidateSampleSpan
    basis: tuple[str, ...]
    status: str = "PROPOSED_MODEL_FREE_UNCALIBRATED"
    confidence: str = "UNCALIBRATED"
    finalized: bool = False
    ground_truth: bool = False

    def __post_init__(self) -> None:
        allowed = {
            "SEMANTIC_SPAN_CANDIDATE",
            "COARSE_PHONE_SPAN_CANDIDATE",
            "ACOUSTIC_CONTAMINATION_SPAN_CANDIDATE",
            "STABLE_LEFT_ANCHOR_CANDIDATE",
            "STABLE_RIGHT_ANCHOR_CANDIDATE",
            "PROPOSED_BLEND_SPAN",
        }
        if self.candidate_kind not in allowed:
            raise ValidationError("model-free span candidate kind is unsupported")
        if not isinstance(self.span, CandidateSampleSpan):
            raise ValidationError("model-free span candidate requires a sample span")
        if not isinstance(self.basis, tuple) or not self.basis or any(
            not isinstance(item, str) or not item for item in self.basis
        ):
            raise ValidationError("model-free span candidate requires immutable provenance")
        if len(self.basis) != len(set(self.basis)):
            raise ValidationError("model-free span candidate provenance must be unique")
        if (
            self.status != "PROPOSED_MODEL_FREE_UNCALIBRATED"
            or self.confidence != "UNCALIBRATED"
        ):
            raise ValidationError("model-free span candidate cannot claim calibrated status")
        _require_bool(self.finalized, "span candidate finalized flag")
        _require_bool(self.ground_truth, "span candidate ground-truth flag")
        if self.finalized or self.ground_truth:
            raise ValidationError("model-free span candidate is not finalized ground truth")

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_kind": self.candidate_kind,
            "status": self.status,
            "confidence": self.confidence,
            "span": self.span.to_dict(),
            "basis": list(self.basis),
            "finalized": self.finalized,
            "ground_truth": self.ground_truth,
        }


@dataclass(frozen=True, slots=True)
class ProblemSpanCandidateEvidence:
    localization_id: str
    fixture_candidate_id: str
    pair_record_sha256: str
    original_source_file_sha256: str
    current_corrupted_file_sha256: str
    original_derived_pcm_receipt_sha256: str
    current_derived_pcm_receipt_sha256: str
    alignment_observation_sha256: str
    hint: HumanProblemStartHint
    onset_edge: LocalizationEdgeEstimate
    return_edge: LocalizationEdgeEstimate
    semantic_span_candidate: ModelFreeSpanCandidate
    coarse_phone_span_candidate: ModelFreeSpanCandidate
    acoustic_contamination_span_candidate: ModelFreeSpanCandidate
    stable_left_anchor_candidate: ModelFreeSpanCandidate
    stable_right_anchor_candidate: ModelFreeSpanCandidate
    proposed_blend_span: ModelFreeSpanCandidate
    created_at: str
    pair: InitVar[RealFixturePairCandidate]

    def __post_init__(self, pair: RealFixturePairCandidate) -> None:
        _require_identifier(self.localization_id, "localization ID")
        _require_identifier(self.fixture_candidate_id, "fixture candidate ID")
        for value, field in (
            (self.pair_record_sha256, "pair record hash"),
            (self.original_source_file_sha256, "Original Source file hash"),
            (self.current_corrupted_file_sha256, "Current Corrupted file hash"),
            (
                self.original_derived_pcm_receipt_sha256,
                "Original Source derived PCM receipt hash",
            ),
            (
                self.current_derived_pcm_receipt_sha256,
                "Current Corrupted derived PCM receipt hash",
            ),
            (self.alignment_observation_sha256, "alignment observation hash"),
        ):
            _require_sha256(value, field)
        _require_timestamp(self.created_at, "localization timestamp")
        if not isinstance(pair, RealFixturePairCandidate):
            raise ValidationError("localization evidence requires its validated real pair")
        original, current = pair.assets
        bindings = (
            (self.fixture_candidate_id, pair.fixture_candidate_id),
            (self.pair_record_sha256, pair.record_sha256),
            (self.original_source_file_sha256, original.file_sha256),
            (self.current_corrupted_file_sha256, current.file_sha256),
            (
                self.original_derived_pcm_receipt_sha256,
                original.derived_pcm.receipt_sha256,
            ),
            (
                self.current_derived_pcm_receipt_sha256,
                current.derived_pcm.receipt_sha256,
            ),
            (self.alignment_observation_sha256, pair.alignment.observation_sha256),
        )
        if any(observed != expected for observed, expected in bindings):
            raise ValidationError("localization evidence is not bound to the supplied real pair")
        if not isinstance(self.hint, HumanProblemStartHint):
            raise ValidationError("localization evidence requires the user's start hint")
        if self.hint.nominal_sample >= current.sample_count_per_channel:
            raise ValidationError("human hint is outside the Current Corrupted timeline")
        if pair.alignment.current_corrupted_delay_samples != 4_800:
            raise ValidationError("localization evidence requires the recorded coarse delay")
        if not isinstance(self.onset_edge, LocalizationEdgeEstimate) or not isinstance(
            self.return_edge,
            LocalizationEdgeEstimate,
        ):
            raise ValidationError("localization evidence requires both model-free edge estimates")
        if self.onset_edge.edge_kind != "APERIODIC_INTRUSION_ONSET" or (
            self.return_edge.edge_kind != "STABLE_PERIODIC_RETURN"
        ):
            raise ValidationError("localization edges are not in onset/return order")
        if self.onset_edge.point_sample >= self.return_edge.point_sample:
            raise ValidationError("localization return must follow the intrusion onset")
        candidates = (
            self.semantic_span_candidate,
            self.coarse_phone_span_candidate,
            self.acoustic_contamination_span_candidate,
            self.stable_left_anchor_candidate,
            self.stable_right_anchor_candidate,
            self.proposed_blend_span,
        )
        expected_kinds = (
            "SEMANTIC_SPAN_CANDIDATE",
            "COARSE_PHONE_SPAN_CANDIDATE",
            "ACOUSTIC_CONTAMINATION_SPAN_CANDIDATE",
            "STABLE_LEFT_ANCHOR_CANDIDATE",
            "STABLE_RIGHT_ANCHOR_CANDIDATE",
            "PROPOSED_BLEND_SPAN",
        )
        if any(
            not isinstance(candidate, ModelFreeSpanCandidate)
            or candidate.candidate_kind != expected_kind
            for candidate, expected_kind in zip(candidates, expected_kinds, strict=True)
        ):
            raise ValidationError("localization candidates are missing or misclassified")
        analysis_start = int(LOCALIZATION_PARAMETERS["analysis_window"]["start_sample"])  # type: ignore[index]
        analysis_end = int(LOCALIZATION_PARAMETERS["analysis_window"]["end_sample"])  # type: ignore[index]
        for candidate in candidates:
            if not (
                analysis_start <= candidate.span.start_sample
                < candidate.span.end_sample <= min(analysis_end, current.sample_count_per_channel)
            ):
                raise ValidationError("localization candidate is outside the qualified analysis window")
        blend = self.proposed_blend_span.span
        for candidate in (
            self.semantic_span_candidate,
            self.coarse_phone_span_candidate,
            self.acoustic_contamination_span_candidate,
        ):
            if not blend.contains(candidate.span):
                raise ValidationError("proposed blend must contain every repair-span candidate")
        if self.stable_left_anchor_candidate.span.end_sample > blend.start_sample:
            raise ValidationError("stable left anchor must remain outside the proposed blend")
        if self.stable_right_anchor_candidate.span.start_sample < blend.end_sample:
            raise ValidationError("stable right anchor must remain outside the proposed blend")
        if not (
            self.acoustic_contamination_span_candidate.span.start_sample
            <= self.onset_edge.point_sample
            < self.acoustic_contamination_span_candidate.span.end_sample
        ):
            raise ValidationError("acoustic contamination candidate does not contain onset")
        if self.return_edge.ensemble_support.end_sample > (
            self.acoustic_contamination_span_candidate.span.end_sample
        ):
            raise ValidationError("acoustic contamination candidate omits return support")
        if not pair.gates.private_model_free_pair_diagnostic_permitted:
            raise ValidationError("pair does not permit private model-free localization")

    def _body(self) -> dict[str, object]:
        original_mapping = self.hint.nominal_sample - 4_800
        return {
            "schema_version": PROBLEM_SPAN_CANDIDATE_SCHEMA_VERSION,
            "localization_id": self.localization_id,
            "fixture_candidate_id": self.fixture_candidate_id,
            "pair_record_sha256": self.pair_record_sha256,
            "source_identity": {
                "original_source_file_sha256": self.original_source_file_sha256,
                "current_corrupted_file_sha256": self.current_corrupted_file_sha256,
                "original_derived_pcm_receipt_sha256": (
                    self.original_derived_pcm_receipt_sha256
                ),
                "current_derived_pcm_receipt_sha256": (
                    self.current_derived_pcm_receipt_sha256
                ),
                "alignment_observation_sha256": self.alignment_observation_sha256,
            },
            "timeline": {
                "role": RealPairRole.CURRENT_CORRUPTED.value,
                "sample_rate": 48_000,
                "sample_count": 388_509,
                "current_corrupted_delay_samples": 4_800,
                "comparison_mapping": "original_sample=current_sample-current_corrupted_delay_samples",
                "human_hint_original_comparison_sample": original_mapping,
                "comparison_mapping_is_ground_truth": False,
            },
            "human_hint": self.hint.to_dict(),
            "method": {
                "method_id": LOCALIZATION_METHOD_ID,
                "runtime_sha256": _localization_runtime_sha256(),
                "runtime_identity_semantics": LOCALIZATION_RUNTIME_IDENTITY_SEMANTICS,
                "parameters_sha256": _canonical_sha256(LOCALIZATION_PARAMETERS),
                "parameters": LOCALIZATION_PARAMETERS,
                "model_required": False,
                "threshold_fitting_executed": False,
            },
            "edge_estimates": {
                "aperiodic_intrusion_onset": self.onset_edge.to_dict(),
                "stable_periodic_return": self.return_edge.to_dict(),
            },
            "candidates": {
                "semantic_span_candidate": self.semantic_span_candidate.to_dict(),
                "coarse_phone_span_candidate": self.coarse_phone_span_candidate.to_dict(),
                "acoustic_contamination_span_candidate": (
                    self.acoustic_contamination_span_candidate.to_dict()
                ),
                "stable_left_anchor_candidate": self.stable_left_anchor_candidate.to_dict(),
                "stable_right_anchor_candidate": self.stable_right_anchor_candidate.to_dict(),
                "proposed_blend_span": self.proposed_blend_span.to_dict(),
            },
            "phoneme_claims": {
                "user_reported_abnormal_surface": "じ",
                "user_reported_expected_surface": "い",
                "acoustic_identity_status": "NOT_VERIFIED_MODEL_FREE_ONLY",
                "onset_interpretation": (
                    "APERIODIC_INTRUSION_CANDIDATE_NOT_CONFIRMED_PHONEME_IDENTITY"
                ),
                "return_interpretation": (
                    "STABLE_PERIODIC_VOWEL_LIKE_REGION_CANDIDATE_NOT_CONFIRMED_I"
                ),
            },
            "qualification": {
                "status": "PROPOSED_MODEL_FREE_UNCALIBRATED",
                "confidence": "UNCALIBRATED",
                "finalized": False,
                "ground_truth": False,
                "pass_claim": "NONE",
                "formal_annotation_updated": False,
                "human_end_hint_status": "NOT_PROVIDED_PENDING",
                "boundary_evaluator_status": "NOT_EVALUATED",
                "calibration_evidence_count_increment": 0,
                "threshold_fitting": "NOT_EXECUTED",
                "production_eligible": False,
            },
            "security": {
                "checkpoint_load": False,
                "checkpoint_deserialize": False,
                "rvc_inference": False,
                "content_encoder_load": False,
                "cuda_model_initialization": False,
                "model_download": False,
                "dependency_install": False,
                "applio_modified": False,
                "private_audio_persisted": False,
                "detailed_feature_trajectory_persisted": False,
                "checkpoint_loading_permitted": False,
                "production_approved": False,
                "load_authority": "DENIED",
                "network_isolation": "PARTIAL_BLOCKED",
                "phase_2a10_blocker": "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
            },
            "created_at": self.created_at,
        }

    @property
    def evidence_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "evidence_sha256": self.evidence_sha256}


@dataclass(frozen=True, slots=True)
class PairBoundaryEvidenceStatus:
    fixture_candidate_id: str
    pair_record_sha256: str
    created_at: str
    pair: InitVar[RealFixturePairCandidate]
    reason_codes: tuple[str, ...] = (
        "FINALIZED_HUMAN_ANNOTATION_NOT_PROVIDED",
        "REPAIRED_CANDIDATE_NOT_PROVIDED",
        "BLEND_SPAN_NOT_PROVIDED",
    )

    def __post_init__(self, pair: RealFixturePairCandidate) -> None:
        _require_identifier(self.fixture_candidate_id, "fixture candidate ID")
        _require_sha256(self.pair_record_sha256, "pair record hash")
        _require_timestamp(self.created_at, "boundary status timestamp")
        if not isinstance(pair, RealFixturePairCandidate):
            raise ValidationError("boundary status requires its validated real pair")
        if (
            self.fixture_candidate_id != pair.fixture_candidate_id
            or self.pair_record_sha256 != pair.record_sha256
        ):
            raise ValidationError("boundary status is not bound to the supplied real pair")
        if pair.gates.boundary_evaluation_permitted:
            raise ValidationError("boundary status cannot claim NOT_EVALUATED after its gate opens")
        if not isinstance(self.reason_codes, tuple) or any(
            not isinstance(code, str) or not code for code in self.reason_codes
        ):
            raise ValidationError("boundary blocker codes must be an immutable non-empty string tuple")
        if not self.reason_codes or len(self.reason_codes) != len(set(self.reason_codes)):
            raise ValidationError("boundary blocker codes must be non-empty and unique")

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": BOUNDARY_STATUS_SCHEMA_VERSION,
            "fixture_candidate_id": self.fixture_candidate_id,
            "pair_record_sha256": self.pair_record_sha256,
            "status": DiagnosticEvidenceStatus.NOT_EVALUATED.value,
            "calibration_status": "UNCALIBRATED",
            "observations": [],
            "reason_codes": list(self.reason_codes),
            "repair_candidate": False,
            "ground_truth_annotation": False,
            "production_eligible": False,
            "created_at": self.created_at,
        }

    @property
    def evidence_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "evidence_sha256": self.evidence_sha256}


__all__ = [
    "AnnotationPreparation",
    "AnnotationPreparationStatus",
    "BOUNDARY_STATUS_SCHEMA_VERSION",
    "CandidateSampleSpan",
    "DerivedPcmReceipt",
    "DiagnosticEvidenceStatus",
    "ExactAudioDuration",
    "FormalRightsStatus",
    "HumanProblemStartHint",
    "LOCALIZATION_METHOD_ID",
    "LOCALIZATION_PARAMETERS",
    "LocalizationEdgeEstimate",
    "ModelFreeSpanCandidate",
    "PAIR_CANDIDATE_SCHEMA_VERSION",
    "PAIR_F0_SCHEMA_VERSION",
    "PROBLEM_SPAN_CANDIDATE_SCHEMA_VERSION",
    "PairAlignmentObservation",
    "PairBoundaryEvidenceStatus",
    "PairIdentityStatus",
    "PairSafetyGates",
    "PairwiseF0Diagnostic",
    "Phase2FFixtureAdmissionStatus",
    "ProblemSpanCandidateEvidence",
    "RealFixturePairCandidate",
    "RealPairAssetIdentity",
    "RealPairRole",
    "estimate_log_rms_envelope_alignment",
]
