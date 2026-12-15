"""Model-free multi-reference timing-repair contracts for Phase 2-I.

The reference recordings in this module are evidence only.  Candidate audio is
constructed exclusively from the frozen TARGET_CONVERTED waveform and is
published through the existing non-destructive Phase 1 composer.  Nothing in
this module loads a model, initializes CUDA, accesses a network, or grants
checkpoint/production authority.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from hashlib import sha256
import json
import math
import re
from statistics import median
from typing import Iterable, Mapping, Sequence

from .audio import AdoptedCandidate, PCM16Audio, compose_candidates, encode_pcm16_wav, slice_audio
from .domain import CANONICAL_SAMPLE_RATES, RepairSpans, SampleSpan, utc_now
from .errors import ValidationError
from .quality import LocalityReport, PcmComparisonContract, pcm_sha256, validate_outside_blend


MULTI_REFERENCE_SCHEMA = "vocal-repairer.multi-reference-case/1.0"
MULTI_REFERENCE_PUBLICATION_SCHEMA = "vocal-repairer.multi-reference-publication/1.0"
MULTI_REFERENCE_ALGORITHM_VERSION = "vocal-repairer.target-granular-remap/1.0.0"
LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR = "LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR"
REFERENCE_GUIDED_TARGET_GRAIN_REMAP = "REFERENCE_GUIDED_TARGET_GRAIN_REMAP"
_STRATEGIES = frozenset(
    {LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR, REFERENCE_GUIDED_TARGET_GRAIN_REMAP}
)
_HEX = frozenset("0123456789ABCDEF")
_CANDIDATE_ID = re.compile(r"^candidate_[0-9a-f]{32}$")
_ABSOLUTE_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")
_FORBIDDEN_PAYLOAD_KEYS = frozenset(
    {"audio", "samples", "pcm_samples", "path", "paths", "source_path", "private_path"}
)


class MultiReferenceRole(str, Enum):
    ORIGINAL_REFERENCE = "ORIGINAL_REFERENCE"
    ORIGINAL_CONVERTED = "ORIGINAL_CONVERTED"
    GUIDE_REFERENCE = "GUIDE_REFERENCE"
    TARGET_CONVERTED = "TARGET_CONVERTED"


_ALL_ROLES = frozenset(MultiReferenceRole)
_REFERENCE_ROLES = frozenset(
    {
        MultiReferenceRole.ORIGINAL_REFERENCE,
        MultiReferenceRole.ORIGINAL_CONVERTED,
        MultiReferenceRole.GUIDE_REFERENCE,
    }
)
_TIMING_REFERENCE_ROLES = frozenset(
    {MultiReferenceRole.ORIGINAL_REFERENCE, MultiReferenceRole.GUIDE_REFERENCE}
)


def _require_sha(value: str, field: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _HEX for character in value)
    ):
        raise ValidationError(f"{field} must be an uppercase SHA-256 digest")


def _canonical_sha256(value: object) -> str:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValidationError("record must be canonical JSON data") from exc
    return sha256(encoded).hexdigest().upper()


def _json_copy(value: object) -> object:
    return json.loads(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


def _require_sanitized(value: object, field: str = "record") -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{field} contains a non-finite number")
        return
    if isinstance(value, str):
        if _ABSOLUTE_PATH.match(value) or value.startswith("file:"):
            raise ValidationError(f"{field} contains an absolute/private path")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _require_sanitized(item, f"{field}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValidationError(f"{field} keys must be non-empty strings")
            lowered = key.lower()
            if lowered in _FORBIDDEN_PAYLOAD_KEYS or lowered.endswith(("_path", "_paths")):
                raise ValidationError(f"{field} contains forbidden private/audio field {key}")
            _require_sanitized(item, f"{field}.{key}")
        return
    raise ValidationError(f"{field} contains non-JSON data")


def _role(value: MultiReferenceRole | str) -> MultiReferenceRole:
    try:
        return value if isinstance(value, MultiReferenceRole) else MultiReferenceRole(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("unknown multi-reference role") from exc


@dataclass(frozen=True, slots=True)
class AuthorizedAsset:
    """Path-free identity of one explicitly user-authorized source file."""

    role: MultiReferenceRole
    file_sha256: str
    filename: str
    byte_size: int
    format_name: str
    sample_rate: int
    channels: int
    sample_count: int
    duration_seconds: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", _role(self.role))
        _require_sha(self.file_sha256, "asset file hash")
        if not isinstance(self.filename, str) or not self.filename or _ABSOLUTE_PATH.match(self.filename):
            raise ValidationError("asset filename must be a path-free basename")
        if "/" in self.filename or "\\" in self.filename:
            raise ValidationError("asset filename must not contain a directory")
        if not isinstance(self.byte_size, int) or isinstance(self.byte_size, bool) or self.byte_size <= 0:
            raise ValidationError("asset byte_size must be a positive integer")
        if not isinstance(self.format_name, str) or not self.format_name:
            raise ValidationError("asset format is required")
        if self.sample_rate <= 0 or self.channels not in (1, 2) or self.sample_count <= 0:
            raise ValidationError("asset audio metadata is invalid")
        expected = self.sample_count / self.sample_rate
        if not math.isfinite(self.duration_seconds) or abs(self.duration_seconds - expected) > 1e-6:
            raise ValidationError("asset duration must match sample_count/sample_rate")

    @property
    def authorization_scope(self) -> str:
        return "EXPLICIT_USER_PROVIDED_FILE_ONLY"

    @property
    def use_semantics(self) -> str:
        return {
            MultiReferenceRole.ORIGINAL_REFERENCE: "REFERENCE_ONLY_LINGUISTIC_MUSICAL_TIMING_NO_PATCH",
            MultiReferenceRole.ORIGINAL_CONVERTED: "REFERENCE_ONLY_RVC_FAILURE_COMPARISON_NO_PATCH",
            MultiReferenceRole.GUIDE_REFERENCE: "REFERENCE_ONLY_SAME_PERFORMANCE_TIMING_NO_GROUND_TRUTH_NO_PATCH",
            MultiReferenceRole.TARGET_CONVERTED: "SOLE_REPAIR_TARGET",
        }[self.role]

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role.value,
            "file_sha256": self.file_sha256,
            "filename": self.filename,
            "byte_size": self.byte_size,
            "format": self.format_name,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "sample_count": self.sample_count,
            "duration_seconds": self.duration_seconds,
            "authorization_scope": self.authorization_scope,
            "use_semantics": self.use_semantics,
        }


def validate_authorized_assets(assets: Sequence[AuthorizedAsset]) -> tuple[AuthorizedAsset, ...]:
    if len(assets) != 4:
        raise ValidationError("Phase 2-I requires exactly four explicitly authorized assets")
    by_role = {asset.role: asset for asset in assets}
    if len(by_role) != 4 or frozenset(by_role) != _ALL_ROLES:
        raise ValidationError("Phase 2-I authorized asset roles must be exact and unique")
    if len({asset.file_sha256 for asset in assets}) != 4:
        raise ValidationError("each authorized source file must have a distinct identity")
    return tuple(by_role[role] for role in MultiReferenceRole)


@dataclass(frozen=True, slots=True)
class DerivedAsset:
    """Path-free identity of an explicitly transformed analysis WAV."""

    role: MultiReferenceRole
    source_file_sha256: str
    pcm_sha256: str
    sample_rate: int
    channels: int
    sample_count: int
    transform: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", _role(self.role))
        _require_sha(self.source_file_sha256, "derived source file hash")
        _require_sha(self.pcm_sha256, "derived PCM hash")
        if self.sample_rate not in CANONICAL_SAMPLE_RATES or self.channels != 1 or self.sample_count <= 0:
            raise ValidationError("derived analysis asset must be canonical-rate mono PCM")
        if not isinstance(self.transform, str) or not self.transform:
            raise ValidationError("derived transform description is required")
        if _ABSOLUTE_PATH.match(self.transform):
            raise ValidationError("derived transform must not contain a private path")

    @property
    def persisted_in_repository(self) -> bool:
        return False

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role.value,
            "source_file_sha256": self.source_file_sha256,
            "pcm_sha256": self.pcm_sha256,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "sample_count": self.sample_count,
            "transform": self.transform,
            "persisted_in_repository": self.persisted_in_repository,
        }


def validate_derived_assets(
    assets: Sequence[DerivedAsset],
    authorized_assets: Sequence[AuthorizedAsset],
) -> tuple[DerivedAsset, ...]:
    authorized = {asset.role: asset for asset in validate_authorized_assets(authorized_assets)}
    if len(assets) != 4:
        raise ValidationError("Phase 2-I requires one derived analysis asset per authorized role")
    by_role = {asset.role: asset for asset in assets}
    if len(by_role) != 4 or frozenset(by_role) != _ALL_ROLES:
        raise ValidationError("derived asset roles must be exact and unique")
    for role, asset in by_role.items():
        if asset.source_file_sha256 != authorized[role].file_sha256:
            raise ValidationError("derived analysis asset is not bound to its authorized source")
    return tuple(by_role[role] for role in MultiReferenceRole)


def seconds_to_sample(seconds: str | Decimal, sample_rate: int) -> int:
    if sample_rate not in CANONICAL_SAMPLE_RATES:
        raise ValidationError("sample conversion requires a canonical project rate")
    try:
        value = Decimal(seconds)
    except Exception as exc:  # Decimal exposes several input-specific exceptions
        raise ValidationError("seconds must be an exact decimal value") from exc
    if not value.is_finite() or value < 0:
        raise ValidationError("seconds must be finite and non-negative")
    return int((value * sample_rate).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


@dataclass(frozen=True, slots=True)
class HumanSemanticHint:
    start_seconds: str
    end_seconds: str
    sample_rate: int
    span: SampleSpan
    status: str = "HUMAN_SEMANTIC_HINT"
    exact_acoustic_boundary: bool = False
    phoneme_ground_truth: bool = False
    blend_boundary_authority: bool = False

    def __post_init__(self) -> None:
        if self.sample_rate not in CANONICAL_SAMPLE_RATES:
            raise ValidationError("human hint requires a canonical sample rate")
        expected = SampleSpan(
            seconds_to_sample(self.start_seconds, self.sample_rate),
            seconds_to_sample(self.end_seconds, self.sample_rate),
        )
        if self.span != expected:
            raise ValidationError("human semantic hint sample conversion mismatch")
        if self.status != "HUMAN_SEMANTIC_HINT":
            raise ValidationError("human hint must not be promoted to another evidence class")
        if self.exact_acoustic_boundary or self.phoneme_ground_truth or self.blend_boundary_authority:
            raise ValidationError("human semantic hint cannot claim acoustic/phoneme/blend authority")

    @property
    def semantic_span(self) -> SampleSpan:
        return self.span

    @property
    def approximate(self) -> bool:
        return True

    @property
    def exact_acoustic_boundary_claim(self) -> bool:
        return self.exact_acoustic_boundary

    @classmethod
    def from_seconds(
        cls,
        start_seconds: str,
        end_seconds: str,
        sample_rate: int,
    ) -> "HumanSemanticHint":
        return cls(
            start_seconds,
            end_seconds,
            sample_rate,
            SampleSpan(
                seconds_to_sample(start_seconds, sample_rate),
                seconds_to_sample(end_seconds, sample_rate),
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "sample_rate": self.sample_rate,
            "span": self.span.to_dict(),
            "status": self.status,
            "exact_acoustic_boundary": self.exact_acoustic_boundary,
            "phoneme_ground_truth": self.phoneme_ground_truth,
            "blend_boundary_authority": self.blend_boundary_authority,
        }


@dataclass(frozen=True, slots=True)
class MultiReferenceSpanPlan:
    semantic_span: SampleSpan
    render_span: SampleSpan
    blend_span: SampleSpan
    timing_deviation_span: SampleSpan
    acoustic_contamination_span: SampleSpan
    stable_left_anchor: SampleSpan
    stable_right_anchor: SampleSpan
    sample_rate: int
    coarse_phone_span: SampleSpan | None = None

    def __post_init__(self) -> None:
        if self.sample_rate not in CANONICAL_SAMPLE_RATES:
            raise ValidationError("multi-reference plan requires a canonical sample rate")
        spans = self.repair_spans
        for name, span in (
            ("timing_deviation_span", self.timing_deviation_span),
            ("acoustic_contamination_span", self.acoustic_contamination_span),
            ("stable_left_anchor", self.stable_left_anchor),
            ("stable_right_anchor", self.stable_right_anchor),
        ):
            if not spans.render_span.contains(span):
                raise ValidationError(f"{name} must be contained by render_span")
        if not spans.blend_span.contains(self.timing_deviation_span):
            raise ValidationError("timing deviation must remain inside blend_span")
        if not spans.blend_span.contains(self.acoustic_contamination_span):
            raise ValidationError("acoustic contamination must remain inside blend_span")
        if self.stable_left_anchor.end_sample > spans.blend_span.start_sample:
            raise ValidationError("stable left anchor must end before blend_span")
        if self.stable_right_anchor.start_sample < spans.blend_span.end_sample:
            raise ValidationError("stable right anchor must start after blend_span")
        if self.coarse_phone_span is not None:
            if not self.acoustic_contamination_span.contains(self.coarse_phone_span):
                raise ValidationError("coarse phone span must remain inside contamination")

    @property
    def repair_spans(self) -> RepairSpans:
        return RepairSpans(self.semantic_span, self.render_span, self.blend_span)

    def to_dict(self) -> dict[str, object]:
        return {
            **self.repair_spans.to_dict(),
            "timing_deviation_span": self.timing_deviation_span.to_dict(),
            "acoustic_contamination_span": self.acoustic_contamination_span.to_dict(),
            "stable_left_anchor": self.stable_left_anchor.to_dict(),
            "stable_right_anchor": self.stable_right_anchor.to_dict(),
            "coarse_phone_span": None if self.coarse_phone_span is None else self.coarse_phone_span.to_dict(),
            "coarse_phone_status": "NOT_EVALUATED" if self.coarse_phone_span is None else "COARSE_UNCALIBRATED",
            "sample_rate": self.sample_rate,
        }


@dataclass(frozen=True, slots=True, order=True)
class TimeMappingKnot:
    """One output-timeline to TARGET_CONVERTED-source mapping point."""

    output_sample: int
    source_sample: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.output_sample, bool)
            or isinstance(self.source_sample, bool)
            or not isinstance(self.output_sample, int)
            or not isinstance(self.source_sample, int)
            or self.output_sample < 0
            or self.source_sample < 0
        ):
            raise ValidationError("time mapping knots require non-negative integer samples")

    def to_dict(self) -> dict[str, int]:
        return {"output_sample": self.output_sample, "source_sample": self.source_sample}


def _validate_mapping(
    knots: Sequence[TimeMappingKnot],
    required_span: SampleSpan,
    render_span: SampleSpan | None = None,
) -> tuple[TimeMappingKnot, ...]:
    if len(knots) < 2:
        raise ValidationError("time mapping requires at least two knots")
    normalized = tuple(knots)
    if normalized[0] != TimeMappingKnot(required_span.start_sample, required_span.start_sample):
        raise ValidationError("time mapping endpoint must cover the timing span start")
    if normalized[-1] != TimeMappingKnot(required_span.end_sample, required_span.end_sample):
        raise ValidationError("time mapping endpoint must cover the timing span end")
    for left, right in zip(normalized, normalized[1:]):
        if right.output_sample <= left.output_sample or right.source_sample <= left.source_sample:
            raise ValidationError("time mapping axes must be strictly increasing")
    bounds = render_span or required_span
    if any(
        knot.output_sample < bounds.start_sample
        or knot.output_sample > bounds.end_sample
        or knot.source_sample < bounds.start_sample
        or knot.source_sample > bounds.end_sample
        for knot in normalized
    ):
        raise ValidationError("time mapping knot escaped its covering endpoint span")
    return normalized


@dataclass(frozen=True, slots=True)
class AlignmentObservation:
    reference_role: MultiReferenceRole
    observed_role: MultiReferenceRole
    method_id: str
    method_version: str
    parameters_sha256: str
    reference_pcm_sha256: str
    observed_pcm_sha256: str
    status: str
    correlation: float
    lag_samples: int
    zero_lag_correlation: float | None = None
    reference_span: SampleSpan | None = None
    observed_span: SampleSpan | None = None
    local_warp_median_samples: int | None = None
    ground_truth: bool = False
    sample_rate: int = 44_100

    def __post_init__(self) -> None:
        object.__setattr__(self, "reference_role", _role(self.reference_role))
        object.__setattr__(self, "observed_role", _role(self.observed_role))
        if self.reference_role == self.observed_role:
            raise ValidationError("alignment roles must be distinct")
        if self.observed_role not in {MultiReferenceRole.ORIGINAL_CONVERTED, MultiReferenceRole.TARGET_CONVERTED}:
            raise ValidationError("alignment observed role must be a converted recording")
        for value, field in (
            (self.parameters_sha256, "alignment parameters"),
            (self.reference_pcm_sha256, "alignment reference PCM"),
            (self.observed_pcm_sha256, "alignment observed PCM"),
        ):
            _require_sha(value, field)
        if not self.method_id or not self.method_version:
            raise ValidationError("alignment method identity is required")
        if self.status not in {"COARSE_ALGORITHMIC_ESTIMATE", "LOCAL_DTW_ESTIMATE_UNCALIBRATED"}:
            raise ValidationError("alignment status is unsupported")
        if not math.isfinite(self.correlation) or not -1.000001 <= self.correlation <= 1.000001:
            raise ValidationError("alignment correlation must be finite and normalized")
        if self.zero_lag_correlation is not None and not math.isfinite(self.zero_lag_correlation):
            raise ValidationError("zero-lag correlation must be finite")
        if (self.reference_span is None) != (self.observed_span is None):
            raise ValidationError("local alignment spans must be supplied together")
        if self.status.startswith("LOCAL_") and self.reference_span is None:
            raise ValidationError("local alignment requires mapped spans")
        if self.ground_truth:
            raise ValidationError("model-free alignment must never claim ground truth")
        if self.sample_rate not in CANONICAL_SAMPLE_RATES:
            raise ValidationError("alignment sample rate must be canonical")

    @property
    def observation_sha256(self) -> str:
        return _canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "reference_role": self.reference_role.value,
            "observed_role": self.observed_role.value,
            "method_id": self.method_id,
            "method_version": self.method_version,
            "parameters_sha256": self.parameters_sha256,
            "reference_pcm_sha256": self.reference_pcm_sha256,
            "observed_pcm_sha256": self.observed_pcm_sha256,
            "status": self.status,
            "correlation": self.correlation,
            "lag_samples": self.lag_samples,
            "lag_seconds": self.lag_samples / self.sample_rate if self.lag_samples else 0.0,
            "zero_lag_correlation": self.zero_lag_correlation,
            "reference_span": None if self.reference_span is None else self.reference_span.to_dict(),
            "observed_span": None if self.observed_span is None else self.observed_span.to_dict(),
            "local_warp_median_samples": self.local_warp_median_samples,
            "ground_truth": self.ground_truth,
            "calibration_status": "UNCALIBRATED",
            "repair_boundary_authority": "NONE",
        }


def _require_analysis_pair(reference: PCM16Audio, observed: PCM16Audio) -> None:
    if reference.channels != 1 or observed.channels != 1:
        raise ValidationError("alignment requires explicit mono analysis derivatives")
    if reference.sample_rate != observed.sample_rate or reference.sample_rate not in CANONICAL_SAMPLE_RATES:
        raise ValidationError("alignment derivatives must share one canonical sample rate")
    if reference.frame_count <= 0 or observed.frame_count <= 0:
        raise ValidationError("alignment audio must not be empty")


def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_energy = sum((a - left_mean) ** 2 for a in left)
    right_energy = sum((b - right_mean) ** 2 for b in right)
    if left_energy <= 0.0 or right_energy <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, numerator / math.sqrt(left_energy * right_energy)))


def _log_rms_envelope(audio: PCM16Audio, frame_samples: int) -> list[float]:
    values: list[float] = []
    for start in range(0, audio.frame_count - frame_samples + 1, frame_samples):
        frame = audio.samples[start : start + frame_samples]
        rms = math.sqrt(sum(float(value) ** 2 for value in frame) / frame_samples)
        values.append(math.log1p(rms))
    return values


def estimate_global_alignment(
    reference_audio: PCM16Audio,
    observed_audio: PCM16Audio,
    *,
    source_role: MultiReferenceRole,
    target_role: MultiReferenceRole,
    max_lag_seconds: float = 1.0,
    frame_seconds: float = 0.01,
) -> AlignmentObservation:
    _require_analysis_pair(reference_audio, observed_audio)
    reference_role = _role(source_role)
    observed_role = _role(target_role)
    if reference_role not in _REFERENCE_ROLES:
        raise ValidationError("global alignment reference role is not reference-only evidence")
    if not (0.001 <= frame_seconds <= 0.1) or not (0.0 <= max_lag_seconds <= 5.0):
        raise ValidationError("global alignment parameters are outside the qualified range")
    frame_samples = max(1, round(reference_audio.sample_rate * frame_seconds))
    left = _log_rms_envelope(reference_audio, frame_samples)
    right = _log_rms_envelope(observed_audio, frame_samples)
    max_lag_frames = round(max_lag_seconds / frame_seconds)
    best_lag = 0
    best = -2.0
    zero = 0.0
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        if lag >= 0:
            count = min(len(left), len(right) - lag)
            a = left[:count]
            b = right[lag : lag + count]
        else:
            count = min(len(left) + lag, len(right))
            a = left[-lag : -lag + count]
            b = right[:count]
        correlation = _pearson(a, b) if count >= 8 else -1.0
        if lag == 0:
            zero = correlation
        if correlation > best:
            best = correlation
            best_lag = lag
    parameters = {
        "frame_samples": frame_samples,
        "max_lag_frames": max_lag_frames,
        "correlation": "pearson_log1p_rms",
        "positive_lag_meaning": "observed_is_delayed_relative_to_reference",
    }
    return AlignmentObservation(
        reference_role,
        observed_role,
        "vocal-repairer.model-free.log-rms-xcorr",
        "1.0.0",
        _canonical_sha256(parameters),
        pcm_sha256(reference_audio),
        pcm_sha256(observed_audio),
        "COARSE_ALGORITHMIC_ESTIMATE",
        best,
        best_lag * frame_samples,
        zero_lag_correlation=zero,
        sample_rate=reference_audio.sample_rate,
    )


def _feature_frames(audio: PCM16Audio, span: SampleSpan, frame_samples: int) -> list[tuple[float, float, float]]:
    if span.end_sample > audio.frame_count:
        raise ValidationError("analysis span exceeds audio")
    raw: list[tuple[float, float, float]] = []
    for start in range(span.start_sample, span.end_sample - frame_samples + 1, frame_samples):
        values = audio.samples[start : start + frame_samples]
        energy = sum(float(value) ** 2 for value in values)
        rms = math.sqrt(energy / frame_samples)
        crossings = sum(
            1
            for left, right in zip(values, values[1:])
            if (left <= 0 < right) or (left >= 0 > right)
        ) / max(1, frame_samples - 1)
        difference = sum(float(right - left) ** 2 for left, right in zip(values, values[1:]))
        normalized_difference = difference / energy if energy > 0 else 0.0
        raw.append((math.log1p(rms), crossings, normalized_difference))
    if len(raw) < 3:
        raise ValidationError("local DTW span has too few frames")
    columns = tuple(tuple(row[index] for row in raw) for index in range(3))
    means = tuple(sum(column) / len(column) for column in columns)
    scales = tuple(
        max(1e-12, math.sqrt(sum((value - means[index]) ** 2 for value in column) / len(column)))
        for index, column in enumerate(columns)
    )
    return [
        tuple((value - means[index]) / scales[index] for index, value in enumerate(row))
        for row in raw
    ]


def estimate_local_dtw_alignment(
    reference_audio: PCM16Audio,
    observed_audio: PCM16Audio,
    *,
    source_role: MultiReferenceRole,
    target_role: MultiReferenceRole,
    source_span: SampleSpan,
    target_span: SampleSpan,
    target_hint: SampleSpan | None = None,
    frame_seconds: float = 0.01,
) -> AlignmentObservation:
    _require_analysis_pair(reference_audio, observed_audio)
    reference_role = _role(source_role)
    observed_role = _role(target_role)
    if reference_role not in _REFERENCE_ROLES or observed_role != MultiReferenceRole.TARGET_CONVERTED:
        raise ValidationError("local DTW roles are invalid for the Phase 2-I target")
    reference_window = source_span
    observed_window = target_span
    observed_hint = target_hint or target_span
    if not observed_window.contains(observed_hint):
        raise ValidationError("local DTW observed window must contain the human hint")
    frame_samples = max(1, round(reference_audio.sample_rate * frame_seconds))
    reference = _feature_frames(reference_audio, reference_window, frame_samples)
    observed = _feature_frames(observed_audio, observed_window, frame_samples)
    rows = len(reference)
    columns = len(observed)
    costs = [[math.inf] * (columns + 1) for _ in range(rows + 1)]
    costs[0][0] = 0.0
    parents: list[list[tuple[int, int] | None]] = [[None] * (columns + 1) for _ in range(rows + 1)]
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            distance = math.sqrt(
                sum((left - right) ** 2 for left, right in zip(reference[row - 1], observed[column - 1]))
            )
            choices = (
                (costs[row - 1][column - 1], row - 1, column - 1),
                (costs[row - 1][column], row - 1, column),
                (costs[row][column - 1], row, column - 1),
            )
            previous, parent_row, parent_column = min(choices, key=lambda item: item[0])
            costs[row][column] = distance + previous
            parents[row][column] = (parent_row, parent_column)
    path: list[tuple[int, int]] = []
    row, column = rows, columns
    while row > 0 and column > 0:
        path.append((row - 1, column - 1))
        parent = parents[row][column]
        if parent is None:
            break
        row, column = parent
    path.reverse()
    hint_start_frame = max(0, (observed_hint.start_sample - observed_window.start_sample) // frame_samples)
    hint_end_frame = min(
        columns,
        math.ceil((observed_hint.end_sample - observed_window.start_sample) / frame_samples),
    )
    mapped = [ref for ref, obs in path if hint_start_frame <= obs < hint_end_frame]
    if not mapped:
        raise ValidationError("local DTW path does not cover the human hint")
    reference_span = SampleSpan(
        reference_window.start_sample + min(mapped) * frame_samples,
        min(reference_window.end_sample, reference_window.start_sample + (max(mapped) + 1) * frame_samples),
    )
    observed_span = SampleSpan(
        observed_window.start_sample + hint_start_frame * frame_samples,
        min(observed_window.end_sample, observed_window.start_sample + hint_end_frame * frame_samples),
    )
    offsets = [
        (reference_window.start_sample + ref * frame_samples)
        - (observed_window.start_sample + obs * frame_samples)
        for ref, obs in path
        if hint_start_frame <= obs < hint_end_frame
    ]
    normalized_cost = costs[rows][columns] / max(1, len(path))
    similarity = 1.0 / (1.0 + normalized_cost)
    parameters = {
        "frame_samples": frame_samples,
        "features": ["log1p_rms", "zero_crossing_rate", "normalized_difference_energy"],
        "normalization": "per-window-zscore",
        "step_pattern": ["diagonal", "reference", "observed"],
        "acceptance_threshold": "NOT_DEFINED_UNCALIBRATED",
    }
    return AlignmentObservation(
        reference_role,
        observed_role,
        "vocal-repairer.model-free.local-feature-dtw",
        "1.0.0",
        _canonical_sha256(parameters),
        pcm_sha256(reference_audio),
        pcm_sha256(observed_audio),
        "LOCAL_DTW_ESTIMATE_UNCALIBRATED",
        similarity,
        0,
        reference_span=reference_span,
        observed_span=observed_span,
        local_warp_median_samples=round(median(offsets)),
        sample_rate=reference_audio.sample_rate,
    )


def _mapping_sample(knots: Sequence[TimeMappingKnot], output_sample: float) -> float:
    if output_sample <= knots[0].output_sample:
        return output_sample
    if output_sample >= knots[-1].output_sample:
        return output_sample
    for left, right in zip(knots, knots[1:]):
        if output_sample <= right.output_sample:
            fraction = (output_sample - left.output_sample) / (right.output_sample - left.output_sample)
            return left.source_sample + fraction * (right.source_sample - left.source_sample)
    return float(knots[-1].source_sample)


def _linear_sample(samples: array, position: float) -> float:
    left = math.floor(position)
    fraction = position - left
    if left < 0:
        return float(samples[0])
    if left >= len(samples) - 1:
        return float(samples[-1])
    return samples[left] * (1.0 - fraction) + samples[left + 1] * fraction


def _clamp_pcm(value: int) -> int:
    return max(-32_768, min(32_767, value))


def _actual_edit(source: PCM16Audio, candidate: PCM16Audio) -> SampleSpan | None:
    changed = [index for index, (left, right) in enumerate(zip(source.samples, candidate.samples)) if left != right]
    return None if not changed else SampleSpan(changed[0], changed[-1] + 1)


def _new_clipping_count(source: PCM16Audio, candidate: PCM16Audio) -> int:
    limits = {-32_768, 32_767}
    return sum(1 for left, right in zip(source.samples, candidate.samples) if right in limits and left not in limits)


@dataclass(frozen=True, slots=True)
class TimingRepairResult:
    strategy: str
    render_audio: PCM16Audio
    full_preview: PCM16Audio
    actual_edit_span: SampleSpan
    spans: MultiReferenceSpanPlan
    time_mapping: tuple[TimeMappingKnot, ...]
    reference_role: MultiReferenceRole
    algorithm_id: str
    parameter_profile: dict[str, object]
    diagnostics: dict[str, object]
    delta_oracle_equal: bool
    new_clipping_count: int
    target_waveform_only: bool = True
    direct_reference_pcm_used: bool = False

    def __post_init__(self) -> None:
        if self.strategy not in _STRATEGIES:
            raise ValidationError("unknown local timing-repair strategy")
        object.__setattr__(self, "reference_role", _role(self.reference_role))
        if self.reference_role not in _REFERENCE_ROLES:
            raise ValidationError("timing repair requires a reference-only evidence role")
        if self.render_audio.channels != 1 or self.render_audio.sample_rate != self.spans.sample_rate:
            raise ValidationError("timing repair render must be canonical mono")
        if self.render_audio.frame_count != self.spans.render_span.length:
            raise ValidationError("timing repair render length must equal render_span")
        if (
            self.full_preview.channels != 1
            or self.full_preview.sample_rate != self.spans.sample_rate
            or self.full_preview.frame_count < self.spans.render_span.end_sample
        ):
            raise ValidationError("timing repair preview dimensions are invalid")
        if not self.spans.timing_deviation_span.contains(self.actual_edit_span):
            raise ValidationError("timing repair actual edit escaped timing_deviation_span")
        _validate_mapping(
            self.time_mapping,
            self.spans.timing_deviation_span,
            self.spans.render_span,
        )
        if not isinstance(self.algorithm_id, str) or not self.algorithm_id:
            raise ValidationError("timing repair algorithm identity is required")
        _require_sanitized(self.parameter_profile, "parameter_profile")
        _require_sanitized(self.diagnostics, "diagnostics")
        if not self.delta_oracle_equal or self.new_clipping_count != 0:
            raise ValidationError("timing repair must satisfy delta oracle and introduce no clipping")
        if not self.target_waveform_only or self.direct_reference_pcm_used:
            raise ValidationError("Phase 2-I repair may not donate reference PCM")

    @property
    def parameter_sha256(self) -> str:
        return _canonical_sha256(self.parameter_profile)

    @property
    def candidate_render_pcm_sha256(self) -> str:
        return pcm_sha256(self.render_audio)

    @property
    def candidate_render_wav_sha256(self) -> str:
        return sha256(encode_pcm16_wav(self.render_audio)).hexdigest().upper()

    @property
    def full_preview_pcm_sha256(self) -> str:
        return pcm_sha256(self.full_preview)

    def receipt(self) -> dict[str, object]:
        receipt = {
            "strategy": self.strategy,
            "algorithm_id": self.algorithm_id,
            "algorithm_version": MULTI_REFERENCE_ALGORITHM_VERSION,
            "reference_role": self.reference_role.value,
            "spans": self.spans.to_dict(),
            "actual_edit_span": self.actual_edit_span.to_dict(),
            "time_mapping": [knot.to_dict() for knot in self.time_mapping],
            "parameter_profile": self.parameter_profile,
            "parameter_sha256": self.parameter_sha256,
            "diagnostics": self.diagnostics,
            "candidate_render_pcm_sha256": self.candidate_render_pcm_sha256,
            "full_preview_pcm_sha256": self.full_preview_pcm_sha256,
            "target_waveform_only": self.target_waveform_only,
            "direct_reference_pcm_used": self.direct_reference_pcm_used,
            "delta_oracle_equal": self.delta_oracle_equal,
            "new_clipping_count": self.new_clipping_count,
            "quality_claim": "NONE_UNCALIBRATED_AUDITION_ONLY",
        }
        copied = _json_copy(receipt)
        if not isinstance(copied, dict):
            raise ValidationError("timing repair receipt canonicalization failed")
        return copied


def generate_local_timing_repair(
    target: PCM16Audio,
    plan: MultiReferenceSpanPlan,
    *,
    strategy: str,
    time_mapping: Sequence[TimeMappingKnot],
    reference_role: MultiReferenceRole,
) -> TimingRepairResult:
    """Create an audition-only, pitch-approximate granular timing remap.

    No reference waveform is accepted by this API.  The mapping may be derived
    from reference evidence, but every synthesis grain comes from ``target``.
    """

    if target.channels != 1 or target.sample_rate != plan.sample_rate:
        raise ValidationError("local timing repair requires canonical TARGET_CONVERTED mono PCM")
    if plan.render_span.end_sample > target.frame_count:
        raise ValidationError("local timing repair plan exceeds target timeline")
    if strategy not in _STRATEGIES:
        raise ValidationError("unknown local timing-repair strategy")
    reference_role = _role(reference_role)
    if reference_role not in _TIMING_REFERENCE_ROLES:
        raise ValidationError("reference role is not authorized timing evidence for target-only repair")
    knots = _validate_mapping(
        time_mapping,
        plan.timing_deviation_span,
        plan.render_span,
    )
    deviating_segments = [
        (left, right)
        for left, right in zip(knots, knots[1:])
        if left.output_sample != left.source_sample or right.output_sample != right.source_sample
    ]
    if not deviating_segments:
        raise ValidationError("timing repair mapping has no effect; use the explicit NO_OP Candidate")
    non_identity_span = SampleSpan(
        min(left.output_sample for left, _ in deviating_segments),
        max(right.output_sample for _, right in deviating_segments),
    )
    if not plan.timing_deviation_span.contains(non_identity_span):
        raise ValidationError("timing mapping escaped the declared deviation span")
    # Synthesize the complete declared timing span.  Identity-only support on
    # both sides gives the Hann grains room to converge back to the frozen
    # target before the Phase 1 outer blend reaches its boundary.  This is not
    # a second outer envelope: the Composer still applies blend_span once.
    affected = plan.timing_deviation_span
    window_ms = 40.0
    hop_ms = 10.0
    window_length = max(64, round(plan.sample_rate * window_ms / 1000.0))
    if window_length % 2:
        window_length += 1
    hop = max(1, round(plan.sample_rate * hop_ms / 1000.0))
    if hop >= window_length:
        raise ValidationError("granular repair hop must be shorter than its window")
    half = window_length // 2
    window = [
        0.5 - 0.5 * math.cos(2.0 * math.pi * index / (window_length - 1))
        for index in range(window_length)
    ]
    accumulator = [0.0] * affected.length
    weights = [0.0] * affected.length
    first_center = affected.start_sample - half
    first_center -= (first_center - plan.render_span.start_sample) % hop
    last_center = affected.end_sample + half
    for output_center in range(first_center, last_center + hop, hop):
        source_center = _mapping_sample(knots, float(output_center))
        source_start = source_center - half
        output_start = output_center - half
        for offset, weight in enumerate(window):
            project_sample = output_start + offset
            if project_sample < affected.start_sample or project_sample >= affected.end_sample or weight <= 0.0:
                continue
            source_position = source_start + offset
            if source_position < plan.render_span.start_sample or source_position >= plan.render_span.end_sample - 1:
                continue
            local = project_sample - affected.start_sample
            accumulator[local] += _linear_sample(target.samples, source_position) * weight
            weights[local] += weight
    render = slice_audio(target, plan.render_span)
    for project_sample in range(affected.start_sample, affected.end_sample):
        local = project_sample - affected.start_sample
        if weights[local] <= 1e-12:
            raise ValidationError("granular repair left an uncovered output sample")
        render_index = project_sample - plan.render_span.start_sample
        render.samples[render_index] = _clamp_pcm(round(accumulator[local] / weights[local]))
    preview = compose_candidates(
        target,
        (AdoptedCandidate("candidate_00000000000000000000000000000000", render, plan.repair_spans),),
    )
    actual = _actual_edit(target, preview)
    if actual is None:
        raise ValidationError("timing repair produced no change; use the explicit NO_OP Candidate")
    locality = validate_multi_reference_locality(target, preview, plan=plan)
    if (
        not locality.outside_sample_equal
        or locality.max_abs_error_outside != 0
        or locality.rms_error_outside != 0.0
        or locality.actual_edit_span != actual
    ):
        raise ValidationError("timing repair locality disagrees with actual edit")
    clipping = _new_clipping_count(target, preview)
    delta_equal = all(
        _clamp_pcm(int(source) + (int(candidate) - int(source))) == candidate
        for source, candidate in zip(target.samples, preview.samples)
    )
    parameters = {
        "window_ms": window_ms,
        "hop_ms": hop_ms,
        "window_samples": window_length,
        "hop_samples": hop,
        "window": "hann",
        "mapping_interpolation": "piecewise_linear_output_to_target_source",
        "sample_interpolation": "linear",
        "phase_1_outer_blend_applied_exactly_once": True,
        "hidden_resampling": False,
        "hidden_normalization": False,
        "hidden_time_shift": False,
    }
    diagnostics = {
        "affected_mapping_span": affected.to_dict(),
        "non_identity_mapping_span": non_identity_span.to_dict(),
        "actual_edit_span": actual.to_dict(),
        "changed_sample_count": sum(1 for a, b in zip(target.samples, preview.samples) if a != b),
        "outside_blend_sample_equal": locality.outside_sample_equal,
        "outside_samples_compared": locality.outside_samples_compared,
        "target_waveform_grains_only": True,
        "reference_pcm_samples_consumed": 0,
        "f0_preservation_claim": "UNCONFIRMED_MODEL_FREE_TIME_REMAP",
        "phoneme_correctness": "NOT_EVALUATED",
        "singer_identity": "BLOCKED_NO_QUALIFIED_EVALUATOR",
    }
    return TimingRepairResult(
        strategy,
        render,
        preview,
        actual,
        plan,
        knots,
        reference_role,
        "vocal-repairer.target-only.hann-granular-time-remap",
        parameters,
        diagnostics,
        delta_equal,
        clipping,
    )


def validate_multi_reference_locality(
    current: PCM16Audio,
    preview: PCM16Audio,
    *,
    plan: MultiReferenceSpanPlan,
) -> LocalityReport:
    report = validate_outside_blend(
        current,
        preview,
        spans=plan.repair_spans,
        contract=PcmComparisonContract.identity(current),
        contamination_span=plan.acoustic_contamination_span,
        stable_left_anchor=plan.stable_left_anchor,
        stable_right_anchor=plan.stable_right_anchor,
    )
    if report.outside_sample_equal and (
        report.outside_samples_compared <= 0
        or report.max_abs_error_outside != 0
        or report.rms_error_outside != 0.0
    ):
        raise ValidationError("multi-reference locality summary is internally contradictory")
    return report


@dataclass(frozen=True, slots=True)
class MultiReferenceCandidatePublication:
    candidate_id: str
    execution_id: str
    repair_id: str
    repair_revision_sha256: str
    strategy: str
    base_current_cover_artifact_id: str
    base_current_cover_artifact_sha256: str
    base_current_cover_pcm_sha256: str
    authorized_asset_hashes: tuple[tuple[str, str], ...]
    derived_asset_pcm_hashes: tuple[tuple[str, str], ...]
    analysis_record_sha256: str
    spans: MultiReferenceSpanPlan
    actual_edit_span: SampleSpan
    time_mapping: tuple[TimeMappingKnot, ...]
    candidate_render_wav_sha256: str
    candidate_render_pcm_sha256: str
    full_preview_pcm_sha256: str
    algorithm_id: str
    parameter_sha256: str
    generation_receipt_sha256: str
    reference_role: MultiReferenceRole
    created_at: str
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False
    load_authority: str = "DENIED"
    network_isolation: str = "PARTIAL_BLOCKED"
    phase_2a10_blocker: str = "PHASE_2A10_BLOCKER_NETWORK_ISOLATION"
    automatic_adoption_permitted: bool = False
    direct_reference_pcm_used: bool = False
    clean_target_audio: str = "NOT_PROVIDED"
    schema_version: str = MULTI_REFERENCE_PUBLICATION_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not _CANDIDATE_ID.fullmatch(self.candidate_id):
            raise ValidationError("multi-reference candidate_id must match candidate_[0-9a-f]{32}")
        if not self.execution_id or not self.repair_id or not self.base_current_cover_artifact_id:
            raise ValidationError("publication execution/repair/base identities are required")
        if self.strategy not in _STRATEGIES or self.schema_version != MULTI_REFERENCE_PUBLICATION_SCHEMA:
            raise ValidationError("multi-reference publication strategy/schema is unsupported")
        object.__setattr__(self, "reference_role", _role(self.reference_role))
        if self.reference_role not in _REFERENCE_ROLES:
            raise ValidationError("publication reference role is invalid")
        for value, field in (
            (self.repair_revision_sha256, "repair revision"),
            (self.base_current_cover_artifact_sha256, "base artifact"),
            (self.base_current_cover_pcm_sha256, "base PCM"),
            (self.analysis_record_sha256, "analysis record"),
            (self.candidate_render_wav_sha256, "render WAV"),
            (self.candidate_render_pcm_sha256, "render PCM"),
            (self.full_preview_pcm_sha256, "preview PCM"),
            (self.parameter_sha256, "parameter profile"),
            (self.generation_receipt_sha256, "generation receipt"),
        ):
            _require_sha(value, field)
        self._validate_role_hashes(self.authorized_asset_hashes, "authorized asset")
        self._validate_role_hashes(self.derived_asset_pcm_hashes, "derived asset")
        _validate_mapping(
            self.time_mapping,
            self.spans.timing_deviation_span,
            self.spans.render_span,
        )
        if not self.spans.timing_deviation_span.contains(self.actual_edit_span):
            raise ValidationError("publication actual edit escaped timing span")
        if (
            self.checkpoint_loading_permitted
            or self.production_approved
            or self.load_authority != "DENIED"
            or self.automatic_adoption_permitted
            or self.direct_reference_pcm_used
        ):
            raise ValidationError("multi-reference publication cannot open model/production/adoption authority")
        if self.network_isolation != "PARTIAL_BLOCKED" or self.phase_2a10_blocker != "PHASE_2A10_BLOCKER_NETWORK_ISOLATION":
            raise ValidationError("Phase 2-A.10 network blocker must remain explicit")
        if self.clean_target_audio != "NOT_PROVIDED":
            raise ValidationError("reference evidence is not clean target audio")

    @staticmethod
    def _validate_role_hashes(values: tuple[tuple[str, str], ...], field: str) -> None:
        if len(values) != 4 or {item[0] for item in values} != {role.value for role in MultiReferenceRole}:
            raise ValidationError(f"{field} hashes must bind exactly four roles")
        for role, digest in values:
            MultiReferenceRole(role)
            _require_sha(digest, f"{field} {role}")

    def body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "execution_id": self.execution_id,
            "repair_id": self.repair_id,
            "repair_revision_sha256": self.repair_revision_sha256,
            "strategy": self.strategy,
            "base_current_cover_artifact_id": self.base_current_cover_artifact_id,
            "base_current_cover_artifact_sha256": self.base_current_cover_artifact_sha256,
            "base_current_cover_pcm_sha256": self.base_current_cover_pcm_sha256,
            "authorized_asset_hashes": [
                {"role": role, "file_sha256": digest} for role, digest in self.authorized_asset_hashes
            ],
            "derived_asset_pcm_hashes": [
                {"role": role, "pcm_sha256": digest} for role, digest in self.derived_asset_pcm_hashes
            ],
            "analysis_record_sha256": self.analysis_record_sha256,
            "spans": self.spans.to_dict(),
            "actual_edit_span": self.actual_edit_span.to_dict(),
            "time_mapping": [knot.to_dict() for knot in self.time_mapping],
            "candidate_render_wav_sha256": self.candidate_render_wav_sha256,
            "candidate_render_pcm_sha256": self.candidate_render_pcm_sha256,
            "full_preview_pcm_sha256": self.full_preview_pcm_sha256,
            "algorithm_id": self.algorithm_id,
            "algorithm_version": MULTI_REFERENCE_ALGORITHM_VERSION,
            "parameter_sha256": self.parameter_sha256,
            "generation_receipt_sha256": self.generation_receipt_sha256,
            "reference_role": self.reference_role.value,
            "target_waveform_only": True,
            "direct_reference_pcm_used": self.direct_reference_pcm_used,
            "clean_target_audio": self.clean_target_audio,
            "phoneme_correctness": "NOT_EVALUATED",
            "singer_identity": "BLOCKED_NO_QUALIFIED_EVALUATOR",
            "repair_success": "UNCONFIRMED_PENDING_HUMAN_REVIEW",
            "automatic_adoption_permitted": self.automatic_adoption_permitted,
            "checkpoint_loading_permitted": self.checkpoint_loading_permitted,
            "production_approved": self.production_approved,
            "load_authority": self.load_authority,
            "network_isolation": self.network_isolation,
            "phase_2a10_blocker": self.phase_2a10_blocker,
            "created_at": self.created_at,
        }

    @property
    def publication_sha256(self) -> str:
        return _canonical_sha256(self.body())

    def to_dict(self) -> dict[str, object]:
        return {**self.body(), "publication_sha256": self.publication_sha256}


def build_multi_reference_publication(
    result: TimingRepairResult,
    *,
    candidate_id: str,
    execution_id: str,
    repair_id: str,
    repair_revision_sha256: str,
    base_current_cover_artifact_id: str,
    base_current_cover_artifact_sha256: str,
    base_current_cover_pcm_sha256: str,
    authorized_assets: Sequence[AuthorizedAsset],
    derived_assets: Sequence[DerivedAsset],
    analysis_record_sha256: str,
    created_at: str | None = None,
) -> MultiReferenceCandidatePublication:
    authorized = validate_authorized_assets(authorized_assets)
    derived = validate_derived_assets(derived_assets, authorized)
    _require_sha(analysis_record_sha256, "analysis record")
    return MultiReferenceCandidatePublication(
        candidate_id,
        execution_id,
        repair_id,
        repair_revision_sha256,
        result.strategy,
        base_current_cover_artifact_id,
        base_current_cover_artifact_sha256,
        base_current_cover_pcm_sha256,
        tuple((asset.role.value, asset.file_sha256) for asset in authorized),
        tuple((asset.role.value, asset.pcm_sha256) for asset in derived),
        analysis_record_sha256,
        result.spans,
        result.actual_edit_span,
        result.time_mapping,
        result.candidate_render_wav_sha256,
        result.candidate_render_pcm_sha256,
        result.full_preview_pcm_sha256,
        result.algorithm_id,
        result.parameter_sha256,
        _canonical_sha256(result.receipt()),
        result.reference_role,
        created_at or utc_now(),
    )


@dataclass(frozen=True, slots=True)
class BlindAuditionPreparation:
    candidate_order: tuple[str, ...]
    blind_labels: tuple[tuple[str, str], ...]
    no_op_candidate_id: str
    review_status: str
    automatic_adoption_permitted: bool = False
    randomization_seed_sha256: str = ""
    target_baseline_pcm_sha256: str | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        if len(self.candidate_order) != 3 or len(set(self.candidate_order)) != 3:
            raise ValidationError("blind audition requires three Candidate identities including NO_OP")
        for candidate_id in self.candidate_order:
            if not isinstance(candidate_id, str) or not _CANDIDATE_ID.fullmatch(candidate_id):
                raise ValidationError("blind audition Candidate ID is malformed")
        if self.no_op_candidate_id not in self.candidate_order:
            raise ValidationError("blind audition Candidate set must contain the declared NO_OP")
        label_ids = {candidate_id for candidate_id, _ in self.blind_labels}
        labels = {label for _, label in self.blind_labels}
        if (
            len(self.blind_labels) != 3
            or label_ids != set(self.candidate_order)
            or labels != {"A", "B", "C"}
        ):
            raise ValidationError("blind labels must bind A-C to all three Candidates exactly once")
        _require_sha(self.randomization_seed_sha256, "blind ordering seed")
        if self.target_baseline_pcm_sha256 is not None:
            _require_sha(self.target_baseline_pcm_sha256, "blind target baseline PCM")
        if self.review_status != "PENDING" or self.automatic_adoption_permitted:
            raise ValidationError("blind preparation cannot claim completed review or adoption")

    @property
    def preparation_sha256(self) -> str:
        return _canonical_sha256(self.body())

    @property
    def four_item_order(self) -> tuple[str, ...]:
        """Deterministic blind order including the explicit target duplicate."""

        values = (*self.candidate_order, "TARGET_CONVERTED_BASELINE")
        return tuple(
            sorted(
                values,
                key=lambda value: sha256(
                    f"{self.randomization_seed_sha256}:{value}".encode("utf-8")
                ).digest(),
            )
        )

    def body(self) -> dict[str, object]:
        four_item_labels = [
            {"blind_label": chr(ord("A") + index), "item_identity": identity}
            for index, identity in enumerate(self.four_item_order)
        ]
        return {
            "candidate_order": list(self.candidate_order),
            "blind_labels": [
                {"candidate_id": candidate_id, "label": label}
                for candidate_id, label in self.blind_labels
            ],
            "no_op_candidate_id": self.no_op_candidate_id,
            "target_baseline_pcm_sha256": self.target_baseline_pcm_sha256,
            "randomization_seed_sha256": self.randomization_seed_sha256,
            "duplicate_control_group": ["TARGET_CONVERTED", self.no_op_candidate_id],
            "duplicate_control_semantics": "IDENTICAL_PCM_INTENTIONAL_DO_NOT_TREAT_AS_DISTINCT_SIGNAL",
            "four_item_protocol": {
                "status": "PREPARED_NOT_COMPLETED",
                "items": four_item_labels,
                "item_count": 4,
                "target_baseline_is_separate_audition_item": True,
            },
            "primary_question": "Which preserves the target performance while approaching the intended pronunciation and singing pattern?",
            "secondary_axes": ["pronunciation", "timing", "naturalness", "singer_preservation"],
            "review_status": self.review_status,
            "selected_candidate_id": None,
            "automatic_adoption_permitted": self.automatic_adoption_permitted,
            "created_at": self.created_at,
        }

    def to_dict(self) -> dict[str, object]:
        return {**self.body(), "preparation_sha256": self.preparation_sha256}


def build_blind_audition_preparation(
    publication_a: MultiReferenceCandidatePublication,
    publication_b: MultiReferenceCandidatePublication,
    *,
    target_pcm_sha256: str,
    no_op_candidate_id: str | None,
    seed: str,
    preparation_id: str,
    created_at: str | None = None,
) -> BlindAuditionPreparation:
    if publication_a.strategy == publication_b.strategy:
        raise ValidationError("blind audition requires the two distinct timing strategies")
    _require_sha(target_pcm_sha256, "blind target PCM")
    seed_sha = sha256(seed.encode("utf-8")).hexdigest().upper()
    if no_op_candidate_id is None or not _CANDIDATE_ID.fullmatch(no_op_candidate_id):
        raise ValidationError("blind audition requires a formal NO_OP Candidate ID")
    candidate_ids = [publication_a.candidate_id, publication_b.candidate_id, no_op_candidate_id]
    order = tuple(
        sorted(candidate_ids, key=lambda candidate_id: sha256(f"{seed}:{candidate_id}".encode("utf-8")).digest())
    )
    labels = tuple((candidate_id, chr(ord("A") + index)) for index, candidate_id in enumerate(order))
    return BlindAuditionPreparation(
        order,
        labels,
        no_op_candidate_id,
        "PENDING",
        False,
        seed_sha,
        target_pcm_sha256,
        created_at or utc_now(),
    )


def build_sanitized_phase2i_record(
    *,
    run_id: str | None = None,
    case_id: str | None = None,
    authorized_assets: Sequence[AuthorizedAsset],
    derived_assets: Sequence[DerivedAsset],
    publications: Sequence[MultiReferenceCandidatePublication],
    blind_audition: BlindAuditionPreparation | None = None,
    blind_preparation: BlindAuditionPreparation | None = None,
    analysis_record_sha256: str | None = None,
    human_hint: HumanSemanticHint | None = None,
    spans: MultiReferenceSpanPlan | None = None,
    alignments: Sequence[AlignmentObservation] = (),
    analysis_summary: Mapping[str, object] | None = None,
    created_at: str | None = None,
) -> dict[str, object]:
    authorized = validate_authorized_assets(authorized_assets)
    derived = validate_derived_assets(derived_assets, authorized)
    identity = run_id or case_id
    if not isinstance(identity, str) or not identity:
        raise ValidationError("Phase 2-I run/case identity is required")
    blind = blind_audition or blind_preparation
    if blind is None or (blind_audition is not None and blind_preparation is not None):
        raise ValidationError("exactly one blind audition preparation is required")
    if analysis_record_sha256 is not None:
        _require_sha(analysis_record_sha256, "analysis record")
    if human_hint is not None or spans is not None:
        if human_hint is None or spans is None:
            raise ValidationError("human hint and span plan must be supplied together")
        if human_hint.span != spans.semantic_span or human_hint.sample_rate != spans.sample_rate:
            raise ValidationError("human hint must bind the Phase 2-I semantic span")
    if len(publications) != 2 or {item.strategy for item in publications} != _STRATEGIES:
        raise ValidationError("sanitized Phase 2-I record requires Candidate A and B")
    if spans is not None and any(item.spans != spans for item in publications):
        raise ValidationError("Candidate publications do not share the case span plan")
    alignment_pairs = {(item.reference_role, item.observed_role) for item in alignments}
    required_pairs = {
        (MultiReferenceRole.ORIGINAL_REFERENCE, MultiReferenceRole.ORIGINAL_CONVERTED),
        (MultiReferenceRole.GUIDE_REFERENCE, MultiReferenceRole.TARGET_CONVERTED),
        (MultiReferenceRole.ORIGINAL_REFERENCE, MultiReferenceRole.TARGET_CONVERTED),
    }
    if alignments and not required_pairs.issubset(alignment_pairs):
        raise ValidationError("multi-reference evidence is missing a required comparison pair")
    summary = _json_copy(dict(analysis_summary or {}))
    _require_sanitized(summary, "analysis_summary")
    record: dict[str, object] = {
        "schema_version": MULTI_REFERENCE_SCHEMA,
        "run_id": identity,
        "asset_scope": "EXACTLY_FOUR_USER_AUTHORIZED_FILES_NO_FOLDER_SCAN",
        "authorized_assets": [asset.to_dict() for asset in authorized],
        "derived_assets": [asset.to_dict() for asset in derived],
        "analysis_record_sha256": analysis_record_sha256,
        "human_problem_span": None if human_hint is None else human_hint.to_dict(),
        "span_plan": None if spans is None else spans.to_dict(),
        "alignments": [item.to_dict() for item in alignments],
        "analysis_summary": summary,
        "candidates": [
            *[item.to_dict() for item in publications],
            {
                "candidate_id": blind.no_op_candidate_id,
                "candidate_type": "NO_OP",
                "pcm_identity": "EXACT_TARGET_CONVERTED",
                "repair_claim": "NONE",
                "automatic_adoption_permitted": False,
            },
        ],
        "human_audition": blind.to_dict(),
        "result": {
            "status": "PARTIAL",
            "technical_candidate_generation": "SUCCESS",
            "locality": "CONFIRMED_SAMPLE_EXACT_OUTSIDE_BLEND",
            "phoneme_correctness": "NOT_EVALUATED",
            "singer_identity": "BLOCKED_NO_QUALIFIED_EVALUATOR",
            "repair_success": "UNCONFIRMED_PENDING_HUMAN_REVIEW",
        },
        "security": {
            "checkpoint_load": False,
            "deserialize": False,
            "rvc_inference": False,
            "seed_vc_inference": False,
            "singer_inference": False,
            "cuda_model_init": False,
            "model_download": False,
            "dependency_install": False,
            "applio_modified": False,
            "firewall_modified": False,
            "appcontainer_modified": False,
            "private_audio_committed": False,
            "checkpoint_loading_permitted": False,
            "production_approved": False,
            "load_authority": "DENIED",
            "network_isolation": "PARTIAL_BLOCKED",
            "phase_2a10_blocker": "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
        },
        "created_at": created_at or utc_now(),
    }
    _require_sanitized(record)
    record["record_sha256"] = _canonical_sha256(record)
    return record


def verify_sanitized_phase2i_record(record: Mapping[str, object]) -> None:
    copied = _json_copy(dict(record))
    if not isinstance(copied, dict):
        raise ValidationError("Phase 2-I record must be an object")
    expected = copied.pop("record_sha256", None)
    _require_sha(expected, "Phase 2-I record")
    _require_sanitized(copied)
    if _canonical_sha256(copied) != expected:
        raise ValidationError("Phase 2-I canonical record hash mismatch")
    if copied.get("asset_scope") != "EXACTLY_FOUR_USER_AUTHORIZED_FILES_NO_FOLDER_SCAN":
        raise ValidationError("Phase 2-I asset scope is not closed")


__all__ = [
    "AlignmentObservation",
    "AuthorizedAsset",
    "BlindAuditionPreparation",
    "DerivedAsset",
    "HumanSemanticHint",
    "LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR",
    "MULTI_REFERENCE_ALGORITHM_VERSION",
    "MULTI_REFERENCE_PUBLICATION_SCHEMA",
    "MULTI_REFERENCE_SCHEMA",
    "MultiReferenceCandidatePublication",
    "MultiReferenceRole",
    "MultiReferenceSpanPlan",
    "REFERENCE_GUIDED_TARGET_GRAIN_REMAP",
    "TimeMappingKnot",
    "TimingRepairResult",
    "build_blind_audition_preparation",
    "build_multi_reference_publication",
    "build_sanitized_phase2i_record",
    "estimate_global_alignment",
    "estimate_local_dtw_alignment",
    "generate_local_timing_repair",
    "seconds_to_sample",
    "validate_authorized_assets",
    "validate_derived_assets",
    "validate_multi_reference_locality",
    "verify_sanitized_phase2i_record",
]
