"""Deterministic, model-free qualification runtime for F0/VUV/RMS controls.

This module intentionally contains no model framework, network, subprocess, or CUDA
integration.  It proves the frozen artifact encodings and sample-domain mapping with
PCM input only; it is not a production-quality pitch extractor.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from hashlib import sha256
from statistics import median

from ..audio import PCM16Audio, encode_pcm16_wav
from ..domain import SampleSpan
from ..errors import ValidationError
from .artifacts import (
    ControlArtifactEnvelope,
    ExtractionRuntimeIdentity,
    MissingFramePolicy,
    OriginalControlArtifactSet,
)
from .contracts import (
    ControlArtifactReference,
    ControlDataFormat,
    ControlInterpolation,
    ControlRole,
)


QUALIFICATION_EXTRACTOR_ID = "vocal_repairer.synthetic_pcm_controls"
QUALIFICATION_EXTRACTOR_VERSION = "1.0.0"
CONTROL_SCHEMA_VERSION = "vocal-repairer.control-artifact/1.0"


def _digest(payload: bytes) -> str:
    return sha256(payload).hexdigest().upper()


def _canonical_digest(value: object) -> str:
    return _digest(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    )


def _ensure_finite(values: tuple[float, ...], field: str) -> None:
    if any(not math.isfinite(value) for value in values):
        raise ValidationError(f"{field} contains NaN or infinity")


@dataclass(frozen=True, slots=True)
class ControlFrameSeries:
    """Decoded control frames after strict payload verification."""

    f0_hz: tuple[float, ...]
    vuv: tuple[int, ...]
    rms_linear: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.f0_hz or not (len(self.f0_hz) == len(self.vuv) == len(self.rms_linear)):
            raise ValidationError("F0/VUV/RMS frame series must be non-empty and aligned")
        _ensure_finite(self.f0_hz, "F0")
        _ensure_finite(self.rms_linear, "RMS")
        if any(value < 0.0 for value in self.f0_hz):
            raise ValidationError("F0 values cannot be negative")
        if any(value not in (0, 1) for value in self.vuv):
            raise ValidationError("VUV values must be exactly zero or one")
        if any(value < 0.0 or value > 1.0 for value in self.rms_linear):
            raise ValidationError("linear RMS values must be in [0, 1]")
        for f0, voiced in zip(self.f0_hz, self.vuv, strict=True):
            if (voiced == 0 and f0 != 0.0) or (voiced == 1 and f0 <= 0.0):
                raise ValidationError("F0 zero/unvoiced semantics disagree with VUV")


@dataclass(frozen=True, slots=True)
class ControlArtifactPayloadSet:
    """Immutable bytes plus their exact metadata envelope."""

    artifacts: OriginalControlArtifactSet
    f0_payload: bytes
    vuv_payload: bytes
    rms_payload: bytes

    def verified_frames(self) -> ControlFrameSeries:
        return ControlArtifactCodec.decode_set(self)

    def values_at_sample(self, project_sample: int) -> tuple[float, int, float]:
        frames = self.verified_frames()
        reference = self.artifacts.f0.reference
        index = reference.frame_index_for_sample(project_sample)
        offset = project_sample - (
            reference.frame_origin_sample + index * reference.hop_length_samples
        )
        fraction = offset / reference.hop_length_samples
        next_index = min(index + 1, reference.frame_count - 1)
        if frames.vuv[index] == 1 and frames.vuv[next_index] == 1:
            f0 = frames.f0_hz[index] + (frames.f0_hz[next_index] - frames.f0_hz[index]) * fraction
        else:
            f0 = frames.f0_hz[index]
        rms = frames.rms_linear[index] + (
            frames.rms_linear[next_index] - frames.rms_linear[index]
        ) * fraction
        voiced = frames.vuv[index]
        if voiced == 0:
            f0 = 0.0
        return f0, voiced, rms


class ControlArtifactCodec:
    """Frozen little-endian wire codec; rejects malformed/non-finite payloads."""

    @staticmethod
    def _encode_f32(values: tuple[float, ...]) -> bytes:
        _ensure_finite(values, "float control")
        return struct.pack(f"<{len(values)}f", *values)

    @classmethod
    def encode(cls, frames: ControlFrameSeries) -> tuple[bytes, bytes, bytes]:
        return (
            cls._encode_f32(frames.f0_hz),
            bytes(frames.vuv),
            cls._encode_f32(frames.rms_linear),
        )

    @staticmethod
    def _decode_one(envelope: ControlArtifactEnvelope, payload: bytes) -> tuple[float | int, ...]:
        reference = envelope.reference
        if len(payload) != reference.byte_size or _digest(payload) != reference.sha256_digest:
            raise ValidationError("control payload identity does not match its reference")
        if reference.data_format == ControlDataFormat.U8_BINARY_ZERO_UNVOICED:
            values: tuple[float | int, ...] = tuple(payload)
        else:
            try:
                values = struct.unpack(f"<{reference.frame_count}f", payload)
            except struct.error as exc:
                raise ValidationError("float control payload is malformed") from exc
            if any(not math.isfinite(float(value)) for value in values):
                raise ValidationError("float control payload contains NaN or infinity")
        if len(values) != reference.frame_count:
            raise ValidationError("control payload frame count is invalid")
        return values

    @classmethod
    def decode_set(cls, payloads: ControlArtifactPayloadSet) -> ControlFrameSeries:
        if not isinstance(payloads.artifacts, OriginalControlArtifactSet):
            raise ValidationError("control payload set requires artifact metadata")
        f0 = cls._decode_one(payloads.artifacts.f0, payloads.f0_payload)
        vuv = cls._decode_one(payloads.artifacts.vuv, payloads.vuv_payload)
        rms = cls._decode_one(payloads.artifacts.rms, payloads.rms_payload)
        return ControlFrameSeries(
            tuple(float(value) for value in f0),
            tuple(int(value) for value in vuv),
            tuple(float(value) for value in rms),
        )


class DeterministicPcmControlExtractor:
    """Qualification-only zero-crossing extractor for synthetic/non-model PCM."""

    def __init__(
        self,
        *,
        hop_milliseconds: int = 10,
        window_milliseconds: int = 40,
        voiced_rms_threshold: float = 0.005,
        minimum_f0_hz: float = 50.0,
        maximum_f0_hz: float = 1200.0,
    ) -> None:
        if hop_milliseconds <= 0 or window_milliseconds < hop_milliseconds:
            raise ValidationError("control frame timing is invalid")
        if not 0.0 <= voiced_rms_threshold <= 1.0:
            raise ValidationError("voiced RMS threshold is invalid")
        if minimum_f0_hz <= 0 or maximum_f0_hz <= minimum_f0_hz:
            raise ValidationError("F0 qualification range is invalid")
        self.parameters = {
            "hop_milliseconds": hop_milliseconds,
            "window_milliseconds": window_milliseconds,
            "voiced_rms_threshold": voiced_rms_threshold,
            "minimum_f0_hz": minimum_f0_hz,
            "maximum_f0_hz": maximum_f0_hz,
            "algorithm": "positive_zero_crossing_median_period",
            "final_window": "clip_to_render_span_no_padding",
        }

    def extract(
        self,
        audio: PCM16Audio,
        *,
        render_span: SampleSpan,
        source_artifact_id: str,
    ) -> ControlArtifactPayloadSet:
        if audio.channels != 1 or audio.sample_rate not in (44_100, 48_000):
            raise ValidationError("qualification control extraction requires canonical mono PCM")
        if audio.frame_count != render_span.length:
            raise ValidationError("localized PCM length must equal render_span length")
        hop = audio.sample_rate * self.parameters["hop_milliseconds"] // 1000
        window = audio.sample_rate * self.parameters["window_milliseconds"] // 1000
        frame_count = (audio.frame_count + hop - 1) // hop
        f0_values: list[float] = []
        vuv_values: list[int] = []
        rms_values: list[float] = []
        for frame_index in range(frame_count):
            start = frame_index * hop
            end = min(start + window, audio.frame_count)
            samples = audio.samples[start:end]
            rms = math.sqrt(sum(float(value) * float(value) for value in samples) / len(samples)) / 32768.0
            crossings = [
                local
                for local in range(1, len(samples))
                if samples[local - 1] <= 0 < samples[local]
            ]
            f0 = 0.0
            if len(crossings) >= 2 and rms >= self.parameters["voiced_rms_threshold"]:
                periods = [right - left for left, right in zip(crossings, crossings[1:])]
                candidate = audio.sample_rate / float(median(periods))
                if self.parameters["minimum_f0_hz"] <= candidate <= self.parameters["maximum_f0_hz"]:
                    f0 = candidate
            voiced = int(f0 > 0.0)
            f0_values.append(f0)
            vuv_values.append(voiced)
            rms_values.append(rms)

        frames = ControlFrameSeries(tuple(f0_values), tuple(vuv_values), tuple(rms_values))
        f0_payload, vuv_payload, rms_payload = ControlArtifactCodec.encode(frames)
        source_hash = _digest(encode_pcm16_wav(audio))
        params_hash = _canonical_digest(self.parameters)
        runtime_hash = _canonical_digest(
            {
                "extractor_id": QUALIFICATION_EXTRACTOR_ID,
                "extractor_version": QUALIFICATION_EXTRACTOR_VERSION,
                "stdlib_only": True,
                "production_eligible": False,
            }
        )
        runtime = ExtractionRuntimeIdentity(
            runtime_id="phase2a8.synthetic_pcm",
            runtime_sha256=runtime_hash,
            extractor_id=QUALIFICATION_EXTRACTOR_ID,
            extractor_version=QUALIFICATION_EXTRACTOR_VERSION,
            parameters_sha256=params_hash,
        )

        def envelope(role: ControlRole, payload: bytes) -> ControlArtifactEnvelope:
            data_format, interpolation = {
                ControlRole.ORIGINAL_F0: (
                    ControlDataFormat.F32_LE_HZ_ZERO_UNVOICED,
                    ControlInterpolation.LINEAR,
                ),
                ControlRole.ORIGINAL_VUV: (
                    ControlDataFormat.U8_BINARY_ZERO_UNVOICED,
                    ControlInterpolation.STEP,
                ),
                ControlRole.ORIGINAL_RMS_ENVELOPE: (
                    ControlDataFormat.F32_LE_LINEAR_RMS,
                    ControlInterpolation.LINEAR,
                ),
            }[role]
            reference = ControlArtifactReference(
                artifact_id=f"{source_artifact_id}.{role.value}",
                sha256_digest=_digest(payload),
                source_audio_sha256=source_hash,
                role=role,
                data_format=data_format,
                interpolation=interpolation,
                covered_span=render_span,
                frame_origin_sample=render_span.start_sample,
                frame_count=frame_count,
                hop_length_samples=hop,
                window_length_samples=window,
                byte_size=len(payload),
            )
            return ControlArtifactEnvelope(
                schema_version=CONTROL_SCHEMA_VERSION,
                reference=reference,
                project_sample_rate=audio.sample_rate,
                missing_frame_policy=MissingFramePolicy.FAIL,
                maximum_interpolation_gap_frames=0,
                source_artifact_id=source_artifact_id,
                extraction_runtime=runtime,
            )

        artifacts = OriginalControlArtifactSet(
            f0=envelope(ControlRole.ORIGINAL_F0, f0_payload),
            vuv=envelope(ControlRole.ORIGINAL_VUV, vuv_payload),
            rms=envelope(ControlRole.ORIGINAL_RMS_ENVELOPE, rms_payload),
        )
        result = ControlArtifactPayloadSet(artifacts, f0_payload, vuv_payload, rms_payload)
        result.verified_frames()
        return result
