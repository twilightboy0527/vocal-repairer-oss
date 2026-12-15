"""Pure, non-model proof of the pinned RVC external-F0 tensor boundary.

The constants mirror RVC commit 81eed5e8... `infer/vc/pipeline.py` and the
ContentVec/HuBERT convolutional front end.  No torch/model/CUDA import occurs.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from ..domain import SampleSpan
from ..errors import ValidationError
from ..guide_pipeline.control_runtime import ControlFrameSeries


PINNED_RVC_COMMIT = "81eed5e8f68b6bed1789f682fe78cdd324495afc"
RVC_INPUT_SAMPLE_RATE = 16_000
RVC_HOP_SAMPLES = 160
RVC_FRAMES_PER_SECOND = 100
CONTENT_CONV_KERNELS = (10, 3, 3, 3, 3, 2, 2)
CONTENT_CONV_STRIDES = (5, 2, 2, 2, 2, 2, 2)
MINIMUM_F0_HZ = 50.0
MAXIMUM_F0_HZ = 1100.0
MAXIMUM_LOCAL_WINDOW_FRAMES = 3_000


def _content_encoder_frame_count(audio_samples_16k: int) -> int:
    length = audio_samples_16k
    for kernel, stride in zip(CONTENT_CONV_KERNELS, CONTENT_CONV_STRIDES, strict=True):
        if length < kernel:
            return 0
        length = (length - kernel) // stride + 1
    return length


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _reflect_index(index: int, length: int) -> int:
    if length == 1:
        return 0
    while index < 0 or index >= length:
        if index < 0:
            index = -index
        if index >= length:
            index = 2 * length - 2 - index
    return index


def _rvc_coarse_pitch(f0_hz: float) -> int:
    if f0_hz == 0.0:
        return 1
    mel_min = 1127.0 * math.log(1.0 + MINIMUM_F0_HZ / 700.0)
    mel_max = 1127.0 * math.log(1.0 + MAXIMUM_F0_HZ / 700.0)
    mel = 1127.0 * math.log(1.0 + f0_hz / 700.0)
    mapped = (mel - mel_min) * 254.0 / (mel_max - mel_min) + 1.0
    return min(255, max(1, int(round(mapped))))


@dataclass(frozen=True, slots=True)
class RvcFramePlan:
    project_sample_rate: int
    render_span: SampleSpan
    project_hop_samples: int
    source_frame_count: int
    source_audio_samples_16k: int
    internal_pad_seconds: int
    internal_pad_frames_each_side: int
    padded_audio_samples_16k: int
    audio_p_len: int
    raw_content_frame_count: int
    doubled_content_frame_count: int
    effective_p_len: int
    explicit_tail_frames_dropped: int
    output_duration_status: str = "unknown_checkpoint_config_dependent"

    def __post_init__(self) -> None:
        if self.project_sample_rate not in (44_100, 48_000):
            raise ValidationError("RVC frame plan requires a canonical project rate")
        if self.render_span.length % self.project_hop_samples:
            raise ValidationError("external-F0 inference span must contain exact 10 ms frames")
        if self.source_frame_count < 1 or self.source_frame_count > MAXIMUM_LOCAL_WINDOW_FRAMES:
            raise ValidationError("external-F0 local window must contain 1 to 3000 frames")
        if self.source_audio_samples_16k != self.source_frame_count * RVC_HOP_SAMPLES:
            raise ValidationError("project samples do not map exactly to the 16 kHz RVC grid")
        if self.audio_p_len != self.source_frame_count + 2 * self.internal_pad_frames_each_side:
            raise ValidationError("audio p_len does not match source plus internal reflection context")
        if self.effective_p_len != min(self.audio_p_len, self.doubled_content_frame_count):
            raise ValidationError("effective p_len must match pinned RVC content clamp")
        if self.explicit_tail_frames_dropped != self.audio_p_len - self.effective_p_len:
            raise ValidationError("RVC tail truncation accounting is inconsistent")

    @classmethod
    def create(
        cls,
        *,
        project_sample_rate: int,
        render_span: SampleSpan,
        internal_pad_seconds: int,
    ) -> "RvcFramePlan":
        if project_sample_rate not in (44_100, 48_000):
            raise ValidationError("RVC frame plan requires 44.1 or 48 kHz")
        if not isinstance(internal_pad_seconds, int) or isinstance(internal_pad_seconds, bool) or internal_pad_seconds < 0:
            raise ValidationError("RVC internal pad must be a non-negative integer second count")
        hop = project_sample_rate // RVC_FRAMES_PER_SECOND
        if render_span.length % hop:
            raise ValidationError("external-F0 inference span must be expanded to a 10 ms boundary")
        source_frames = render_span.length // hop
        if source_frames < 1 or source_frames > MAXIMUM_LOCAL_WINDOW_FRAMES:
            raise ValidationError("external-F0 local window must contain 1 to 3000 frames")
        source_16k = source_frames * RVC_HOP_SAMPLES
        pad_frames = internal_pad_seconds * RVC_FRAMES_PER_SECOND
        padded_16k = source_16k + 2 * pad_frames * RVC_HOP_SAMPLES
        audio_p_len = padded_16k // RVC_HOP_SAMPLES
        content_raw = _content_encoder_frame_count(padded_16k)
        doubled = content_raw * 2
        effective = min(audio_p_len, doubled)
        if effective < 1:
            raise ValidationError("external-F0 window is too short for the content encoder")
        return cls(
            project_sample_rate,
            render_span,
            hop,
            source_frames,
            source_16k,
            internal_pad_seconds,
            pad_frames,
            padded_16k,
            audio_p_len,
            content_raw,
            doubled,
            effective,
            audio_p_len - effective,
        )


@dataclass(frozen=True, slots=True)
class RvcExternalF0TensorPlan:
    frame_plan: RvcFramePlan
    coarse_pitch: tuple[int, ...]
    continuous_f0: tuple[float, ...]
    vuv: tuple[int, ...]
    coarse_shape: tuple[int, int]
    continuous_shape: tuple[int, int]
    coarse_dtype: str = "torch.int64"
    continuous_dtype: str = "torch.float32"
    vuv_policy: str = "zero_continuous_f0_when_unvoiced"
    hidden_reestimation: bool = False

    def __post_init__(self) -> None:
        length = self.frame_plan.effective_p_len
        if not (len(self.coarse_pitch) == len(self.continuous_f0) == len(self.vuv) == length):
            raise ValidationError("RVC external-F0 tensors must equal effective p_len")
        if self.coarse_shape != (1, length) or self.continuous_shape != (1, length):
            raise ValidationError("RVC external-F0 tensor shape must be [1, p_len]")
        if any(value < 1 or value > 255 for value in self.coarse_pitch):
            raise ValidationError("RVC coarse pitch must be in [1,255]")
        if any(value not in (0, 1) for value in self.vuv):
            raise ValidationError("RVC VUV values must be binary")
        if any((voiced == 0 and f0 != 0.0) or (voiced == 1 and not MINIMUM_F0_HZ <= f0 <= MAXIMUM_F0_HZ) for f0, voiced in zip(self.continuous_f0, self.vuv, strict=True)):
            raise ValidationError("RVC continuous F0 and VUV semantics disagree")
        if self.hidden_reestimation:
            raise ValidationError("strict external-F0 route cannot re-estimate pitch")


class StrictRvcExternalF0Mapper:
    """Map verified 10 ms controls to the pinned RVC tensor handoff."""

    @staticmethod
    def map(
        frames: ControlFrameSeries,
        plan: RvcFramePlan,
        *,
        pitch_shift_semitones: int = 0,
    ) -> RvcExternalF0TensorPlan:
        if len(frames.f0_hz) != plan.source_frame_count:
            raise ValidationError("external F0 source frame count does not match inference audio")
        if not isinstance(pitch_shift_semitones, int) or isinstance(pitch_shift_semitones, bool) or not -24 <= pitch_shift_semitones <= 24:
            raise ValidationError("RVC pitch shift must be an integer in [-24,24]")
        shift = 2.0 ** (pitch_shift_semitones / 12.0)
        padded_f0: list[float] = []
        padded_vuv: list[int] = []
        pad = plan.internal_pad_frames_each_side
        for index in range(-pad, plan.source_frame_count + pad):
            source_index = _reflect_index(index, plan.source_frame_count)
            voiced = frames.vuv[source_index]
            value = frames.f0_hz[source_index] * shift if voiced else 0.0
            if voiced and not MINIMUM_F0_HZ <= value <= MAXIMUM_F0_HZ:
                raise ValidationError("shifted external F0 is outside the pinned RVC range")
            padded_vuv.append(voiced)
            padded_f0.append(_float32(value))
        if len(padded_f0) != plan.audio_p_len:
            raise ValidationError("external F0 reflection padding did not produce audio p_len")
        continuous = tuple(padded_f0[: plan.effective_p_len])
        vuv = tuple(padded_vuv[: plan.effective_p_len])
        coarse = tuple(_rvc_coarse_pitch(value) for value in continuous)
        return RvcExternalF0TensorPlan(
            plan,
            coarse,
            continuous,
            vuv,
            (1, plan.effective_p_len),
            (1, plan.effective_p_len),
        )
