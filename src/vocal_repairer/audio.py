from __future__ import annotations

import io
import math
import sys
import wave
from array import array
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Iterable, Sequence

from .domain import RepairSpans, SampleSpan
from .errors import UnsupportedAudioError, ValidationError

INT16_MIN = -32_768
INT16_MAX = 32_767
MIN_INPUT_SAMPLE_RATE = 8_000
MAX_INPUT_SAMPLE_RATE = 384_000


def _round_half_even(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(numerator), denominator)
    doubled = remainder * 2
    if doubled > denominator or (doubled == denominator and quotient % 2 == 1):
        quotient += 1
    return sign * quotient


def _clamp_int16(value: int) -> int:
    return min(INT16_MAX, max(INT16_MIN, value))


@dataclass(slots=True)
class PCM16Audio:
    sample_rate: int
    channels: int
    samples: array

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValidationError("audio sample rate must be positive")
        if self.channels not in (1, 2):
            raise UnsupportedAudioError("Phase 1 supports mono or stereo WAV input")
        if self.samples.typecode != "h":
            raise ValidationError("PCM16Audio samples must use signed 16-bit storage")
        if len(self.samples) % self.channels:
            raise ValidationError("interleaved sample count is not divisible by channel count")

    @property
    def frame_count(self) -> int:
        return len(self.samples) // self.channels

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.sample_rate

    def copy(self) -> "PCM16Audio":
        return PCM16Audio(self.sample_rate, self.channels, array("h", self.samples))


def decode_pcm16_wav(payload: bytes) -> PCM16Audio:
    try:
        with wave.open(io.BytesIO(payload), "rb") as reader:
            channels = reader.getnchannels()
            sample_width = reader.getsampwidth()
            sample_rate = reader.getframerate()
            compression = reader.getcomptype()
            frame_count = reader.getnframes()
            if compression != "NONE":
                raise UnsupportedAudioError("compressed WAV is not supported in Phase 1")
            if sample_width != 2:
                raise UnsupportedAudioError("Phase 1 supports PCM 16-bit WAV only")
            if channels not in (1, 2):
                raise UnsupportedAudioError("Phase 1 supports mono or stereo WAV only")
            if sample_rate < MIN_INPUT_SAMPLE_RATE or sample_rate > MAX_INPUT_SAMPLE_RATE:
                raise UnsupportedAudioError(
                    f"input sample rate must be between {MIN_INPUT_SAMPLE_RATE} and {MAX_INPUT_SAMPLE_RATE} Hz"
                )
            raw = reader.readframes(frame_count)
    except (wave.Error, EOFError) as exc:
        raise UnsupportedAudioError("file is not a readable PCM WAV") from exc
    expected_bytes = frame_count * channels * sample_width
    if len(raw) != expected_bytes:
        raise UnsupportedAudioError("WAV frame data is truncated")
    samples = array("h")
    try:
        samples.frombytes(raw)
    except ValueError as exc:
        raise UnsupportedAudioError("WAV frame data is malformed") from exc
    if sys.byteorder != "little":
        samples.byteswap()
    return PCM16Audio(sample_rate, channels, samples)


def read_pcm16_wav(path: Path) -> PCM16Audio:
    return decode_pcm16_wav(path.read_bytes())


def encode_pcm16_wav(audio: PCM16Audio) -> bytes:
    raw = array("h", audio.samples)
    if sys.byteorder != "little":
        raw.byteswap()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(audio.channels)
        writer.setsampwidth(2)
        writer.setframerate(audio.sample_rate)
        writer.writeframes(raw.tobytes())
    return buffer.getvalue()


def write_pcm16_wav(path: Path, audio: PCM16Audio) -> None:
    path.write_bytes(encode_pcm16_wav(audio))


def downmix_to_mono(audio: PCM16Audio) -> PCM16Audio:
    if audio.channels == 1:
        return audio.copy()
    output = array("h")
    for index in range(0, len(audio.samples), 2):
        output.append(_round_half_even(audio.samples[index] + audio.samples[index + 1], 2))
    return PCM16Audio(audio.sample_rate, 1, output)


def resample_linear(audio: PCM16Audio, target_sample_rate: int) -> PCM16Audio:
    """Deterministic dependency-free Phase 1 resampler.

    This is intentionally a baseline implementation. A production-quality
    resampler can replace it behind the same Audio Core boundary later.
    """

    if audio.channels != 1:
        raise ValidationError("resampling requires canonical mono audio")
    if target_sample_rate <= 0:
        raise ValidationError("target sample rate must be positive")
    if target_sample_rate == audio.sample_rate:
        return audio.copy()
    if audio.frame_count == 0:
        return PCM16Audio(target_sample_rate, 1, array("h"))

    target_count = _round_half_even(audio.frame_count * target_sample_rate, audio.sample_rate)
    output = array("h")
    for target_index in range(target_count):
        position_numerator = target_index * audio.sample_rate
        source_index, remainder = divmod(position_numerator, target_sample_rate)
        if source_index >= audio.frame_count - 1:
            output.append(audio.samples[-1])
            continue
        left = audio.samples[source_index]
        right = audio.samples[source_index + 1]
        interpolated = _round_half_even(
            left * (target_sample_rate - remainder) + right * remainder,
            target_sample_rate,
        )
        output.append(_clamp_int16(interpolated))
    return PCM16Audio(target_sample_rate, 1, output)


def canonicalize(audio: PCM16Audio, canonical_sample_rate: int) -> PCM16Audio:
    return resample_linear(downmix_to_mono(audio), canonical_sample_rate)


def slice_audio(audio: PCM16Audio, span: SampleSpan) -> PCM16Audio:
    if span.end_sample > audio.frame_count:
        raise ValidationError("audio slice exceeds available frames")
    start = span.start_sample * audio.channels
    end = span.end_sample * audio.channels
    return PCM16Audio(audio.sample_rate, audio.channels, array("h", audio.samples[start:end]))


def overlay_audio(
    target: PCM16Audio,
    material: PCM16Audio,
    *,
    placement_sample: int,
    attenuation_span: SampleSpan | None = None,
    target_gain_db: float = 0.0,
    source_gain_db: float = 0.0,
) -> PCM16Audio:
    """Add material at an explicit frame coordinate, independently scaling target.

    Both inputs must already have matching PCM16 rate/channel layouts. Spans
    are half-open target frame coordinates (also for interleaved stereo).
    Target gain applies only inside attenuation_span; source gain applies to
    all material. No fades, conversion, clipping or length adjustment occurs.
    The final sum is rounded once, half-to-even. Out-of-range sums are rejected
    before rounding. Inputs and PCM outside the two regions remain unchanged.
    """
    for audio in (target, material):
        if (
            not isinstance(audio, PCM16Audio)
            or type(audio.sample_rate) is not int or audio.sample_rate <= 0
            or type(audio.channels) is not int or audio.channels not in (1, 2)
            or not isinstance(audio.samples, array)
            or audio.samples.typecode != "h" or audio.samples.itemsize != 2
            or len(audio.samples) % audio.channels
        ):
            raise ValidationError("overlay requires valid PCM16 audio")
    if (target.sample_rate, target.channels) != (material.sample_rate, material.channels):
        raise ValidationError("overlay input formats must match")
    if type(placement_sample) is not int or placement_sample < 0:
        raise ValidationError("placement_sample must be a non-negative integer")
    placement_end = placement_sample + material.frame_count
    if placement_end > target.frame_count:
        raise ValidationError("overlay material exceeds target timeline")
    if attenuation_span is not None:
        if not isinstance(attenuation_span, SampleSpan):
            raise ValidationError("attenuation_span must be a SampleSpan")
        # Revalidate: a frozen span or mutable PCM object may have been forged.
        SampleSpan(attenuation_span.start_sample, attenuation_span.end_sample)
        if attenuation_span.end_sample > target.frame_count:
            raise ValidationError("attenuation_span exceeds target timeline")
    gains = []
    for db in (target_gain_db, source_gain_db):
        try:
            if isinstance(db, bool) or not isinstance(db, (int, float)) or not math.isfinite(db):
                raise ValueError
            gain = 10.0 ** (db / 20.0)
            if not math.isfinite(gain):
                raise ValueError
        except (ValueError, OverflowError) as exc:
            raise ValidationError("overlay gains must be finite and representable") from exc
        gains.append(gain)
    target_gain, source_gain = gains
    output = array("h", target.samples)
    start = min(placement_sample, attenuation_span.start_sample) if attenuation_span else placement_sample
    end = max(placement_end, attenuation_span.end_sample) if attenuation_span else placement_end
    for frame in range(start, end):
        placed = placement_sample <= frame < placement_end
        attenuated = attenuation_span is not None and attenuation_span.start_sample <= frame < attenuation_span.end_sample
        if not placed and not attenuated:
            continue
        for channel in range(target.channels):
            index = frame * target.channels + channel
            mixed = target.samples[index] * target_gain if attenuated else target.samples[index]
            if placed:
                mixed += material.samples[(frame - placement_sample) * target.channels + channel] * source_gain
            if not math.isfinite(mixed) or not INT16_MIN <= mixed <= INT16_MAX:
                raise ValidationError("overlay result exceeds finite PCM16 range")
            output[index] = round(mixed)
    return PCM16Audio(target.sample_rate, target.channels, output)


def waveform_peaks(audio: PCM16Audio, points: int) -> list[list[float]]:
    if audio.channels != 1:
        raise ValidationError("waveform peaks require canonical mono audio")
    if points < 1 or points > 10_000:
        raise ValidationError("waveform point count must be between 1 and 10000")
    if audio.frame_count == 0:
        return []
    bucket_count = min(points, audio.frame_count)
    result: list[list[float]] = []
    for bucket in range(bucket_count):
        start = bucket * audio.frame_count // bucket_count
        end = (bucket + 1) * audio.frame_count // bucket_count
        values = audio.samples[start:end]
        result.append([min(values) / 32768.0, max(values) / 32768.0])
    return result


def _blend_alpha(project_sample: int, spans: RepairSpans) -> tuple[int, int]:
    """Return a rational linear envelope numerator/denominator."""

    blend = spans.blend_span
    semantic = spans.semantic_span
    if project_sample < blend.start_sample or project_sample >= blend.end_sample:
        return 0, 1
    if semantic.start_sample <= project_sample < semantic.end_sample:
        return 1, 1
    if project_sample < semantic.start_sample:
        width = semantic.start_sample - blend.start_sample
        if width <= 0:
            return 1, 1
        return project_sample - blend.start_sample, width
    width = blend.end_sample - semantic.end_sample
    if width <= 0:
        return 1, 1
    return blend.end_sample - 1 - project_sample, width


@dataclass(frozen=True, slots=True)
class AdoptedCandidate:
    candidate_id: str
    audio: PCM16Audio
    spans: RepairSpans


def compose_candidates(base: PCM16Audio, candidates: Sequence[AdoptedCandidate]) -> PCM16Audio:
    """Order-independent, simultaneous composition for overlapping repairs."""

    if base.channels != 1:
        raise ValidationError("composition base must be canonical mono")
    # Split at blend boundaries so that each interval has a fixed set of
    # contributors. Index by position to keep even duplicate IDs distinct.
    events: dict[int, list[int]] = {}
    prepared = sorted(candidates, key=lambda item: item.candidate_id)
    for index, candidate in enumerate(prepared):
        if candidate.audio.channels != 1 or candidate.audio.sample_rate != base.sample_rate:
            raise ValidationError("candidate format must match canonical base")
        if candidate.audio.frame_count != candidate.spans.render_span.length:
            raise ValidationError("candidate length must equal render_span length")
        if candidate.spans.render_span.end_sample > base.frame_count:
            raise ValidationError("candidate render_span exceeds base timeline")
        blend = candidate.spans.blend_span
        events.setdefault(blend.start_sample, []).append(index)
        events.setdefault(blend.end_sample, []).append(index)

    output = array("h", base.samples)
    active: dict[int, AdoptedCandidate] = {}
    for start, end in pairwise(sorted(events)):
        for index in events[start]:
            candidate = prepared[index]
            if start == candidate.spans.blend_span.start_sample:
                active[index] = candidate
            else:
                del active[index]
        if len(active) == 1:
            _compose_single(output, next(iter(active.values())), start, end)
        elif active:
            _compose_overlap(output, tuple(active.values()), start, end)
    return PCM16Audio(base.sample_rate, 1, output)


def _compose_single(output: array, candidate: AdoptedCandidate, start: int, end: int) -> None:
    """Copy the full-weight interval directly, mixing only the fade shoulders."""
    spans = candidate.spans
    offset = spans.render_span.start_sample
    samples = candidate.audio.samples
    semantic = spans.semantic_span
    left = max(start, semantic.start_sample)
    right = min(end, semantic.end_sample)
    if left < right:
        output[left:right] = samples[left - offset:right - offset]
    for shoulder in (range(start, min(left, end)), range(max(right, start), end)):
        for i in shoulder:
            num, den = _blend_alpha(i, spans)
            output[i] = _round_half_even(output[i] * (den - num) + samples[i - offset] * num, den)


def _compose_overlap(
    output: array, candidates: Sequence[AdoptedCandidate], start: int, end: int
) -> None:
    """Mix simultaneously against the original base in this untouched interval."""
    for project_sample in range(start, end):
        weighted_numerators: list[tuple[int, int, int]] = []
        for candidate in candidates:
            alpha_num, alpha_den = _blend_alpha(project_sample, candidate.spans)
            if alpha_num <= 0:
                continue
            local_index = project_sample - candidate.spans.render_span.start_sample
            weighted_numerators.append((candidate.audio.samples[local_index], alpha_num, alpha_den))
        if not weighted_numerators:
            continue

        common_denominator = 1
        for _, _, alpha_den in weighted_numerators:
            common_denominator *= alpha_den
        scaled = [
            (sample, alpha_num * (common_denominator // alpha_den))
            for sample, alpha_num, alpha_den in weighted_numerators
        ]
        total_alpha = sum(alpha for _, alpha in scaled)
        if total_alpha <= common_denominator:
            numerator = output[project_sample] * (common_denominator - total_alpha)
            numerator += sum(sample * alpha for sample, alpha in scaled)
            mixed = _round_half_even(numerator, common_denominator)
        else:
            numerator = sum(sample * alpha for sample, alpha in scaled)
            mixed = _round_half_even(numerator, total_alpha)
        output[project_sample] = _clamp_int16(mixed)


def sine_fixture(
    *, sample_rate: int, seconds: float, frequency_hz: float, channels: int = 1, amplitude: int = 10_000
) -> PCM16Audio:
    """Small deterministic test fixture generator; never used for production audio."""

    import math

    frame_count = int(round(sample_rate * seconds))
    samples = array("h")
    for index in range(frame_count):
        value = _clamp_int16(int(round(amplitude * math.sin(2 * math.pi * frequency_hz * index / sample_rate))))
        for _ in range(channels):
            samples.append(value)
    return PCM16Audio(sample_rate, channels, samples)
