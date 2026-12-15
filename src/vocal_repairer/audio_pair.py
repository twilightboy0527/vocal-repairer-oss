"""Human-selected source ranges -> canonical pair; no boundary inference or repair."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

from .audio import PCM16Audio, canonicalize, decode_pcm16_wav, encode_pcm16_wav, slice_audio
from .domain import CANONICAL_SAMPLE_RATES, SampleSpan, utc_now
from .errors import UnsupportedAudioError, ValidationError

if TYPE_CHECKING:
    from .generation.media_tools import QualifiedMediaToolRunner


def _hash(payload: bytes) -> str:
    return sha256(payload).hexdigest().upper()


@dataclass(frozen=True)
class AudioSource:
    path: Path
    sha256: str
    audio: PCM16Audio
    decoding: dict


@dataclass(frozen=True)
class CanonicalPair:
    guide_wav: bytes
    target_wav: bytes
    manifest: dict


def load_audio_source(
    path: Path, *, media_runner: QualifiedMediaToolRunner | None = None,
) -> AudioSource:
    """Read one snapshot; retain original coordinates through PCM16 decoding."""
    source = path.resolve(strict=True)
    payload = source.read_bytes()
    try:
        audio = decode_pcm16_wav(payload)
        decoding = {"container": "wav", "sample_format": "PCM_16",
                    "decoder": "audio_core_pcm16_wav", "quantization": "identity", "dither": "none"}
    except UnsupportedAudioError:
        if media_runner is None:
            raise UnsupportedAudioError(
                "FLAC/PCM24 requires an explicit qualified media profile and installation root"
            ) from None
        with tempfile.TemporaryDirectory(prefix="vocal-pair-decode-") as directory:
            work = Path(directory)
            snapshot = work / "source.bin"
            snapshot.write_bytes(payload)
            audio, decoding = media_runner.decode_lossless_source(snapshot, work_directory=work)
    if not audio.frame_count:
        raise ValidationError("source audio must not be empty")
    return AudioSource(source, _hash(payload), audio, decoding)


def canonicalize_pair(
    *, case_id: str, guide: AudioSource, target: AudioSource,
    guide_range: SampleSpan, target_range: SampleSpan, canonical_sample_rate: int,
) -> CanonicalPair:
    """Ranges are independent half-open SOURCE sample/frame coordinates.

    The rate must be explicitly supplied (normally Project.canonical_sample_rate).
    Rounding is the Audio Core's exact round-half-even output frame count.
    No padding, additional cropping, alignment or stretching is permitted.
    """
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValidationError("case_id is required")
    if type(canonical_sample_rate) is not int or canonical_sample_rate not in CANONICAL_SAMPLE_RATES:
        raise ValidationError("canonical sample rate must be explicitly 44100 or 48000")
    selected = []
    counts = []
    for source, span in ((guide, guide_range), (target, target_range)):
        if not isinstance(span, SampleSpan):
            raise ValidationError("an explicit source SampleSpan is required for each input")
        selected.append(slice_audio(source.audio, span))
        counts.append(round(Fraction(span.length * canonical_sample_rate, source.audio.sample_rate)))
    if not counts[0] or counts[0] != counts[1]:
        raise ValidationError(
            f"selected ranges produce unequal or empty canonical lengths: GUIDE={counts[0]}, "
            f"TARGET={counts[1]}; revise human-selected source ranges; no crop/padding/stretch performed",
            details={"guide_samples": counts[0], "target_samples": counts[1],
                     "canonical_sample_rate": canonical_sample_rate},
        )
    converted = [canonicalize(audio, canonical_sample_rate) for audio in selected]
    if [audio.frame_count for audio in converted] != counts:
        raise ValidationError("Audio Core output differs from the selected-range frame count")
    payloads = [encode_pcm16_wav(audio) for audio in converted]
    manifest = {
        "case_id": case_id, "created_at": utc_now(),
        "canonical_sample_rate": canonical_sample_rate, "canonical_channels": 1,
        "canonical_format": "PCM_16", "canonical_container": "WAV",
        "canonical_sample_count": counts[0],
        "range_coordinates": "source frames/channel; integer half-open [start_sample, end_sample)",
        "inputs": {},
    }
    for role, source, span, payload in zip(
        ("guide", "target"), (guide, target), (guide_range, target_range), payloads,
    ):
        duration = Fraction(span.length, source.audio.sample_rate)
        manifest["inputs"][role] = {
            "original_path": str(source.path), "original_sha256": source.sha256,
            "source_sample_rate": source.audio.sample_rate, "source_channels": source.audio.channels,
            "source_sample_format": source.decoding["sample_format"],
            "source_sample_count": source.audio.frame_count, "selected_range": span.to_dict(),
            "selected_duration_seconds": float(duration),
            "selected_duration_fraction": {"numerator": duration.numerator, "denominator": duration.denominator},
            "output_file": f"{role}-canonical.wav", "output_sha256": _hash(payload),
            "conversion": {
                "decoding": dict(source.decoding),
                "order": ["decode_to_pcm16_at_source_rate", "human_source_range", "mono", "resample", "wav"],
                "channel_conversion": "identity" if source.audio.channels == 1 else "equal_weight_mono_downmix",
                "resampler": "identity" if source.audio.sample_rate == canonical_sample_rate else "audio_core_linear",
                "target_sample_rate": canonical_sample_rate, "output_sample_rate": canonical_sample_rate,
                "rounding": "round_half_to_even", "automatic_length_adjustment": False,
                "alignment": "not_performed", "time_stretch": False,
                "gain_normalization": False, "pitch_shift": False,
            },
        }
    return CanonicalPair(payloads[0], payloads[1], manifest)


def write_canonical_pair(pair: CanonicalPair, output_directory: Path) -> dict[str, Path]:
    """Publish only a validated pair into a NEW directory; never overwrite inputs/results."""
    root = output_directory.absolute()
    root.mkdir(parents=True, exist_ok=False)
    paths = {"guide": root / "guide-canonical.wav", "target": root / "target-canonical.wav",
             "manifest": root / "manifest.json"}
    created = []
    try:
        for key, payload in (
            ("guide", pair.guide_wav), ("target", pair.target_wav),
            ("manifest", (json.dumps(pair.manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")),
        ):
            with paths[key].open("xb") as stream:
                created.append(paths[key])
                stream.write(payload)
    except Exception:
        for path in created:
            path.unlink()
        root.rmdir()
        raise
    return paths


def prepare_canonical_pair(
    *, case_id: str, guide_path: Path, target_path: Path,
    guide_range: SampleSpan, target_range: SampleSpan, canonical_sample_rate: int,
    output_directory: Path, media_runner: QualifiedMediaToolRunner | None = None,
) -> tuple[CanonicalPair, dict[str, Path]]:
    """File-service entry point for CLI and a future UI; does not touch ProjectStore."""
    if output_directory.exists():
        raise ValidationError("output directory already exists; select a new directory")
    pair = canonicalize_pair(
        case_id=case_id, guide=load_audio_source(guide_path, media_runner=media_runner),
        target=load_audio_source(target_path, media_runner=media_runner),
        guide_range=guide_range, target_range=target_range, canonical_sample_rate=canonical_sample_rate,
    )
    return pair, write_canonical_pair(pair, output_directory)
