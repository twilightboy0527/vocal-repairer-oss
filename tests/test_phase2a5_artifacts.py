from __future__ import annotations

from array import array
from dataclasses import replace
from hashlib import sha256
import unittest

from vocal_repairer.audio import PCM16Audio, encode_pcm16_wav
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.guide_pipeline import (
    AudioArtifactReference,
    AudioRole,
    AudioRouteMatrix,
    ControlArtifactEnvelope,
    ControlArtifactReference,
    ControlDataFormat,
    ControlInterpolation,
    ControlRole,
    ExtractionRuntimeIdentity,
    GuideArtifactOrigin,
    GuideArtifactRecord,
    GuideArtifactSink,
    GuideContentRole,
    MissingFramePolicy,
    OriginalControlArtifactSet,
    StereoDeltaPolicy,
)


SPAN = SampleSpan(1_000, 5_000)
SOURCE_HASH = "A" * 64


def _control(role: ControlRole, digest: str) -> ControlArtifactEnvelope:
    data_format, interpolation, item_size = {
        ControlRole.ORIGINAL_F0: (ControlDataFormat.F32_LE_HZ_ZERO_UNVOICED, ControlInterpolation.LINEAR, 4),
        ControlRole.ORIGINAL_VUV: (ControlDataFormat.U8_BINARY_ZERO_UNVOICED, ControlInterpolation.STEP, 1),
        ControlRole.ORIGINAL_RMS_ENVELOPE: (ControlDataFormat.F32_LE_LINEAR_RMS, ControlInterpolation.LINEAR, 4),
    }[role]
    reference = ControlArtifactReference(
        artifact_id=f"control_{role.value}",
        sha256_digest=digest,
        source_audio_sha256=SOURCE_HASH,
        role=role,
        data_format=data_format,
        interpolation=interpolation,
        covered_span=SPAN,
        frame_origin_sample=SPAN.start_sample,
        frame_count=10,
        hop_length_samples=400,
        window_length_samples=1_024,
        byte_size=10 * item_size,
    )
    runtime = ExtractionRuntimeIdentity("extract_runtime", "B" * 64, "extractor", "0.0-contract", "C" * 64)
    return ControlArtifactEnvelope(
        "vocal-repairer.control-artifact/1.0",
        reference,
        48_000,
        MissingFramePolicy.FAIL,
        0,
        "artifact_original",
        runtime,
    )


class Phase2A5ArtifactTests(unittest.TestCase):
    def test_f0_vuv_rms_set_is_sample_and_frame_exact(self) -> None:
        controls = OriginalControlArtifactSet(
            _control(ControlRole.ORIGINAL_F0, "D" * 64),
            _control(ControlRole.ORIGINAL_VUV, "E" * 64),
            _control(ControlRole.ORIGINAL_RMS_ENVELOPE, "F" * 64),
        )
        self.assertEqual(controls.f0.start_sample, SPAN.start_sample)
        self.assertEqual(controls.f0.end_sample, SPAN.end_sample)
        self.assertRegex(controls.sha256(), r"^[0-9A-F]{64}$")

    def test_control_grid_or_missing_frame_policy_mismatch_is_rejected(self) -> None:
        f0 = _control(ControlRole.ORIGINAL_F0, "D" * 64)
        vuv = _control(ControlRole.ORIGINAL_VUV, "E" * 64)
        rms = _control(ControlRole.ORIGINAL_RMS_ENVELOPE, "F" * 64)
        with self.assertRaises(ValidationError):
            OriginalControlArtifactSet(f0, replace(vuv, source_artifact_id="artifact_other"), rms)
        with self.assertRaises(ValidationError):
            replace(rms, missing_frame_policy=MissingFramePolicy.EXPLICIT_UNVOICED)
        with self.assertRaises(ValidationError):
            replace(f0, missing_frame_policy=MissingFramePolicy.LINEAR_INTERPOLATE_BOUNDED)

    def test_guide_sink_verifies_checksum_format_duration_and_provenance(self) -> None:
        audio = PCM16Audio(48_000, 1, array("h", [100] * 4_000))
        wav = encode_pcm16_wav(audio)
        reference = AudioArtifactReference(
            artifact_id="artifact_guide",
            sha256_digest=sha256(wav).hexdigest().upper(),
            role=AudioRole.CORRECTED_GUIDE_CONTENT,
            sample_rate=48_000,
            channels=1,
            sample_count=4_000,
            byte_size=len(wav),
        )
        record = GuideArtifactRecord(
            "vocal-repairer.guide-artifact/1.0",
            "guide_corrected",
            reference,
            GuideArtifactOrigin.SYNTHETIC,
            GuideContentRole.CORRECTED_GUIDE,
            "artifact_source",
            SOURCE_HASH,
            SampleSpan(2_000, 6_000),
            SPAN,
            "1" * 64,
            "2" * 64,
            "3" * 64,
            "phoneme_constrained_source",
            "4" * 64,
        )
        verified = GuideArtifactSink.verify(record, wav)
        self.assertEqual(verified.audio.frame_count, 4_000)
        self.assertRegex(record.sha256(), r"^[0-9A-F]{64}$")
        with self.assertRaises(ValidationError):
            GuideArtifactSink.verify(record, wav[:-2] + b"00")

    def test_mono_stereo_matrix_never_silently_downmixes_the_base(self) -> None:
        mono = AudioRouteMatrix(1, 1, 1, 1, 1, 1, 1, StereoDeltaPolicy.NOT_APPLICABLE_MONO, True)
        self.assertEqual(mono.closure_status, "closed")
        stereo = AudioRouteMatrix(2, 2, 2, 1, 1, 1, 2, StereoDeltaPolicy.MID_DELTA_PRESERVE_SIDE, False)
        self.assertEqual(stereo.closure_status, "open")
        with self.assertRaises(ValidationError):
            AudioRouteMatrix(2, 1, 1, 1, 1, 1, 1, StereoDeltaPolicy.MID_DELTA_PRESERVE_SIDE, False)
        with self.assertRaises(ValidationError):
            replace(stereo, stereo_route_implemented=True)


if __name__ == "__main__":
    unittest.main()
