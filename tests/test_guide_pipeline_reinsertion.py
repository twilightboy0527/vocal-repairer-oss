from __future__ import annotations

from array import array
from dataclasses import replace
import unittest
from uuid import uuid4

from vocal_repairer.artifacts import sha256_bytes
from vocal_repairer.audio import PCM16Audio, encode_pcm16_wav
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.guide_pipeline.reinsertion import (
    DeltaBaseAudioRole,
    DeltaReinsertionManifest,
    render_verified_delta_reinsertion,
)


def _wav(values: list[int]) -> bytes:
    return encode_pcm16_wav(PCM16Audio(48_000, 1, array("h", values)))


class DeltaReinsertionContractTests(unittest.TestCase):
    def test_verified_render_binds_inputs_output_and_preserves_outside_blend(self) -> None:
        original = _wav([1_000] * 12)
        estimated = _wav([100] * 8)
        repaired = _wav([300] * 8)
        verified = render_verified_delta_reinsertion(
            job_id=f"job_{uuid4().hex}",
            project_id=f"project_{uuid4().hex}",
            repair_region_id=f"repair_{uuid4().hex}",
            base_artifact_id=f"artifact_{uuid4().hex}",
            base_audio_role=DeltaBaseAudioRole.CURRENT_COVER_DRY_VOCAL,
            estimated_lead_artifact_id=f"artifact_{uuid4().hex}",
            repaired_lead_artifact_id=f"artifact_{uuid4().hex}",
            base_audio_wav=original,
            original_estimated_lead_wav=estimated,
            repaired_lead_wav=repaired,
            expected_base_audio_sha256=sha256_bytes(original),
            estimated_lead_parent_audio_sha256=sha256_bytes(original),
            expected_original_estimated_lead_sha256=sha256_bytes(estimated),
            expected_repaired_lead_sha256=sha256_bytes(repaired),
            estimated_lead_execution_manifest_sha256="A" * 64,
            repaired_lead_execution_record_sha256="B" * 64,
            semantic_span=SampleSpan(5, 7),
            render_span=SampleSpan(2, 10),
            blend_span=SampleSpan(3, 9),
            base_audio_span=SampleSpan(0, 12),
        )
        self.assertEqual(verified.audio.samples[:4], array("h", [1_000] * 4))
        self.assertEqual(verified.audio.samples[9:], array("h", [1_000] * 3))
        self.assertEqual(verified.manifest.output_sha256, sha256_bytes(verified.wav_bytes))
        self.assertTrue(verified.manifest.outside_blend_preserved)
        self.assertEqual(verified.manifest.clipped_sample_count, 0)
        self.assertEqual(verified.manifest.output_peak_absolute, 1_200)
        self.assertFalse(verified.manifest.checkpoint_loading_permitted)
        self.assertEqual(verified.manifest.source_lineage_status, "hash_bound_unresolved")
        self.assertFalse(verified.manifest.candidate_publish_compatible)
        self.assertRegex(verified.manifest.sha256(), r"^[0-9A-F]{64}$")
        self.assertEqual(
            DeltaReinsertionManifest.from_dict(verified.manifest.to_dict()),
            verified.manifest,
        )
        for field, invalid in (
            ("channels", True),
            ("candidate_publish_compatible", 0),
            ("outside_blend_preserved", 1),
            ("checkpoint_loading_permitted", 0),
            ("production_approved", ""),
            ("estimated_lead_latency_compensation_samples", False),
        ):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                replace(verified.manifest, **{field: invalid})

        with_extra_span_key = verified.manifest.to_dict()
        with_extra_span_key["semantic_span"]["unexpected"] = 1
        with self.assertRaises(ValidationError):
            DeltaReinsertionManifest.from_dict(with_extra_span_key)

    def test_checksum_mismatch_and_incorrect_guide_duration_fail_closed(self) -> None:
        original = _wav([0] * 12)
        estimated = _wav([0] * 8)
        repaired = _wav([1] * 7)
        common = {
            "job_id": f"job_{uuid4().hex}",
            "project_id": f"project_{uuid4().hex}",
            "repair_region_id": f"repair_{uuid4().hex}",
            "base_artifact_id": f"artifact_{uuid4().hex}",
            "base_audio_role": DeltaBaseAudioRole.CURRENT_COVER_DRY_VOCAL,
            "estimated_lead_artifact_id": f"artifact_{uuid4().hex}",
            "repaired_lead_artifact_id": f"artifact_{uuid4().hex}",
            "base_audio_wav": original,
            "original_estimated_lead_wav": estimated,
            "repaired_lead_wav": repaired,
            "expected_base_audio_sha256": sha256_bytes(original),
            "estimated_lead_parent_audio_sha256": sha256_bytes(original),
            "expected_original_estimated_lead_sha256": sha256_bytes(estimated),
            "expected_repaired_lead_sha256": sha256_bytes(repaired),
            "estimated_lead_execution_manifest_sha256": "A" * 64,
            "repaired_lead_execution_record_sha256": "B" * 64,
            "semantic_span": SampleSpan(5, 7),
            "render_span": SampleSpan(2, 10),
            "blend_span": SampleSpan(3, 9),
            "base_audio_span": SampleSpan(0, 12),
        }
        with self.assertRaises(ValidationError):
            render_verified_delta_reinsertion(**common)
        with self.assertRaises(ValidationError):
            render_verified_delta_reinsertion(
                **{**common, "expected_repaired_lead_sha256": "0" * 64}
            )


if __name__ == "__main__":
    unittest.main()
