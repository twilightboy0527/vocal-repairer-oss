from __future__ import annotations

import hashlib
import unittest
from array import array

from vocal_repairer.audio import PCM16Audio, encode_pcm16_wav
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.guide_pipeline.audio import apply_delta_reinsertion, blend_envelope_weight


def _mono(values: list[int], *, sample_rate: int = 48_000) -> PCM16Audio:
    return PCM16Audio(sample_rate, 1, array("h", values))


class DeltaReinsertionTests(unittest.TestCase):
    def test_delta_equation_and_envelope_are_sample_exact(self) -> None:
        original = _mono([1_000] * 12)
        estimated = _mono([100] * 8)
        repaired = _mono([300] * 8)
        semantic = SampleSpan(5, 7)
        render = SampleSpan(2, 10)
        blend = SampleSpan(3, 9)

        result = apply_delta_reinsertion(
            original,
            estimated,
            repaired,
            semantic_span=semantic,
            render_span=render,
            blend_span=blend,
            original_audio_span=SampleSpan(0, 12),
        )

        self.assertEqual(
            result.samples.tolist(),
            [1_000, 1_000, 1_000, 1_000, 1_100, 1_200, 1_200, 1_100, 1_000, 1_000, 1_000, 1_000],
        )
        self.assertEqual(
            [
                blend_envelope_weight(
                    sample,
                    semantic_span=semantic,
                    render_span=render,
                    blend_span=blend,
                )
                for sample in range(2, 10)
            ],
            [(0, 1), (0, 2), (1, 2), (1, 1), (1, 1), (1, 2), (0, 2), (0, 1)],
        )

    def test_render_local_stereo_mapping_preserves_outside_blend_and_saturates(self) -> None:
        original_values = [32_760, -32_760] * 8
        original = PCM16Audio(44_100, 2, array("h", original_values))
        estimated = PCM16Audio(44_100, 2, array("h", [-32_768, 32_767] * 8))
        repaired = PCM16Audio(44_100, 2, array("h", [32_767, -32_768] * 8))

        result = apply_delta_reinsertion(
            original,
            estimated,
            repaired,
            semantic_span=SampleSpan(12, 16),
            render_span=SampleSpan(10, 18),
            blend_span=SampleSpan(11, 17),
            original_audio_span=SampleSpan(10, 18),
        )

        self.assertEqual(result.samples[:4], original.samples[:4])
        self.assertEqual(result.samples[-4:], original.samples[-4:])
        for frame in range(2, 6):
            self.assertEqual(result.samples[frame * 2], 32_767)
            self.assertEqual(result.samples[frame * 2 + 1], -32_768)
        self.assertEqual(original.samples.tolist(), original_values, "inputs must not be mutated")

    def test_output_is_deterministic_for_checksum_provenance(self) -> None:
        kwargs = {
            "semantic_span": SampleSpan(4, 6),
            "render_span": SampleSpan(2, 8),
            "blend_span": SampleSpan(3, 7),
            "original_audio_span": SampleSpan(0, 10),
        }
        first = apply_delta_reinsertion(
            _mono([0, 100, 200, 300, 400, 500, 600, 700, 800, 900]),
            _mono([10, 20, 30, 40, 50, 60]),
            _mono([60, 70, 80, 90, 100, 110]),
            **kwargs,
        )
        second = apply_delta_reinsertion(
            _mono([0, 100, 200, 300, 400, 500, 600, 700, 800, 900]),
            _mono([10, 20, 30, 40, 50, 60]),
            _mono([60, 70, 80, 90, 100, 110]),
            **kwargs,
        )

        first_hash = hashlib.sha256(encode_pcm16_wav(first)).hexdigest().upper()
        second_hash = hashlib.sha256(encode_pcm16_wav(second)).hexdigest().upper()
        self.assertEqual(first_hash, second_hash)
        self.assertRegex(first_hash, r"^[0-9A-F]{64}$")
        self.assertEqual(first.samples[:3], array("h", [0, 100, 200]))
        self.assertEqual(first.samples[7:], array("h", [700, 800, 900]))

    def test_format_duration_and_timeline_mismatches_are_rejected(self) -> None:
        original = _mono([0] * 10)
        estimated = _mono([0] * 6)
        repaired = _mono([1] * 6)
        common = {
            "semantic_span": SampleSpan(4, 6),
            "render_span": SampleSpan(2, 8),
            "blend_span": SampleSpan(3, 7),
            "original_audio_span": SampleSpan(0, 10),
        }

        invalid_cases = {
            "estimated rate": (_mono([0] * 6, sample_rate=44_100), repaired, common),
            "repaired rate": (estimated, _mono([1] * 6, sample_rate=44_100), common),
            "estimated channels": (
                PCM16Audio(48_000, 2, array("h", [0] * 12)),
                repaired,
                common,
            ),
            "estimated duration": (_mono([0] * 5), repaired, common),
            "repaired duration": (estimated, _mono([1] * 7), common),
            "original span length": (
                estimated,
                repaired,
                {**common, "original_audio_span": SampleSpan(0, 9)},
            ),
            "render outside original": (
                estimated,
                repaired,
                {**common, "original_audio_span": SampleSpan(3, 13)},
            ),
        }
        for label, (case_estimated, case_repaired, case_kwargs) in invalid_cases.items():
            with self.subTest(label=label), self.assertRaises(ValidationError):
                apply_delta_reinsertion(original, case_estimated, case_repaired, **case_kwargs)

        stereo_repaired = PCM16Audio(48_000, 2, array("h", [1] * 12))
        with self.assertRaises(ValidationError):
            apply_delta_reinsertion(original, estimated, stereo_repaired, **common)

    def test_span_containment_and_envelope_sample_type_are_rejected(self) -> None:
        original = _mono([0] * 10)
        lead = _mono([0] * 6)
        with self.assertRaises(ValidationError):
            apply_delta_reinsertion(
                original,
                lead,
                lead,
                semantic_span=SampleSpan(2, 5),
                render_span=SampleSpan(2, 8),
                blend_span=SampleSpan(3, 7),
                original_audio_span=SampleSpan(0, 10),
            )
        with self.assertRaises(ValidationError):
            blend_envelope_weight(
                True,
                semantic_span=SampleSpan(4, 6),
                render_span=SampleSpan(2, 8),
                blend_span=SampleSpan(3, 7),
            )


if __name__ == "__main__":
    unittest.main()
