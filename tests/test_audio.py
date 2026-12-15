from __future__ import annotations

import unittest
import math
from array import array
from unittest.mock import patch

from vocal_repairer import audio
from vocal_repairer.audio import (
    AdoptedCandidate,
    PCM16Audio,
    compose_candidates,
    decode_pcm16_wav,
    downmix_to_mono,
    encode_pcm16_wav,
    overlay_audio,
    resample_linear,
)
from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.errors import UnsupportedAudioError, ValidationError

from tests.helpers import constant_audio


class AudioCoreTests(unittest.TestCase):
    def test_pcm16_wav_round_trip(self) -> None:
        source = PCM16Audio(44_100, 2, array("h", [100, -100, 200, -200]))
        decoded = decode_pcm16_wav(encode_pcm16_wav(source))
        self.assertEqual(decoded.sample_rate, 44_100)
        self.assertEqual(decoded.channels, 2)
        self.assertEqual(decoded.samples.tolist(), source.samples.tolist())

    def test_stereo_downmix_and_resample(self) -> None:
        stereo = PCM16Audio(44_100, 2, array("h", [1000, 3000] * 441))
        mono = downmix_to_mono(stereo)
        self.assertEqual(mono.channels, 1)
        self.assertTrue(all(value == 2000 for value in mono.samples))
        converted = resample_linear(mono, 48_000)
        self.assertEqual(converted.frame_count, 480)
        self.assertEqual(converted.sample_rate, 48_000)

    def test_unreasonable_rate_and_truncated_frames_are_rejected(self) -> None:
        unreasonable = encode_pcm16_wav(PCM16Audio(1, 1, array("h", [1, 2])))
        with self.assertRaises(UnsupportedAudioError):
            decode_pcm16_wav(unreasonable)
        valid = encode_pcm16_wav(PCM16Audio(48_000, 1, array("h", [1, 2, 3, 4])))
        with self.assertRaises(UnsupportedAudioError):
            decode_pcm16_wav(valid[:-1])

    def test_composition_is_order_independent_and_bounded(self) -> None:
        base = constant_audio(48_000, 100, 100)
        first_spans = RepairSpans(SampleSpan(20, 30), SampleSpan(10, 40), SampleSpan(15, 35))
        second_spans = RepairSpans(SampleSpan(28, 38), SampleSpan(20, 45), SampleSpan(25, 42))
        first = AdoptedCandidate("candidate_b", constant_audio(48_000, 30, 1000), first_spans)
        second = AdoptedCandidate("candidate_a", constant_audio(48_000, 25, 2000), second_spans)
        result_a = compose_candidates(base, [first, second])
        result_b = compose_candidates(base, [second, first])
        self.assertEqual(result_a.samples.tolist(), result_b.samples.tolist())
        self.assertEqual(result_a.frame_count, base.frame_count)
        self.assertEqual(result_a.samples[:15], base.samples[:15])
        self.assertEqual(result_a.samples[42:], base.samples[42:])
        self.assertNotEqual(result_a.samples[29], base.samples[29])

    def test_sparse_repairs_mix_only_shoulders_and_copy_render_local_samples(self) -> None:
        base = constant_audio(48_000, 48_000, 1)
        first = AdoptedCandidate(
            "first", PCM16Audio(48_000, 1, array("h", [99, 99, 4, -8, 9, -4, 99, 99])),
            RepairSpans(SampleSpan(4, 6), SampleSpan(1, 9), SampleSpan(2, 8)),
        )
        end = SampleSpan(47_997, 48_000)
        last = AdoptedCandidate(
            "last", constant_audio(48_000, 3, -32_768), RepairSpans(end, end, end),
        )
        with patch.object(audio, "_blend_alpha", wraps=audio._blend_alpha) as weights:
            result = compose_candidates(base, [last, first])
        # Check work scales with fades rather than track length, without a timing threshold.
        self.assertLessEqual(weights.call_count, 4)
        expected = array("h", [1]) * 48_000
        expected[2:8] = array("h", [1, 2, -8, 9, -2, 1])
        expected[-3:] = array("h", [-32_768] * 3)
        self.assertEqual(result.samples, expected)
        self.assertEqual(base.samples, array("h", [1]) * 48_000)

    def test_nested_and_touching_repairs_split_both_fades_and_full_weight(self) -> None:
        base = constant_audio(48_000, 16, 0)
        full = SampleSpan(0, 16)
        repairs = [AdoptedCandidate(
            "outer", constant_audio(48_000, 16, 10), RepairSpans(SampleSpan(5, 11), full, full),
        )]
        for start, end, value in ((1, 3, 30), (5, 6, 0), (6, 10, 6), (13, 15, -10)):
            span = SampleSpan(start, end)
            repairs.append(AdoptedCandidate(
                str(start), constant_audio(48_000, span.length, value), RepairSpans(span, span, span),
            ))
        expected = [0, 27, 24, 6, 8, 5, 8, 8, 8, 8, 10, 8, 6, -4, -7, 0]
        self.assertEqual(compose_candidates(base, repairs).samples.tolist(), expected)
        self.assertEqual(compose_candidates(base, repairs[::-1]).samples.tolist(), expected)


class OverlayAudioTests(unittest.TestCase):
    def audio(self, values, *, rate=44100, channels=1):
        return PCM16Audio(rate, channels, array("h", values))

    def test_placement_none_attenuation_and_input_preservation(self):
        target = self.audio([10, 20, 30, 40, 50])
        material = self.audio([100, -100])
        before = target.samples.tobytes(), material.samples.tobytes()
        result = overlay_audio(target, material, placement_sample=2, target_gain_db=-20)
        self.assertEqual(result.samples.tolist(), [10, 20, 130, -60, 50])
        self.assertEqual(result.frame_count, target.frame_count)
        self.assertEqual((result.sample_rate, result.channels), (44100, 1))
        self.assertEqual(before, (target.samples.tobytes(), material.samples.tobytes()))
        self.assertIsNot(result.samples, target.samples)
        self.assertIsNot(result.samples, material.samples)

    def test_attenuation_only_preserves_outside(self):
        target = self.audio([100, 200, 300, 400, 500])
        result = overlay_audio(target, self.audio([0]), placement_sample=0,
                               attenuation_span=SampleSpan(1, 3), target_gain_db=-20)
        self.assertEqual(result.samples.tolist(), [100, 20, 30, 400, 500])

    def test_disjoint_regions_preserve_gap_in_both_orders(self):
        for placement, span, expected in (
            (0, SampleSpan(4, 6), [120, 130, 100, 100, 10, 10, 100]),
            (4, SampleSpan(0, 2), [10, 10, 100, 100, 120, 130, 100]),
        ):
            with self.subTest(placement=placement):
                result = overlay_audio(self.audio([100] * 7), self.audio([20, 30]),
                                       placement_sample=placement, attenuation_span=span,
                                       target_gain_db=-20)
                self.assertEqual(result.samples.tolist(), expected)

    def test_overlap_uses_independent_gains(self):
        result = overlay_audio(self.audio([100] * 6), self.audio([10, 20, 30]),
                               placement_sample=1, attenuation_span=SampleSpan(2, 5),
                               target_gain_db=-20, source_gain_db=20)
        self.assertEqual(result.samples.tolist(), [100, 200, 210, 310, 10, 100])

    def test_rounds_only_after_sum_half_even(self):
        half_db = 20 * math.log10(0.5)
        result = overlay_audio(self.audio([1, 1, 0, 0]), self.audio([1, 3, 1, 3]),
                               placement_sample=0, attenuation_span=SampleSpan(0, 4),
                               target_gain_db=half_db, source_gain_db=half_db)
        self.assertEqual(result.samples.tolist(), [1, 2, 0, 2])

    def test_stereo_coordinates_are_frames(self):
        result = overlay_audio(self.audio([10, -10, 20, -20, 30, -30], channels=2),
                               self.audio([100, -100], channels=2), placement_sample=1)
        self.assertEqual(result.samples.tolist(), [10, -10, 120, -120, 30, -30])
        self.assertEqual(result.frame_count, 3)

    def test_invalid_placement_and_overrun(self):
        for placement in (-1, True, 0.5, "0", 3, 4):
            with self.subTest(placement=placement), self.assertRaises(ValidationError):
                overlay_audio(self.audio([0] * 4), self.audio([1, 2]), placement_sample=placement)

    def test_invalid_attenuation_spans(self):
        invalid = ["bad", SampleSpan(0, 5)]
        for start, end in ((-1, 2), (2, 2), (3, 2), (True, 2), (0, 1.5)):
            span = object.__new__(SampleSpan)
            object.__setattr__(span, "start_sample", start)
            object.__setattr__(span, "end_sample", end)
            invalid.append(span)
        for span in invalid:
            with self.subTest(span=span), self.assertRaises(ValidationError):
                overlay_audio(self.audio([0] * 4), self.audio([1]),
                              placement_sample=0, attenuation_span=span)

    def test_format_mismatches_and_mutated_invalid_buffers(self):
        for material in (self.audio([1], rate=48000), self.audio([1, 1], channels=2)):
            with self.assertRaises(ValidationError):
                overlay_audio(self.audio([0] * 4), material, placement_sample=0)
        for role in (0, 1):
            for field, value in (("samples", array("f", [float("nan")])),
                                 ("samples", array("i", [1])), ("samples", [1]),
                                 ("channels", 3), ("sample_rate", float("inf")),
                                 ("sample_rate", -1), ("channels", 2)):
                pair = [self.audio([0]), self.audio([1])]
                setattr(pair[role], field, value)
                with self.subTest(role=role, field=field, value=value), self.assertRaises(ValidationError):
                    overlay_audio(*pair, placement_sample=0)

    def test_nonfinite_and_unrepresentable_gains(self):
        for name in ("target_gain_db", "source_gain_db"):
            for value in (float("nan"), float("inf"), -float("inf"), 10000, 10**1000, True, "1"):
                with self.subTest(name=name, value=value), self.assertRaises(ValidationError):
                    overlay_audio(self.audio([0]), self.audio([1]), placement_sample=0,
                                  **{name: value})

    def test_pcm_overflow_rejected_without_input_mutation(self):
        for base, source, kwargs in (
            (32767, 1, {}), (-32768, -1, {}),
            (32767, 1, {"source_gain_db": -20}),
            (20000, 0, {"attenuation_span": SampleSpan(0, 1), "target_gain_db": 20}),
            (0, 32767, {"source_gain_db": 6100}),
        ):
            target, material = self.audio([base]), self.audio([source])
            with self.subTest(base=base, kwargs=kwargs), self.assertRaises(ValidationError):
                overlay_audio(target, material, placement_sample=0, **kwargs)
            self.assertEqual(target.samples.tolist(), [base])
            self.assertEqual(material.samples.tolist(), [source])

    def test_pcm_endpoints_and_final_sum_not_intermediate_are_checked(self):
        result = overlay_audio(self.audio([32767, -32768]), self.audio([0, 0]), placement_sample=0)
        self.assertEqual(result.samples.tolist(), [32767, -32768])
        result = overlay_audio(self.audio([-30000]), self.audio([4000]),
                               placement_sample=0, source_gain_db=20)
        self.assertEqual(result.samples.tolist(), [10000])

    def test_empty_material_is_identity_without_attenuation(self):
        target = self.audio([1, 2])
        result = overlay_audio(target, self.audio([]), placement_sample=2)
        self.assertEqual(result.samples, target.samples)


if __name__ == "__main__":
    unittest.main()
