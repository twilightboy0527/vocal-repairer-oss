"""Synthetic splice checks. Sample-step bounds are specific to these inputs."""
from array import array
from itertools import pairwise
from math import ceil
import unittest

from vocal_repairer.audio import (
    AdoptedCandidate, PCM16Audio, compose_candidates, decode_pcm16_wav,
    encode_pcm16_wav, sine_fixture, slice_audio,
)
from vocal_repairer.domain import RepairSpans, SampleSpan


def repair_spans(rate: int, shoulder: int) -> RepairSpans:
    # 20 ms of replacement centered in a 100 ms track with 10 ms of render padding.
    unit = rate // 100
    return RepairSpans(
        SampleSpan(4 * unit, 6 * unit),
        SampleSpan(unit, 9 * unit),
        SampleSpan(4 * unit - shoulder, 6 * unit + shoulder),
    )


def peak_step(samples: array) -> int:
    return max(abs(a - b) for a, b in pairwise(samples))


class SpliceQualityTests(unittest.TestCase):
    def test_large_dc_step_with_and_without_shoulders(self):
        for rate in (44_100, 48_000):
            base = PCM16Audio(rate, 1, array("h", [-12_000]) * (rate // 10))
            for shoulder in (0, 1, rate // 50):
                with self.subTest(rate=rate, shoulder=shoulder):
                    spans = repair_spans(rate, shoulder)
                    clip = PCM16Audio(rate, 1, array("h", [12_000]) * spans.render_span.length)
                    out = compose_candidates(base, [AdoptedCandidate("step", clip, spans)])
                    # A hard cut or a one-frame shoulder still has a full 24,000-unit step.
                    self.assertEqual(peak_step(out.samples), ceil(24_000 / max(shoulder, 1)))
                    blend, core = spans.blend_span, spans.semantic_span
                    self.assertEqual(out.samples[:blend.start_sample], base.samples[:blend.start_sample])
                    self.assertEqual(out.samples[blend.end_sample:], base.samples[blend.end_sample:])
                    self.assertEqual(set(out.samples[core.start_sample:core.end_sample]), {12_000})
                    if shoulder:
                        self.assertEqual(out.samples[blend.start_sample], -12_000)
                        self.assertEqual(out.samples[blend.end_sample - 1], -12_000)

    def test_coherent_tone_gain_has_no_overshoot_and_export_preserves_samples(self):
        for rate in (44_100, 48_000):
            with self.subTest(rate=rate):
                base = sine_fixture(sample_rate=rate, seconds=0.1, frequency_hz=225, amplitude=12_000)
                spans = repair_spans(rate, rate // 50)
                clip = slice_audio(base, spans.render_span)
                clip.samples = array("h", (2 * v for v in clip.samples))
                out = compose_candidates(base, [AdoptedCandidate("double", clip, spans)])
                decoded = decode_pcm16_wav(encode_pcm16_wav(out))
                self.assertEqual((decoded.sample_rate, decoded.channels, decoded.frame_count),
                                 (rate, 1, base.frame_count))
                self.assertEqual(decoded.samples, out.samples)
                core = spans.semantic_span
                self.assertEqual(decoded.samples[core.start_sample:core.end_sample], array(
                    "h", (2 * v for v in base.samples[core.start_sample:core.end_sample])))
                self.assertTrue(all(min(x, 2*x) <= y <= max(x, 2*x)
                                    for x, y in zip(base.samples, decoded.samples)))

    def test_opposite_polarity_cancels_at_half_weight(self):
        # Equal peak and RMS levels do not prevent a dip through a linear fade.
        for rate in (44_100, 48_000):
            with self.subTest(rate=rate):
                base = sine_fixture(sample_rate=rate, seconds=0.1, frequency_hz=225, amplitude=12_000)
                shoulder = rate // 50
                spans = repair_spans(rate, shoulder)
                clip = slice_audio(base, spans.render_span)
                clip.samples = array("h", (-v for v in clip.samples))
                out = compose_candidates(base, [AdoptedCandidate("invert", clip, spans)])
                for i in (spans.blend_span.start_sample + shoulder // 2,
                          spans.blend_span.end_sample - 1 - shoulder // 2):
                    self.assertGreater(abs(base.samples[i]), 11_000)
                    self.assertEqual(out.samples[i], 0)

    def test_identical_overlapping_tones_and_no_op_are_bit_exact(self):
        base = sine_fixture(sample_rate=48_000, seconds=0.1, frequency_hz=173, amplitude=32_767)
        spans = repair_spans(48_000, 960)
        clip = slice_audio(base, spans.render_span)
        expected = base.samples.tobytes()
        repairs = [AdoptedCandidate("a", clip, spans), AdoptedCandidate("b", clip, spans)]
        for candidates in ([], repairs[:1], repairs):
            self.assertEqual(compose_candidates(base, candidates).samples.tobytes(), expected)
        self.assertEqual(base.samples.tobytes(), expected)
