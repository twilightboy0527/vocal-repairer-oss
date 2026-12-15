from __future__ import annotations

import unittest

from vocal_repairer.domain import RepairSpans, SampleSpan, build_composite_regions, make_repair
from vocal_repairer.errors import ValidationError


class SampleTimeTests(unittest.TestCase):
    def test_half_open_spans_are_strict(self) -> None:
        span = SampleSpan(10, 20)
        self.assertEqual(span.length, 10)
        self.assertFalse(span.overlaps(SampleSpan(20, 30)))
        self.assertTrue(span.overlaps(SampleSpan(19, 30)))
        with self.assertRaises(ValidationError):
            SampleSpan(10, 10)
        with self.assertRaises(ValidationError):
            SampleSpan(-1, 10)

    def test_three_span_nesting_is_enforced(self) -> None:
        RepairSpans(SampleSpan(20, 30), SampleSpan(10, 40), SampleSpan(15, 35))
        with self.assertRaises(ValidationError):
            RepairSpans(SampleSpan(5, 30), SampleSpan(10, 40), SampleSpan(15, 35))

    def test_overlaps_form_one_order_independent_composite(self) -> None:
        first = make_repair(
            spans=RepairSpans(SampleSpan(20, 30), SampleSpan(10, 40), SampleSpan(15, 35)),
            label="first",
        )
        second = make_repair(
            spans=RepairSpans(SampleSpan(30, 38), SampleSpan(20, 45), SampleSpan(25, 42)),
            label="second",
        )
        regions_a = build_composite_regions([first, second])
        regions_b = build_composite_regions([second, first])
        self.assertEqual(regions_a, regions_b)
        self.assertEqual(len(regions_a), 1)
        self.assertTrue(regions_a[0]["is_composite"])
        self.assertEqual(regions_a[0]["blend_span"], {"start_sample": 15, "end_sample": 42})

    def test_adjacent_blend_spans_are_not_merged(self) -> None:
        first = make_repair(
            spans=RepairSpans(SampleSpan(10, 20), SampleSpan(5, 25), SampleSpan(8, 22))
        )
        second = make_repair(
            spans=RepairSpans(SampleSpan(24, 30), SampleSpan(20, 35), SampleSpan(22, 32))
        )
        self.assertEqual(len(build_composite_regions([first, second])), 2)

    def test_composite_preserves_semantic_gaps_and_resolution_segments(self) -> None:
        first = make_repair(
            spans=RepairSpans(SampleSpan(20, 25), SampleSpan(10, 40), SampleSpan(15, 35))
        )
        second = make_repair(
            spans=RepairSpans(SampleSpan(30, 33), SampleSpan(20, 45), SampleSpan(25, 42))
        )
        region = build_composite_regions([first, second])[0]
        self.assertEqual(
            region["semantic_intervals"],
            [
                {"start_sample": 20, "end_sample": 25},
                {"start_sample": 30, "end_sample": 33},
            ],
        )
        overlap_segments = [
            item
            for item in region["resolution_segments"]
            if item["policy"] == "overlap_requires_explicit_resolution"
        ]
        self.assertEqual(len(overlap_segments), 1)
        self.assertEqual(overlap_segments[0]["span"], {"start_sample": 25, "end_sample": 35})


if __name__ == "__main__":
    unittest.main()
