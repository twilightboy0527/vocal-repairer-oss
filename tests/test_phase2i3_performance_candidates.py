from __future__ import annotations

from array import array
from dataclasses import FrozenInstanceError
import inspect
import math
import unittest

from vocal_repairer.audio import PCM16Audio
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.multi_reference import TimeMappingKnot
from vocal_repairer.performance_candidates import (
    PerformanceBlindAuditionPreparation,
    PerformanceEditMember,
    PerformanceRepairCandidate,
    PerformanceRepairPlan,
    build_no_op_performance_candidate,
    build_performance_blind_audition,
    generate_target_only_performance_candidate,
    validate_sparse_locality,
)
from vocal_repairer.quality import pcm_sha256


SAMPLE_RATE = 44_100
FRAME_COUNT = 401_613
ANALYSIS_RECORD_SHA256 = "DCD8325C3A511FBBA269FAC44C80963E95AD0FA6B8085932D1904EEA65C1081E"
PHRASE_1_SEMANTIC_RANGE = SampleSpan(0, 142_090)
PHRASE_2_SEMANTIC_RANGE = SampleSpan(151_572, FRAME_COUNT)
PHRASE_1_MISMATCH = SampleSpan(87_098, 110_030)
PHRASE_2_MISMATCH_1 = SampleSpan(263_498, 286_430)
PHRASE_2_GAP = SampleSpan(286_430, 296_573)
PHRASE_2_MISMATCH_2 = SampleSpan(296_573, 314_213)

A1_ID = "candidate_11111111111111111111111111111111"
A2_ID = "candidate_22222222222222222222222222222222"
A3_ID = "candidate_33333333333333333333333333333333"
NO_OP_ID = "candidate_00000000000000000000000000000000"


def _target() -> PCM16Audio:
    """Synthetic TARGET-like PCM; this suite never opens a real audio asset."""

    samples = array("h")
    for index in range(FRAME_COUNT):
        carrier = 5_500.0 * math.sin(2.0 * math.pi * 223.0 * index / SAMPLE_RATE)
        overtone = 1_400.0 * math.sin(2.0 * math.pi * 337.0 * index / SAMPLE_RATE)
        modulation = 0.72 + 0.18 * math.sin(2.0 * math.pi * 2.1 * index / SAMPLE_RATE)
        samples.append(round((carrier + overtone) * modulation))
    return PCM16Audio(SAMPLE_RATE, 1, samples)


TARGET = _target()
TARGET_PCM_SHA256 = pcm_sha256(TARGET)


def _mapping(span: SampleSpan, *, source_offset_at_midpoint: int) -> tuple[TimeMappingKnot, ...]:
    midpoint = (span.start_sample + span.end_sample) // 2
    return (
        TimeMappingKnot(span.start_sample, span.start_sample),
        TimeMappingKnot(midpoint, midpoint + source_offset_at_midpoint),
        TimeMappingKnot(span.end_sample, span.end_sample),
    )


def _phrase_1_member() -> PerformanceEditMember:
    return PerformanceEditMember(
        member_id="phase2i.case_b.phrase_1.timing_lobe_1",
        semantic_range_id="phase2i.case_b.semantic_range.performance_phrase_1",
        mismatch_span=PHRASE_1_MISMATCH,
        render_span=SampleSpan(82_688, 114_440),
        blend_span=SampleSpan(86_216, 110_912),
        time_mapping=_mapping(PHRASE_1_MISMATCH, source_offset_at_midpoint=1_200),
        mapping_source="PHASE2I3_MODEL_FREE_PERFORMANCE_EVIDENCE_DESCRIPTIVE_UNCALIBRATED",
    )


def _phrase_2_members() -> tuple[PerformanceEditMember, PerformanceEditMember]:
    return (
        PerformanceEditMember(
            member_id="phase2i.case_b.phrase_2.elongation_lobe",
            semantic_range_id="phase2i.case_b.semantic_range.performance_phrase_2",
            mismatch_span=PHRASE_2_MISMATCH_1,
            render_span=SampleSpan(259_088, 289_958),
            blend_span=SampleSpan(262_616, PHRASE_2_GAP.start_sample),
            time_mapping=_mapping(PHRASE_2_MISMATCH_1, source_offset_at_midpoint=1_000),
            mapping_source="PHASE2I3_MODEL_FREE_PERFORMANCE_EVIDENCE_DESCRIPTIVE_UNCALIBRATED",
        ),
        PerformanceEditMember(
            member_id="phase2i.case_b.phrase_2.compensation_lobe",
            semantic_range_id="phase2i.case_b.semantic_range.performance_phrase_2",
            mismatch_span=PHRASE_2_MISMATCH_2,
            render_span=SampleSpan(293_045, 318_623),
            blend_span=SampleSpan(PHRASE_2_GAP.end_sample, 315_095),
            time_mapping=_mapping(PHRASE_2_MISMATCH_2, source_offset_at_midpoint=-800),
            mapping_source="PHASE2I3_MODEL_FREE_PERFORMANCE_EVIDENCE_DESCRIPTIVE_UNCALIBRATED",
        ),
    )


def _plan(kind: str) -> PerformanceRepairPlan:
    phrase_1 = (_phrase_1_member(),)
    phrase_2 = _phrase_2_members()
    if kind == "A1":
        members = phrase_1
        preserved_gaps: tuple[SampleSpan, ...] = ()
    elif kind == "A2":
        members = phrase_2
        preserved_gaps = (PHRASE_2_GAP,)
    elif kind == "A3":
        members = (*phrase_1, *phrase_2)
        preserved_gaps = (PHRASE_2_GAP,)
    else:
        raise AssertionError(kind)
    return PerformanceRepairPlan(
        candidate_kind=kind,
        members=members,
        preserved_gaps=preserved_gaps,
        sample_rate=SAMPLE_RATE,
    )


def _generate(kind: str, candidate_id: str) -> PerformanceRepairCandidate:
    return generate_target_only_performance_candidate(
        TARGET,
        _plan(kind),
        candidate_id=candidate_id,
        analysis_record_sha256=ANALYSIS_RECORD_SHA256,
        target_artifact_sha256=TARGET_PCM_SHA256,
        created_at="2026-09-01T06:00:00Z",
    )


class PerformanceRepairPlanContractTests(unittest.TestCase):
    def test_exact_phase2i3_evidence_spans_and_case_membership(self) -> None:
        a1 = _plan("A1")
        a2 = _plan("A2")
        a3 = _plan("A3")
        self.assertEqual(tuple(item.mismatch_span for item in a1.members), (PHRASE_1_MISMATCH,))
        self.assertEqual(
            tuple(item.mismatch_span for item in a2.members),
            (PHRASE_2_MISMATCH_1, PHRASE_2_MISMATCH_2),
        )
        self.assertEqual(tuple(item.mismatch_span for item in a3.members), (
            PHRASE_1_MISMATCH,
            PHRASE_2_MISMATCH_1,
            PHRASE_2_MISMATCH_2,
        ))
        self.assertTrue(PHRASE_1_SEMANTIC_RANGE.contains(a1.members[0].mismatch_span))
        self.assertTrue(all(PHRASE_2_SEMANTIC_RANGE.contains(item.mismatch_span) for item in a2.members))
        self.assertEqual(a2.preserved_gaps, (PHRASE_2_GAP,))
        self.assertEqual(a3.preserved_gaps, (PHRASE_2_GAP,))

    def test_member_requires_nested_spans_and_identity_mapping_endpoints(self) -> None:
        base = _phrase_1_member()
        with self.assertRaisesRegex(ValidationError, "mismatch|blend|contain"):
            PerformanceEditMember(
                member_id=base.member_id,
                semantic_range_id=base.semantic_range_id,
                mismatch_span=SampleSpan(80_000, 111_000),
                render_span=base.render_span,
                blend_span=base.blend_span,
                time_mapping=base.time_mapping,
                mapping_source=base.mapping_source,
            )
        with self.assertRaisesRegex(ValidationError, "endpoint|identity|mapping"):
            PerformanceEditMember(
                member_id=base.member_id,
                semantic_range_id=base.semantic_range_id,
                mismatch_span=base.mismatch_span,
                render_span=base.render_span,
                blend_span=base.blend_span,
                time_mapping=(
                    TimeMappingKnot(base.mismatch_span.start_sample, base.mismatch_span.start_sample + 1),
                    TimeMappingKnot(base.mismatch_span.end_sample, base.mismatch_span.end_sample),
                ),
                mapping_source=base.mapping_source,
            )

    def test_sparse_members_cannot_overlap_or_cover_the_preserved_gap(self) -> None:
        left, right = _phrase_2_members()
        overlapping_right = PerformanceEditMember(
            member_id=right.member_id,
            semantic_range_id=right.semantic_range_id,
            mismatch_span=right.mismatch_span,
            render_span=SampleSpan(PHRASE_2_GAP.start_sample - 1, right.render_span.end_sample),
            blend_span=SampleSpan(PHRASE_2_GAP.start_sample - 1, right.blend_span.end_sample),
            time_mapping=right.time_mapping,
            mapping_source=right.mapping_source,
        )
        with self.assertRaisesRegex(ValidationError, "gap|overlap|sparse|preserv"):
            PerformanceRepairPlan(
                candidate_kind="A2",
                members=(left, overlapping_right),
                preserved_gaps=(PHRASE_2_GAP,),
                sample_rate=SAMPLE_RATE,
            )

    def test_case_a_span_is_not_a_phase2i3_candidate_member(self) -> None:
        case_a_span = SampleSpan(round(5.135 * SAMPLE_RATE), round(5.454 * SAMPLE_RATE))
        for kind in ("A1", "A2", "A3"):
            self.assertNotIn(case_a_span, tuple(item.mismatch_span for item in _plan(kind).members))


class TargetOnlyGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.a1 = _generate("A1", A1_ID)
        cls.a2 = _generate("A2", A2_ID)
        cls.a3 = _generate("A3", A3_ID)
        cls.no_op = build_no_op_performance_candidate(
            TARGET,
            candidate_id=NO_OP_ID,
            analysis_record_sha256=ANALYSIS_RECORD_SHA256,
            target_artifact_sha256=TARGET_PCM_SHA256,
            created_at="2026-09-01T06:00:00Z",
        )

    def test_generator_api_has_no_reference_or_donor_pcm_argument(self) -> None:
        parameters = set(inspect.signature(generate_target_only_performance_candidate).parameters)
        self.assertEqual(
            parameters,
            {
                "target", "plan", "candidate_id", "analysis_record_sha256",
                "target_artifact_sha256", "created_at",
            },
        )
        self.assertFalse(
            {
                "original_reference", "original_converted", "guide_reference",
                "reference_pcm", "donor_audio", "donor_pcm",
            }
            & parameters
        )
        with self.assertRaises(TypeError):
            generate_target_only_performance_candidate(
                TARGET,
                _plan("A1"),
                candidate_id=A1_ID,
                analysis_record_sha256=ANALYSIS_RECORD_SHA256,
                target_artifact_sha256=TARGET_PCM_SHA256,
                created_at="2026-09-01T06:00:00Z",
                guide_reference=TARGET,
            )

    def test_a1_a2_a3_and_no_op_preserve_format_and_duration(self) -> None:
        for candidate in (self.a1, self.a2, self.a3, self.no_op):
            with self.subTest(candidate=candidate.candidate_kind):
                self.assertEqual(candidate.full_preview.sample_rate, SAMPLE_RATE)
                self.assertEqual(candidate.full_preview.channels, 1)
                self.assertEqual(candidate.full_preview.frame_count, FRAME_COUNT)
                self.assertEqual(candidate.source_pcm_sha256, TARGET_PCM_SHA256)
                self.assertFalse(candidate.automatic_adoption_permitted)

    def test_a1_is_phrase1_only_and_a2_is_phrase2_only(self) -> None:
        for index in range(FRAME_COUNT):
            if not any(span.start_sample <= index < span.end_sample for span in self.a1.plan.blend_spans):
                self.assertEqual(self.a1.full_preview.samples[index], TARGET.samples[index])
            if not any(span.start_sample <= index < span.end_sample for span in self.a2.plan.blend_spans):
                self.assertEqual(self.a2.full_preview.samples[index], TARGET.samples[index])
        self.assertTrue(all(span.end_sample <= PHRASE_1_SEMANTIC_RANGE.end_sample for span in self.a1.actual_edit_spans))
        self.assertTrue(all(span.start_sample >= PHRASE_2_SEMANTIC_RANGE.start_sample for span in self.a2.actual_edit_spans))

    def test_a2_and_a3_preserve_phrase2_internal_gap_sample_exactly(self) -> None:
        for candidate in (self.a2, self.a3):
            with self.subTest(candidate=candidate.candidate_kind):
                self.assertEqual(
                    candidate.full_preview.samples[PHRASE_2_GAP.start_sample:PHRASE_2_GAP.end_sample],
                    TARGET.samples[PHRASE_2_GAP.start_sample:PHRASE_2_GAP.end_sample],
                )
                report = validate_sparse_locality(
                    TARGET,
                    candidate.full_preview,
                    candidate.plan,
                    actual_edit_spans=candidate.actual_edit_spans,
                )
                self.assertTrue(report.outside_blend_sample_equal)
                self.assertTrue(report.preserved_gaps_sample_equal)
                self.assertEqual(report.max_abs_error_outside, 0)

    def test_a3_is_the_sparse_union_not_one_merged_edit(self) -> None:
        self.assertEqual(len(self.a3.plan.members), 3)
        self.assertEqual(len(self.a3.actual_edit_spans), 3)
        self.assertFalse(any(span.contains(PHRASE_2_GAP) for span in self.a3.actual_edit_spans))
        self.assertNotEqual(pcm_sha256(self.a3.full_preview), TARGET_PCM_SHA256)

    def test_a3_is_sample_exact_union_of_independently_qualified_a1_and_a2(self) -> None:
        for index in range(FRAME_COUNT):
            in_a1 = any(span.start_sample <= index < span.end_sample for span in self.a1.plan.blend_spans)
            in_a2 = any(span.start_sample <= index < span.end_sample for span in self.a2.plan.blend_spans)
            expected = (
                self.a1.full_preview.samples[index]
                if in_a1
                else self.a2.full_preview.samples[index]
                if in_a2
                else TARGET.samples[index]
            )
            self.assertEqual(self.a3.full_preview.samples[index], expected)

    def test_each_edit_has_an_exact_ten_ms_target_identity_collar(self) -> None:
        collar = round(SAMPLE_RATE * 0.010)
        for candidate in (self.a1, self.a2, self.a3):
            for member in candidate.plan.members:
                with self.subTest(candidate=candidate.candidate_kind, member=member.member_id):
                    self.assertEqual(
                        candidate.full_preview.samples[
                            member.mismatch_span.start_sample : member.mismatch_span.start_sample + collar
                        ],
                        TARGET.samples[
                            member.mismatch_span.start_sample : member.mismatch_span.start_sample + collar
                        ],
                    )
                    self.assertEqual(
                        candidate.full_preview.samples[
                            member.mismatch_span.end_sample - collar : member.mismatch_span.end_sample
                        ],
                        TARGET.samples[
                            member.mismatch_span.end_sample - collar : member.mismatch_span.end_sample
                        ],
                    )

    def test_generation_is_deterministic_and_artifact_veto_receipts_are_explicit(self) -> None:
        repeated = _generate("A3", A3_ID)
        self.assertEqual(repeated.preview_pcm_sha256, self.a3.preview_pcm_sha256)
        for receipt in self.a3.member_receipts:
            self.assertEqual(receipt["reference_pcm_samples_consumed"], 0)
            self.assertEqual(receipt["timing_effect"]["duration_change_samples"], 0)
            self.assertFalse(receipt["synthesis"]["hidden_resampling"])
            self.assertFalse(receipt["synthesis"]["hidden_normalization"])
            self.assertFalse(receipt["synthesis"]["hidden_duration_change"])
            self.assertTrue(receipt["artifact_metrics"]["numeric_veto_pass"])
            self.assertEqual(
                receipt["artifact_metrics"]["spacey_reverb_like_status"],
                "REQUIRES_HUMAN_LISTENING",
            )

    def test_no_op_is_first_class_exact_identity_with_no_edit_or_blend(self) -> None:
        self.assertEqual(self.no_op.candidate_kind, "NO_OP")
        self.assertEqual(self.no_op.actual_edit_spans, ())
        self.assertEqual(self.no_op.plan.members, ())
        self.assertEqual(self.no_op.plan.blend_spans, ())
        self.assertEqual(pcm_sha256(self.no_op.full_preview), TARGET_PCM_SHA256)
        self.assertEqual(self.no_op.preview_pcm_sha256, TARGET_PCM_SHA256)

    def test_provenance_declares_target_only_and_closed_security_gate(self) -> None:
        for candidate in (self.a1, self.a2, self.a3, self.no_op):
            record = candidate.to_dict()
            self.assertEqual(record["analysis_record_sha256"], ANALYSIS_RECORD_SHA256)
            self.assertEqual(record["source_pcm_sha256"], TARGET_PCM_SHA256)
            self.assertTrue(record["target_waveform_only"])
            self.assertFalse(record["direct_reference_pcm_used"])
            self.assertEqual(record["original_pcm_samples_consumed"], 0)
            self.assertEqual(record["guide_pcm_samples_consumed"], 0)
            self.assertFalse(record["automatic_adoption_permitted"])
            security = record["security"]
            for key in (
                "checkpoint_load", "deserialize", "rvc_inference", "seed_vc_inference",
                "singer_inference", "cuda_model_init", "model_download",
                "dependency_install", "applio_modified", "firewall_modified",
                "appcontainer_modified", "checkpoint_loading_permitted", "production_approved",
            ):
                self.assertFalse(security[key], key)
            self.assertEqual(security["load_authority"], "DENIED")
            self.assertEqual(security["network_isolation"], "PARTIAL_BLOCKED")
            self.assertEqual(security["phase_2a10_blocker"], "PHASE_2A10_BLOCKER_NETWORK_ISOLATION")

    def test_quality_states_do_not_overclaim_human_or_repair_success(self) -> None:
        for candidate in (self.a1, self.a2, self.a3, self.no_op):
            quality = candidate.quality.to_dict()
            self.assertEqual(quality["technical_success"], "PASS")
            self.assertIn(quality["acoustic_success"], {"PASS", "UNCONFIRMED"})
            self.assertEqual(quality["human_success"], "UNCONFIRMED")
            self.assertEqual(quality["repair_success"], "UNCONFIRMED")
            self.assertEqual(quality["target_voice_preservation"], "UNCONFIRMED_NO_QUALIFIED_EVALUATOR")
            self.assertEqual(quality["f0_status"], "NOT_EVALUATED")

    def test_one_external_mutation_fails_sparse_locality(self) -> None:
        mutated = self.a3.full_preview.copy()
        mutated.samples[PHRASE_2_GAP.start_sample + 1] += 1
        with self.assertRaisesRegex(ValidationError, "gap|outside|locality|exact"):
            validate_sparse_locality(
                TARGET,
                mutated,
                self.a3.plan,
                actual_edit_spans=self.a3.actual_edit_spans,
            )


class PerformanceBlindAuditionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.candidates = (
            _generate("A1", A1_ID),
            _generate("A2", A2_ID),
            _generate("A3", A3_ID),
            build_no_op_performance_candidate(
                TARGET,
                candidate_id=NO_OP_ID,
                analysis_record_sha256=ANALYSIS_RECORD_SHA256,
                target_artifact_sha256=TARGET_PCM_SHA256,
                created_at="2026-09-01T06:00:00Z",
            ),
        )
        cls.preparation = build_performance_blind_audition(
            cls.candidates,
            target_pcm_sha256=TARGET_PCM_SHA256,
            seed="phase2i3-synthetic-blind-seed",
            preparation_id="phase2i3-blind-synthetic-001",
            created_at="2026-09-01T06:10:00Z",
        )

    def test_new_blind_set_contains_a1_a2_a3_and_no_op_once(self) -> None:
        self.assertIsInstance(self.preparation, PerformanceBlindAuditionPreparation)
        self.assertEqual(set(self.preparation.candidate_order), {A1_ID, A2_ID, A3_ID, NO_OP_ID})
        self.assertEqual(self.preparation.no_op_candidate_id, NO_OP_ID)
        self.assertEqual(len(self.preparation.blind_labels), 4)
        self.assertEqual(len({label for _, label in self.preparation.blind_labels}), 4)
        self.assertEqual(self.preparation.review_status, "PENDING")
        self.assertIsNone(self.preparation.selected_candidate_id)
        self.assertFalse(self.preparation.automatic_adoption_permitted)
        self.assertFalse(self.preparation.previous_phase2i_blind_evidence_reused)

    def test_blind_question_and_all_six_independent_axes_are_fixed(self) -> None:
        self.assertEqual(
            self.preparation.primary_question,
            "原曲の歌い方に近づきつつ、TARGETの声を最も自然に保っているのはどれですか？",
        )
        self.assertEqual(
            set(self.preparation.rating_axes),
            {
                "pronunciation", "singing_pattern", "syllable_length", "naturalness",
                "target_voice_preservation", "artifact_absence",
            },
        )

    def test_blind_mapping_is_deterministic_opaque_and_immutable(self) -> None:
        repeated = build_performance_blind_audition(
            self.candidates,
            target_pcm_sha256=TARGET_PCM_SHA256,
            seed="phase2i3-synthetic-blind-seed",
            preparation_id="phase2i3-blind-synthetic-001",
            created_at="2026-09-01T06:10:00Z",
        )
        self.assertEqual(self.preparation, repeated)
        public = self.preparation.public_blind_manifest()
        text = str(public)
        for token in ("A1", "A2", "A3", "NO_OP", "candidate_"):
            self.assertNotIn(token, text)
        with self.assertRaises(FrozenInstanceError):
            self.preparation.review_status = "COMPLETED"  # type: ignore[misc]

    def test_missing_no_op_or_wrong_candidate_set_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "NO_OP|A1|A2|A3|candidate set"):
            build_performance_blind_audition(
                self.candidates[:3],
                target_pcm_sha256=TARGET_PCM_SHA256,
                seed="phase2i3-synthetic-blind-seed",
                preparation_id="phase2i3-blind-synthetic-bad",
                created_at="2026-09-01T06:10:00Z",
            )


if __name__ == "__main__":
    unittest.main()
