from __future__ import annotations

from array import array
from dataclasses import FrozenInstanceError, fields
import inspect
import math
import unittest

from vocal_repairer.audio import PCM16Audio
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.multi_reference import (
    LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR,
    REFERENCE_GUIDED_TARGET_GRAIN_REMAP,
    AlignmentObservation,
    AuthorizedAsset,
    BlindAuditionPreparation,
    DerivedAsset,
    HumanSemanticHint,
    MultiReferenceCandidatePublication,
    MultiReferenceRole,
    MultiReferenceSpanPlan,
    TimeMappingKnot,
    TimingRepairResult,
    build_multi_reference_publication,
    build_sanitized_phase2i_record,
    estimate_global_alignment,
    estimate_local_dtw_alignment,
    generate_local_timing_repair,
    validate_multi_reference_locality,
)
from vocal_repairer.quality import pcm_sha256


SAMPLE_RATE = 44_100
FRAME_COUNT = 4_410
A_ID = "candidate_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
B_ID = "candidate_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
NO_OP_ID = "candidate_cccccccccccccccccccccccccccccccc"


def _audio(*, shift: int = 0, guide_pattern: bool = False, target_noise: bool = False) -> PCM16Audio:
    """Create deterministic in-memory PCM; this suite never reads an audio file."""

    samples = array("h")
    for index in range(FRAME_COUNT):
        source_index = max(0, min(FRAME_COUNT - 1, index - shift))
        envelope = 0.35 + 0.65 * (0.5 - 0.5 * math.cos(2.0 * math.pi * index / FRAME_COUNT))
        value = envelope * (
            4_200.0 * math.sin(2.0 * math.pi * 220.0 * source_index / SAMPLE_RATE)
            + 1_300.0 * math.sin(2.0 * math.pi * 347.0 * source_index / SAMPLE_RATE)
        )
        if guide_pattern and 1_650 <= index < 2_750:
            warped = 1_650 + ((index - 1_650) * 4 // 5)
            value = envelope * (
                4_200.0 * math.sin(2.0 * math.pi * 220.0 * warped / SAMPLE_RATE)
                + 1_300.0 * math.sin(2.0 * math.pi * 347.0 * warped / SAMPLE_RATE)
            )
        if target_noise and 1_850 <= index < 2_450:
            value += 900.0 if index % 2 else -900.0
        samples.append(int(round(max(-32_768.0, min(32_767.0, value)))))
    return PCM16Audio(SAMPLE_RATE, 1, samples)


def _role_audio() -> dict[MultiReferenceRole, PCM16Audio]:
    return {
        MultiReferenceRole.ORIGINAL_REFERENCE: _audio(),
        MultiReferenceRole.ORIGINAL_CONVERTED: _audio(shift=7),
        MultiReferenceRole.GUIDE_REFERENCE: _audio(guide_pattern=True),
        MultiReferenceRole.TARGET_CONVERTED: _audio(shift=11, target_noise=True),
    }


def _assets() -> tuple[AuthorizedAsset, ...]:
    return tuple(
        AuthorizedAsset(
            role=role,
            file_sha256=(f"{index:X}" * 64),
            filename=f"{role.value.lower().replace('_', '-')}.flac",
            byte_size=100_000 + index,
            format_name="FLAC",
            sample_rate=SAMPLE_RATE,
            channels=1,
            sample_count=FRAME_COUNT,
            duration_seconds=FRAME_COUNT / SAMPLE_RATE,
        )
        for index, role in enumerate(MultiReferenceRole, start=1)
    )


def _derived_assets() -> tuple[DerivedAsset, ...]:
    audio_by_role = _role_audio()
    transforms = {
        MultiReferenceRole.ORIGINAL_REFERENCE: "ALIGNMENT_EVIDENCE_ONLY",
        MultiReferenceRole.ORIGINAL_CONVERTED: "COMPARISON_EVIDENCE_ONLY",
        MultiReferenceRole.GUIDE_REFERENCE: "TIMING_PATTERN_EVIDENCE_ONLY",
        MultiReferenceRole.TARGET_CONVERTED: "SOLE_REPAIR_TARGET_CANONICAL_PCM",
    }
    authorized = {item.role: item for item in _assets()}
    return tuple(
        DerivedAsset(
            role=role,
            source_file_sha256=authorized[role].file_sha256,
            pcm_sha256=pcm_sha256(audio_by_role[role]),
            sample_rate=SAMPLE_RATE,
            channels=1,
            sample_count=FRAME_COUNT,
            transform=transforms[role],
        )
        for role in MultiReferenceRole
    )


def _plan() -> MultiReferenceSpanPlan:
    return MultiReferenceSpanPlan(
        semantic_span=SampleSpan(1_323, 3_087),
        render_span=SampleSpan(512, 3_840),
        blend_span=SampleSpan(1_024, 3_328),
        timing_deviation_span=SampleSpan(1_536, 2_560),
        acoustic_contamination_span=SampleSpan(1_472, 2_688),
        stable_left_anchor=SampleSpan(640, 960),
        stable_right_anchor=SampleSpan(3_360, 3_680),
        sample_rate=SAMPLE_RATE,
    )


def _time_mapping() -> tuple[TimeMappingKnot, ...]:
    return (
        TimeMappingKnot(output_sample=1_536, source_sample=1_536),
        TimeMappingKnot(output_sample=2_048, source_sample=1_920),
        TimeMappingKnot(output_sample=2_560, source_sample=2_560),
    )


def _generate(strategy: str, *, reference_role: MultiReferenceRole) -> TimingRepairResult:
    return generate_local_timing_repair(
        _role_audio()[MultiReferenceRole.TARGET_CONVERTED],
        plan=_plan(),
        strategy=strategy,
        time_mapping=_time_mapping(),
        reference_role=reference_role,
    )


class MultiReferenceIdentityTests(unittest.TestCase):
    def test_exact_four_roles_are_frozen(self) -> None:
        self.assertEqual(
            {role.value for role in MultiReferenceRole},
            {"ORIGINAL_REFERENCE", "ORIGINAL_CONVERTED", "GUIDE_REFERENCE", "TARGET_CONVERTED"},
        )
        self.assertEqual({item.role for item in _assets()}, set(MultiReferenceRole))
        self.assertEqual({item.role for item in _derived_assets()}, set(MultiReferenceRole))

    def test_identity_contracts_carry_metadata_not_audio_or_absolute_paths(self) -> None:
        self.assertEqual(
            {item.name for item in fields(AuthorizedAsset)},
            {"role", "file_sha256", "filename", "byte_size", "format_name", "sample_rate", "channels", "sample_count", "duration_seconds"},
        )
        self.assertEqual(
            {item.name for item in fields(DerivedAsset)},
            {"role", "source_file_sha256", "pcm_sha256", "sample_rate", "channels", "sample_count", "transform"},
        )
        self.assertFalse(
            {"audio", "samples", "pcm_bytes", "path"}
            & ({item.name for item in fields(AuthorizedAsset)} | {item.name for item in fields(DerivedAsset)})
        )
        self.assertTrue(all("/" not in item.filename and "\\" not in item.filename for item in _assets()))

    def test_human_seconds_hint_is_approximate_and_sample_deterministic(self) -> None:
        hint = HumanSemanticHint.from_seconds(0.03, 0.07, SAMPLE_RATE)
        self.assertEqual(hint.semantic_span, SampleSpan(1_323, 3_087))
        self.assertEqual(hint.sample_rate, SAMPLE_RATE)
        self.assertTrue(hint.approximate)
        self.assertFalse(hint.exact_acoustic_boundary_claim)


class MultiReferenceAlignmentTests(unittest.TestCase):
    def test_global_and_local_alignment_are_deterministic_observations(self) -> None:
        audio = _role_audio()
        global_first = estimate_global_alignment(
            audio[MultiReferenceRole.ORIGINAL_REFERENCE],
            audio[MultiReferenceRole.TARGET_CONVERTED],
            source_role=MultiReferenceRole.ORIGINAL_REFERENCE,
            target_role=MultiReferenceRole.TARGET_CONVERTED,
        )
        global_second = estimate_global_alignment(
            audio[MultiReferenceRole.ORIGINAL_REFERENCE],
            audio[MultiReferenceRole.TARGET_CONVERTED],
            source_role=MultiReferenceRole.ORIGINAL_REFERENCE,
            target_role=MultiReferenceRole.TARGET_CONVERTED,
        )
        local_first = estimate_local_dtw_alignment(
            audio[MultiReferenceRole.GUIDE_REFERENCE],
            audio[MultiReferenceRole.TARGET_CONVERTED],
            source_span=_plan().semantic_span,
            target_span=_plan().semantic_span,
            source_role=MultiReferenceRole.GUIDE_REFERENCE,
            target_role=MultiReferenceRole.TARGET_CONVERTED,
        )
        local_second = estimate_local_dtw_alignment(
            audio[MultiReferenceRole.GUIDE_REFERENCE],
            audio[MultiReferenceRole.TARGET_CONVERTED],
            source_span=_plan().semantic_span,
            target_span=_plan().semantic_span,
            source_role=MultiReferenceRole.GUIDE_REFERENCE,
            target_role=MultiReferenceRole.TARGET_CONVERTED,
        )
        self.assertIsInstance(global_first, AlignmentObservation)
        self.assertIsInstance(local_first, AlignmentObservation)
        self.assertEqual(global_first, global_second)
        self.assertEqual(local_first, local_second)

    def test_time_mapping_must_be_strict_monotonic_and_cover_timing_span(self) -> None:
        target = _role_audio()[MultiReferenceRole.TARGET_CONVERTED]
        bad_maps = (
            (
                TimeMappingKnot(output_sample=1_536, source_sample=1_536),
                TimeMappingKnot(output_sample=2_048, source_sample=1_200),
                TimeMappingKnot(output_sample=2_560, source_sample=2_560),
            ),
            (
                TimeMappingKnot(output_sample=1_600, source_sample=1_600),
                TimeMappingKnot(output_sample=2_500, source_sample=2_500),
            ),
        )
        for mapping in bad_maps:
            with self.subTest(mapping=mapping):
                with self.assertRaisesRegex(ValidationError, "monotonic|strict|cover|endpoint"):
                    generate_local_timing_repair(
                        target,
                        plan=_plan(),
                        strategy=LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR,
                        time_mapping=mapping,
                        reference_role=MultiReferenceRole.ORIGINAL_REFERENCE,
                    )


class TargetOnlyTimingRepairTests(unittest.TestCase):
    def test_generation_api_accepts_only_target_pcm_not_reference_pcm(self) -> None:
        parameters = inspect.signature(generate_local_timing_repair).parameters
        self.assertEqual(set(parameters), {"target", "plan", "strategy", "time_mapping", "reference_role"})
        self.assertFalse(
            {"original_reference", "original_converted", "guide_reference", "reference_pcm", "donor_audio"}
            & set(parameters)
        )

    def test_direct_reference_pcm_keyword_is_rejected_by_the_target_only_api(self) -> None:
        with self.assertRaises(TypeError):
            generate_local_timing_repair(
                _role_audio()[MultiReferenceRole.TARGET_CONVERTED],
                plan=_plan(),
                strategy=REFERENCE_GUIDED_TARGET_GRAIN_REMAP,
                time_mapping=_time_mapping(),
                reference_role=MultiReferenceRole.GUIDE_REFERENCE,
                direct_reference_pcm=_role_audio()[MultiReferenceRole.GUIDE_REFERENCE],
            )

    def test_both_strategies_are_deterministic_and_preserve_target_format(self) -> None:
        target = _role_audio()[MultiReferenceRole.TARGET_CONVERTED]
        cases = (
            (LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR, MultiReferenceRole.ORIGINAL_REFERENCE),
            (REFERENCE_GUIDED_TARGET_GRAIN_REMAP, MultiReferenceRole.GUIDE_REFERENCE),
        )
        for strategy, role in cases:
            with self.subTest(strategy=strategy):
                first = _generate(strategy, reference_role=role)
                second = _generate(strategy, reference_role=role)
                self.assertIsInstance(first, TimingRepairResult)
                self.assertEqual(first, second)
                self.assertEqual(first.full_preview.sample_rate, target.sample_rate)
                self.assertEqual(first.full_preview.channels, target.channels)
                self.assertEqual(first.full_preview.frame_count, target.frame_count)
                self.assertEqual(first.render_audio.frame_count, _plan().render_span.length)
                self.assertTrue(_plan().blend_span.contains(first.actual_edit_span))
                self.assertNotEqual(pcm_sha256(first.full_preview), pcm_sha256(target))

    def test_non_timing_reference_roles_are_rejected(self) -> None:
        for role in (MultiReferenceRole.ORIGINAL_CONVERTED, MultiReferenceRole.TARGET_CONVERTED):
            with self.subTest(role=role):
                with self.assertRaisesRegex(ValidationError, "reference role|timing evidence|target-only"):
                    _generate(LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR, reference_role=role)

    def test_outside_blend_is_exact_and_one_external_mutation_fails(self) -> None:
        target = _role_audio()[MultiReferenceRole.TARGET_CONVERTED]
        result = _generate(LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR, reference_role=MultiReferenceRole.ORIGINAL_REFERENCE)
        report = validate_multi_reference_locality(target, result.full_preview, plan=_plan())
        self.assertTrue(report.outside_sample_equal)
        self.assertEqual(report.max_abs_error_outside, 0)
        self.assertEqual(report.rms_error_outside, 0.0)
        changed = result.full_preview.copy()
        changed.samples[100] += 1
        failed = validate_multi_reference_locality(target, changed, plan=_plan())
        self.assertFalse(failed.outside_sample_equal)
        self.assertEqual(failed.max_abs_error_outside, 1)


class MultiReferencePublicationTests(unittest.TestCase):
    def _publication(self, result: TimingRepairResult, candidate_id: str) -> MultiReferenceCandidatePublication:
        return build_multi_reference_publication(
            result,
            candidate_id=candidate_id,
            execution_id=f"execution_{candidate_id}",
            repair_id="repair_phase2i_synthetic_001",
            repair_revision_sha256="9" * 64,
            base_current_cover_artifact_id="artifact_target_converted",
            base_current_cover_artifact_sha256="8" * 64,
            base_current_cover_pcm_sha256=pcm_sha256(_role_audio()[MultiReferenceRole.TARGET_CONVERTED]),
            authorized_assets=_assets(),
            derived_assets=_derived_assets(),
            analysis_record_sha256="7" * 64,
            created_at="2026-09-01T00:00:00Z",
        )

    def test_publication_rejects_missing_or_duplicate_role_closure(self) -> None:
        result = _generate(LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR, reference_role=MultiReferenceRole.ORIGINAL_REFERENCE)
        missing = tuple(item for item in _assets() if item.role is not MultiReferenceRole.GUIDE_REFERENCE)
        duplicate = (*_assets(), _assets()[0])
        for assets in (missing, duplicate):
            with self.subTest(roles=[item.role.value for item in assets]):
                with self.assertRaisesRegex(ValidationError, "four|role|duplicate|closure"):
                    build_multi_reference_publication(
                        result,
                        candidate_id=A_ID,
                        execution_id="execution_phase2i_bad",
                        repair_id="repair_phase2i_synthetic_001",
                        repair_revision_sha256="9" * 64,
                        base_current_cover_artifact_id="artifact_target_converted",
                        base_current_cover_artifact_sha256="8" * 64,
                        base_current_cover_pcm_sha256=pcm_sha256(_role_audio()[MultiReferenceRole.TARGET_CONVERTED]),
                        authorized_assets=assets,
                        derived_assets=_derived_assets(),
                        analysis_record_sha256="7" * 64,
                        created_at="2026-09-01T00:00:00Z",
                    )

    def test_publication_keeps_all_gates_closed(self) -> None:
        publication = self._publication(
            _generate(LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR, reference_role=MultiReferenceRole.ORIGINAL_REFERENCE),
            A_ID,
        )
        self.assertIsInstance(publication, MultiReferenceCandidatePublication)
        self.assertFalse(publication.direct_reference_pcm_used)
        self.assertFalse(publication.checkpoint_loading_permitted)
        self.assertFalse(publication.production_approved)
        self.assertEqual(publication.load_authority, "DENIED")

    def test_blind_a_b_no_op_preparation_is_immutable_and_non_adopting(self) -> None:
        preparation = BlindAuditionPreparation(
            candidate_order=(A_ID, NO_OP_ID, B_ID),
            blind_labels=((A_ID, "A"), (NO_OP_ID, "B"), (B_ID, "C")),
            no_op_candidate_id=NO_OP_ID,
            review_status="PENDING",
            automatic_adoption_permitted=False,
            randomization_seed_sha256="6" * 64,
        )
        self.assertEqual(set(preparation.candidate_order), {A_ID, B_ID, NO_OP_ID})
        self.assertFalse(preparation.automatic_adoption_permitted)
        with self.assertRaises(FrozenInstanceError):
            preparation.review_status = "COMPLETED"  # type: ignore[misc]
        with self.assertRaisesRegex(ValidationError, "NO_OP|three|candidate"):
            BlindAuditionPreparation(
                candidate_order=(A_ID, B_ID),
                blind_labels=((A_ID, "A"), (B_ID, "B")),
                no_op_candidate_id=NO_OP_ID,
                review_status="PENDING",
                automatic_adoption_permitted=False,
                randomization_seed_sha256="6" * 64,
            )

    def test_sanitized_record_has_a_b_no_op_and_no_private_or_model_state(self) -> None:
        a = self._publication(
            _generate(LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR, reference_role=MultiReferenceRole.ORIGINAL_REFERENCE),
            A_ID,
        )
        b = self._publication(
            _generate(REFERENCE_GUIDED_TARGET_GRAIN_REMAP, reference_role=MultiReferenceRole.GUIDE_REFERENCE),
            B_ID,
        )
        blind = BlindAuditionPreparation(
            candidate_order=(A_ID, NO_OP_ID, B_ID),
            blind_labels=((A_ID, "A"), (NO_OP_ID, "B"), (B_ID, "C")),
            no_op_candidate_id=NO_OP_ID,
            review_status="PENDING",
            automatic_adoption_permitted=False,
            randomization_seed_sha256="6" * 64,
        )
        record = build_sanitized_phase2i_record(
            run_id="phase2i-synthetic-001",
            publications=(a, b),
            blind_audition=blind,
            authorized_assets=_assets(),
            derived_assets=_derived_assets(),
            analysis_record_sha256="7" * 64,
            created_at="2026-09-01T00:00:00Z",
        )
        self.assertEqual({item["candidate_id"] for item in record["candidates"]}, {A_ID, B_ID, NO_OP_ID})
        no_op = next(item for item in record["candidates"] if item["candidate_id"] == NO_OP_ID)
        self.assertEqual(no_op["candidate_type"], "NO_OP")
        self.assertEqual(record["human_audition"]["review_status"], "PENDING")
        self.assertFalse(record["human_audition"]["automatic_adoption_permitted"])
        security = record["security"]
        for field in (
            "checkpoint_load", "deserialize", "rvc_inference", "seed_vc_inference", "singer_inference",
            "cuda_model_init", "model_download", "dependency_install", "applio_modified",
            "checkpoint_loading_permitted", "production_approved",
        ):
            self.assertFalse(security[field], field)
        self.assertEqual(security["load_authority"], "DENIED")
        self.assertEqual(security["network_isolation"], "PARTIAL_BLOCKED")
        text = str(record)
        self.assertNotIn("C:\\", text)
        self.assertNotIn("C:/", text)
        self.assertNotIn(".wav", text.lower())


if __name__ == "__main__":
    unittest.main()
