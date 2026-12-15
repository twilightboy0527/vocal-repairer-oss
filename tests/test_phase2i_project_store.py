from __future__ import annotations

from array import array
from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest

from vocal_repairer.audio import AdoptedCandidate, PCM16Audio, compose_candidates, encode_pcm16_wav
from vocal_repairer.domain import SampleSpan, repair_revision_sha256
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.multi_reference import (
    AuthorizedAsset,
    DerivedAsset,
    LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR,
    MultiReferenceRole,
    MultiReferenceSpanPlan,
    REFERENCE_GUIDED_TARGET_GRAIN_REMAP,
    TimeMappingKnot,
    build_multi_reference_publication,
    generate_local_timing_repair,
    validate_multi_reference_locality,
)
from vocal_repairer.project_store import ProjectStore
from vocal_repairer.quality import pcm_sha256


def fixture() -> PCM16Audio:
    samples = array("h")
    for index in range(14_000):
        carrier_hz = 180.0 + 20.0 * math.sin(2.0 * math.pi * index / 7_000)
        value = 7_000 * math.sin(2.0 * math.pi * carrier_hz * index / 44_100)
        value += 900 * math.sin(2.0 * math.pi * 733.0 * index / 44_100)
        samples.append(int(round(value)))
    return PCM16Audio(44_100, 1, samples)


def plan() -> MultiReferenceSpanPlan:
    return MultiReferenceSpanPlan(
        semantic_span=SampleSpan(4_000, 8_000),
        render_span=SampleSpan(1_000, 12_000),
        blend_span=SampleSpan(3_000, 10_000),
        timing_deviation_span=SampleSpan(4_000, 9_000),
        acoustic_contamination_span=SampleSpan(4_500, 7_500),
        stable_left_anchor=SampleSpan(1_500, 3_000),
        stable_right_anchor=SampleSpan(10_000, 11_500),
        sample_rate=44_100,
        coarse_phone_span=SampleSpan(5_000, 7_000),
    )


class MultiReferenceProjectStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.store = ProjectStore(Path(self.temporary.name) / "private-data")
        project = self.store.create_project("Phase 2-I", 44_100)
        self.project_id = project["project_id"]
        self.source = fixture()
        payload = encode_pcm16_wav(self.source)
        self.store.set_track(self.project_id, "original_vocal", payload, "reference.wav")
        self.store.set_track(self.project_id, "current_cover", payload, "target.wav")
        project = self.store.create_repair(
            self.project_id,
            {
                "spans": plan().repair_spans.to_dict(),
                "strategy": "self_donor_micro_repair",
                "issue_type": "pronunciation",
                "label": "multi-reference timing repair",
            },
        )
        self.repair = project["repairs"][-1]
        self.base_id = self.repair["base_current_cover_artifact_id"]
        self.base_artifact = project["artifacts"][self.base_id]
        self.source = self.store.track_audio(self.project_id, "current_cover")
        self.authorized_assets = tuple(
            AuthorizedAsset(
                role=role,
                file_sha256=f"{index:X}" * 64,
                filename=f"authorized-{index}.flac",
                byte_size=10_000 + index,
                format_name="FLAC",
                sample_rate=44_100,
                channels=1,
                sample_count=self.source.frame_count,
                duration_seconds=self.source.frame_count / 44_100,
            )
            for index, role in enumerate(MultiReferenceRole, start=1)
        )
        self.derived_assets = tuple(
            DerivedAsset(
                role=asset.role,
                source_file_sha256=asset.file_sha256,
                pcm_sha256=(
                    pcm_sha256(self.source)
                    if asset.role is MultiReferenceRole.TARGET_CONVERTED
                    else f"{index:X}" * 64
                ),
                sample_rate=44_100,
                channels=1,
                sample_count=self.source.frame_count,
                transform="explicit mono PCM16 at project canonical rate",
            )
            for index, asset in enumerate(self.authorized_assets, start=5)
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def result(self, strategy: str):
        if strategy == LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR:
            middle_output = 6_500
            reference_role = MultiReferenceRole.GUIDE_REFERENCE
        else:
            middle_output = 7_000
            reference_role = MultiReferenceRole.ORIGINAL_REFERENCE
        return generate_local_timing_repair(
            self.source,
            plan(),
            strategy=strategy,
            time_mapping=(
                TimeMappingKnot(4_000, 4_000),
                TimeMappingKnot(middle_output, 6_000),
                TimeMappingKnot(9_000, 9_000),
            ),
            reference_role=reference_role,
        )

    def publication(
        self,
        strategy: str = LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR,
        *,
        candidate_id: str | None = None,
    ):
        result = self.result(strategy)
        default_id = (
            "candidate_" + "1" * 32
            if strategy == LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR
            else "candidate_" + "2" * 32
        )
        publication = build_multi_reference_publication(
            result,
            candidate_id=candidate_id or default_id,
            execution_id="execution_" + strategy.lower(),
            repair_id=self.repair["repair_id"],
            repair_revision_sha256=repair_revision_sha256(self.repair),
            base_current_cover_artifact_id=self.base_id,
            base_current_cover_artifact_sha256=self.base_artifact["blob_sha256"],
            base_current_cover_pcm_sha256=pcm_sha256(self.source),
            authorized_assets=self.authorized_assets,
            derived_assets=self.derived_assets,
            analysis_record_sha256="A" * 64,
            created_at="2026-08-31T00:00:00Z",
        )
        return result, publication, encode_pcm16_wav(result.render_audio)

    def test_a_and_b_publish_through_phase1_composer_and_remain_local(self) -> None:
        for strategy in (
            LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR,
            REFERENCE_GUIDED_TARGET_GRAIN_REMAP,
        ):
            with self.subTest(strategy=strategy):
                result, publication, payload = self.publication(strategy)
                candidate_id = self.store.publish_multi_reference_self_donor_candidate(
                    self.project_id,
                    self.repair["repair_id"],
                    publication,
                    payload,
                )
                stored_render = self.store.candidate_audio(self.project_id, candidate_id)
                preview = compose_candidates(
                    self.source,
                    (AdoptedCandidate(candidate_id, stored_render, plan().repair_spans),),
                )
                self.assertEqual(preview.samples, result.full_preview.samples)
                self.assertEqual(
                    preview.samples[: plan().blend_span.start_sample],
                    self.source.samples[: plan().blend_span.start_sample],
                )
                self.assertEqual(
                    preview.samples[plan().blend_span.end_sample :],
                    self.source.samples[plan().blend_span.end_sample :],
                )
                locality = validate_multi_reference_locality(self.source, preview, plan=plan())
                self.assertTrue(locality.outside_sample_equal)
                self.assertEqual(locality.max_abs_error_outside, 0)
                self.assertEqual(locality.rms_error_outside, 0.0)

        project = self.store.get_project(self.project_id)
        generated = [
            item
            for item in project["candidates"]
            if item["producer"]["kind"] == "self_donor_multi_reference_timing_repair"
        ]
        self.assertEqual(len(generated), 2)
        self.assertEqual(
            {item["producer"]["strategy"] for item in generated},
            {LOCAL_TIMING_VOWEL_ALLOCATION_REPAIR, REFERENCE_GUIDED_TARGET_GRAIN_REMAP},
        )

    def test_publication_is_idempotent(self) -> None:
        _result, publication, payload = self.publication()
        first = self.store.publish_multi_reference_self_donor_candidate(
            self.project_id, self.repair["repair_id"], publication, payload
        )
        after_first = self.store.get_project(self.project_id)
        second = self.store.publish_multi_reference_self_donor_candidate(
            self.project_id, self.repair["repair_id"], publication, payload
        )
        after_second = self.store.get_project(self.project_id)
        self.assertEqual(first, second)
        self.assertEqual(after_first["document_revision"], after_second["document_revision"])
        self.assertEqual(
            len([item for item in after_second["candidates"] if item["candidate_id"] == first]),
            1,
        )

    def test_candidate_id_collision_is_rejected(self) -> None:
        _result_a, publication_a, payload_a = self.publication()
        self.store.publish_multi_reference_self_donor_candidate(
            self.project_id, self.repair["repair_id"], publication_a, payload_a
        )
        _result_b, publication_b, payload_b = self.publication(
            REFERENCE_GUIDED_TARGET_GRAIN_REMAP,
            candidate_id=publication_a.candidate_id,
        )
        with self.assertRaisesRegex(ConflictError, "Candidate ID already exists"):
            self.store.publish_multi_reference_self_donor_candidate(
                self.project_id, self.repair["repair_id"], publication_b, payload_b
            )

    def test_publication_for_another_repair_is_rejected(self) -> None:
        _result, publication, payload = self.publication()
        other = self.store.create_repair(
            self.project_id,
            {"spans": plan().repair_spans.to_dict(), "strategy": "self_donor_micro_repair"},
        )["repairs"][-1]
        with self.assertRaisesRegex(ConflictError, "another Repair revision"):
            self.store.publish_multi_reference_self_donor_candidate(
                self.project_id, other["repair_id"], publication, payload
            )

    def test_stale_repair_is_rejected(self) -> None:
        _result, publication, payload = self.publication()
        replacement = self.source.copy()
        replacement.samples[0] += 1
        self.store.set_track(
            self.project_id,
            "current_cover",
            encode_pcm16_wav(replacement),
            "replacement.wav",
        )
        stale = next(
            item
            for item in self.store.get_project(self.project_id)["repairs"]
            if item["repair_id"] == self.repair["repair_id"]
        )
        self.assertEqual(stale["status"], "stale_base")
        with self.assertRaisesRegex(ConflictError, "stale Repair Region"):
            self.store.publish_multi_reference_self_donor_candidate(
                self.project_id, self.repair["repair_id"], publication, payload
            )

    def test_wrong_base_binding_is_rejected(self) -> None:
        _result, publication, payload = self.publication()
        forged = replace(publication, base_current_cover_artifact_id="artifact_wrong")
        with self.assertRaisesRegex(ConflictError, "base identity mismatch"):
            self.store.publish_multi_reference_self_donor_candidate(
                self.project_id, self.repair["repair_id"], forged, payload
            )

    def test_wrong_repair_revision_is_rejected(self) -> None:
        _result, publication, payload = self.publication()
        forged = replace(publication, repair_revision_sha256="F" * 64)
        with self.assertRaisesRegex(ConflictError, "another Repair revision"):
            self.store.publish_multi_reference_self_donor_candidate(
                self.project_id, self.repair["repair_id"], forged, payload
            )

    def test_manual_import_remains_forbidden(self) -> None:
        with self.assertRaisesRegex(ConflictError, "manual import is forbidden"):
            self.store.import_candidate(
                self.project_id,
                self.repair["repair_id"],
                encode_pcm16_wav(self.source),
                "manual.wav",
            )

    def test_publication_and_persisted_producer_keep_all_gates_closed(self) -> None:
        _result, publication, payload = self.publication()
        with self.assertRaises(ValidationError):
            replace(publication, checkpoint_loading_permitted=True)
        candidate_id = self.store.publish_multi_reference_self_donor_candidate(
            self.project_id, self.repair["repair_id"], publication, payload
        )
        project = self.store.get_project(self.project_id)
        candidate = next(item for item in project["candidates"] if item["candidate_id"] == candidate_id)
        producer = candidate["producer"]
        self.assertEqual(producer["kind"], "self_donor_multi_reference_timing_repair")
        self.assertFalse(producer["checkpoint_loading_permitted"])
        self.assertFalse(producer["production_approved"])
        self.assertEqual(producer["load_authority"], "DENIED")
        self.assertEqual(producer["network_isolation"], "PARTIAL_BLOCKED")
        self.assertEqual(
            producer["phase_2a10_blocker"],
            "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
        )
        self.assertTrue(producer["target_waveform_only"])
        self.assertFalse(producer["direct_reference_pcm_used"])


if __name__ == "__main__":
    unittest.main()
