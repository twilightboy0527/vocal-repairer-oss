from __future__ import annotations

from array import array
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from vocal_repairer.artifacts import sha256_bytes
from vocal_repairer.audio import PCM16Audio, decode_pcm16_wav, encode_pcm16_wav, slice_audio
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.generation import DeltaCandidateSink, JobStatus
from vocal_repairer.guide_pipeline import (
    DeltaApplicationMode,
    DeltaBaseAudioRole,
    plan_delta_applications,
    render_verified_delta_reinsertion,
)

from tests.phase2_test_support import make_phase2_environment
from tests.helpers import source_tree_worker_imports


def _wav(values: list[int]) -> bytes:
    return encode_pcm16_wav(PCM16Audio(48_000, 1, array("h", values)))


def _delta(*, semantic: SampleSpan, render: SampleSpan, blend: SampleSpan, base: bytes):
    estimated = _wav([100] * render.length)
    repaired = _wav([200] * render.length)
    return render_verified_delta_reinsertion(
        job_id=f"job_{uuid4().hex}",
        project_id=f"project_{uuid4().hex}",
        repair_region_id=f"repair_{uuid4().hex}",
        base_artifact_id=f"artifact_{uuid4().hex}",
        base_audio_role=DeltaBaseAudioRole.CURRENT_COVER_DRY_VOCAL,
        estimated_lead_artifact_id=f"artifact_{uuid4().hex}",
        repaired_lead_artifact_id=f"artifact_{uuid4().hex}",
        base_audio_wav=base,
        original_estimated_lead_wav=estimated,
        repaired_lead_wav=repaired,
        expected_base_audio_sha256=sha256_bytes(base),
        estimated_lead_parent_audio_sha256=sha256_bytes(base),
        expected_original_estimated_lead_sha256=sha256_bytes(estimated),
        expected_repaired_lead_sha256=sha256_bytes(repaired),
        estimated_lead_execution_manifest_sha256="A" * 64,
        repaired_lead_execution_record_sha256="B" * 64,
        semantic_span=semantic,
        render_span=render,
        blend_span=blend,
        base_audio_span=SampleSpan(0, decode_pcm16_wav(base).frame_count),
    )


class Phase2A5DeltaPublicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(source_tree_worker_imports())

    def test_delta_plan_rejects_double_application(self) -> None:
        base = _wav([0] * 100)
        delta = _delta(
            semantic=SampleSpan(30, 40),
            render=SampleSpan(20, 50),
            blend=SampleSpan(25, 45),
            base=base,
        )
        with self.assertRaises(ValidationError):
            plan_delta_applications(
                (delta.manifest, delta.manifest),
                composite_region_id=f"composite_{uuid4().hex}",
            )

    def test_overlap_requires_explicit_composite_single_pass(self) -> None:
        base = _wav([0] * 100)
        first = _delta(
            semantic=SampleSpan(25, 35), render=SampleSpan(10, 50), blend=SampleSpan(20, 40), base=base
        )
        second = _delta(
            semantic=SampleSpan(45, 55), render=SampleSpan(30, 70), blend=SampleSpan(35, 60), base=base
        )
        with self.assertRaises(ValidationError):
            plan_delta_applications((first.manifest, second.manifest))
        plan = plan_delta_applications(
            (first.manifest, second.manifest),
            composite_region_id=f"composite_{uuid4().hex}",
        )
        self.assertEqual(plan.mode, DeltaApplicationMode.COMPOSITE_SINGLE_PASS)
        self.assertEqual(len(plan.applications), 2)

    def test_non_overlapping_deltas_form_one_non_destructive_plan(self) -> None:
        base = _wav([0] * 120)
        first = _delta(
            semantic=SampleSpan(20, 25), render=SampleSpan(10, 40), blend=SampleSpan(15, 30), base=base
        )
        second = _delta(
            semantic=SampleSpan(80, 85), render=SampleSpan(70, 100), blend=SampleSpan(75, 90), base=base
        )
        plan = plan_delta_applications((second.manifest, first.manifest))
        self.assertEqual(plan.mode, DeltaApplicationMode.SINGLE_PASS_NON_OVERLAPPING)
        self.assertIsNone(plan.composite_region_id)
        self.assertLess(plan.applications[0].blend_span.start_sample, plan.applications[1].blend_span.start_sample)

    def test_fake_runner_delta_can_publish_once_into_candidate_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            environment = make_phase2_environment(Path(temporary))
            outcome = environment.service.run(environment.job)
            self.assertEqual(outcome.status, JobStatus.PUBLISHED)
            record = environment.repository.get_verified_record(environment.job.request.request_id)
            project = environment.store.get_project(environment.project_id)
            base_id = project["tracks"]["current_cover"]["canonical_artifact_id"]
            base_artifact = project["artifacts"][base_id]
            base_wav = (
                Path(temporary)
                / "project-data/projects"
                / environment.project_id
                / base_artifact["relative_path"]
            ).read_bytes()
            base_audio = decode_pcm16_wav(base_wav)
            render = environment.job.request.spans.render_span
            estimated_audio = slice_audio(base_audio, render)
            estimated_wav = encode_pcm16_wav(estimated_audio)
            repaired_wav = (
                environment.repository.workspace(environment.job.job_id)
                / "verified/candidate.wav"
            ).read_bytes()
            delta = render_verified_delta_reinsertion(
                job_id=record.job_id,
                project_id=environment.project_id,
                repair_region_id=environment.repair_id,
                base_artifact_id=base_id,
                base_audio_role=DeltaBaseAudioRole.CURRENT_COVER_DRY_VOCAL,
                estimated_lead_artifact_id=f"artifact_{uuid4().hex}",
                repaired_lead_artifact_id=f"artifact_{uuid4().hex}",
                base_audio_wav=base_wav,
                original_estimated_lead_wav=estimated_wav,
                repaired_lead_wav=repaired_wav,
                expected_base_audio_sha256=base_artifact["blob_sha256"],
                estimated_lead_parent_audio_sha256=base_artifact["blob_sha256"],
                expected_original_estimated_lead_sha256=sha256_bytes(estimated_wav),
                expected_repaired_lead_sha256=record.output_sha256,
                estimated_lead_execution_manifest_sha256="A" * 64,
                repaired_lead_execution_record_sha256=record.sha256(),
                semantic_span=environment.job.request.spans.semantic_span,
                render_span=render,
                blend_span=environment.job.request.spans.blend_span,
                base_audio_span=SampleSpan(0, base_audio.frame_count),
            )
            sink = DeltaCandidateSink(environment.store, environment.repository)
            candidate_id = sink.accept(
                environment.job.request,
                delta,
                guide_source_artifact_id=environment.job.guide_source_artifact_id,
            )
            repeated = sink.accept(
                environment.job.request,
                delta,
                guide_source_artifact_id=environment.job.guide_source_artifact_id,
            )
            self.assertEqual(candidate_id, repeated)
            updated = environment.store.get_project(environment.project_id)
            self.assertEqual(len(updated["candidates"]), 2)
            candidate = next(item for item in updated["candidates"] if item["candidate_id"] == candidate_id)
            self.assertEqual(candidate["producer"]["kind"], "verified_delta_reinsertion")
            self.assertFalse(candidate["producer"]["checkpoint_loading_permitted"])
            adopted = environment.store.adopt_candidate(environment.project_id, candidate_id)
            self.assertEqual(adopted["adoptions"][0]["candidate_id"], candidate_id)


if __name__ == "__main__":
    unittest.main()
