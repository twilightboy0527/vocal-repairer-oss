from __future__ import annotations

from array import array
from dataclasses import replace
from hashlib import sha256
import json
import math
import unittest

from vocal_repairer.audio import PCM16Audio
from vocal_repairer.case_aware import (
    ALL_DISALLOWED_SUPERSEDED_USES,
    CASE_A_HINT_SPAN,
    CASE_A_ID,
    CASE_A_RECORDING_ID,
    CASE_B_ID,
    CASE_B_PROBLEMS,
    CASE_B_RECORDING_ID,
    EXPECTED_SOURCE_SHA256,
    EXPECTED_CANONICAL_PCM,
    OLD_PHASE2I_CANDIDATE_IDS,
    ProblemCase,
    RecordingIdentity,
    SemanticEvidence,
    SemanticSpanStatus,
    SUPERSEDED_STATUS,
    CandidateBinding,
    CaseAwareFixture,
    CaseHumanHint,
    EvidenceUse,
    HintUnit,
    build_authoritative_case_fixture,
    build_phase2i_supersession,
    localize_case_b_target,
    validate_candidate_binding,
)
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.multi_reference import AuthorizedAsset, DerivedAsset, MultiReferenceRole
from vocal_repairer.quality import pcm_sha256


def digest(value: int) -> str:
    return f"{value:064X}"


def canonical_sha256(value: object) -> str:
    return sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest().upper()


def synthetic_audio(role: MultiReferenceRole, *, seconds: float = 6.0) -> PCM16Audio:
    sample_rate = 44_100
    count = round(seconds * sample_rate)
    phase = {
        MultiReferenceRole.ORIGINAL_REFERENCE: 0.0,
        MultiReferenceRole.ORIGINAL_CONVERTED: 0.18,
        MultiReferenceRole.GUIDE_REFERENCE: 0.37,
        MultiReferenceRole.TARGET_CONVERTED: 0.52,
    }[role]
    values = array("h")
    for index in range(count):
        time = index / sample_rate
        local_time = time
        if role is MultiReferenceRole.ORIGINAL_REFERENCE and 0.9 <= time < 1.55:
            local_time = 0.9 + (time - 0.9) * 0.72
        envelope = 0.45 + 0.35 * math.sin(2.0 * math.pi * 1.7 * local_time + phase)
        tone = math.sin(2.0 * math.pi * (185.0 + 13.0 * math.sin(time)) * local_time + phase)
        overtone = 0.25 * math.sin(2.0 * math.pi * 371.0 * local_time)
        values.append(round(9_000 * envelope * (tone + overtone)))
    return PCM16Audio(sample_rate, 1, values)


def fixture_inputs(
    audio_by_role: dict[MultiReferenceRole, PCM16Audio] | None = None,
) -> tuple[tuple[AuthorizedAsset, ...], tuple[DerivedAsset, ...]]:
    audio_by_role = audio_by_role or {
        role: synthetic_audio(role) for role in MultiReferenceRole
    }
    source_counts = {
        MultiReferenceRole.ORIGINAL_REFERENCE: 394_171,
        MultiReferenceRole.ORIGINAL_CONVERTED: 391_704,
        MultiReferenceRole.GUIDE_REFERENCE: 446_376,
        MultiReferenceRole.TARGET_CONVERTED: 401_613,
    }
    source_rates = {
        MultiReferenceRole.ORIGINAL_REFERENCE: 44_100,
        MultiReferenceRole.ORIGINAL_CONVERTED: 44_100,
        MultiReferenceRole.GUIDE_REFERENCE: 48_000,
        MultiReferenceRole.TARGET_CONVERTED: 44_100,
    }
    assets: list[AuthorizedAsset] = []
    derived: list[DerivedAsset] = []
    for index, role in enumerate(MultiReferenceRole, start=1):
        file_hash = EXPECTED_SOURCE_SHA256[role]
        rate = source_rates[role]
        count = source_counts[role]
        assets.append(
            AuthorizedAsset(
                role,
                file_hash,
                f"asset-{index}.flac",
                10_000 + index,
                "FLAC",
                rate,
                2 if role in {MultiReferenceRole.ORIGINAL_REFERENCE, MultiReferenceRole.GUIDE_REFERENCE} else 1,
                count,
                count / rate,
            )
        )
        audio = audio_by_role[role]
        derived.append(
            DerivedAsset(
                role,
                file_hash,
                pcm_sha256(audio),
                audio.sample_rate,
                audio.channels,
                audio.frame_count,
                "TEST_MODEL_FREE_CANONICALIZATION",
            )
        )
    return tuple(assets), tuple(derived)


def fixture(
    audio_by_role: dict[MultiReferenceRole, PCM16Audio] | None = None,
) -> CaseAwareFixture:
    audio_by_role = audio_by_role or {
        role: synthetic_audio(role) for role in MultiReferenceRole
    }
    recording_ids = {
        MultiReferenceRole.ORIGINAL_REFERENCE: "recording.romantic.original_reference.63bf353eed37",
        MultiReferenceRole.ORIGINAL_CONVERTED: CASE_A_RECORDING_ID,
        MultiReferenceRole.GUIDE_REFERENCE: "recording.romantic.guide_reference.c813f426c2ad",
        MultiReferenceRole.TARGET_CONVERTED: CASE_B_RECORDING_ID,
    }
    recordings = tuple(
        RecordingIdentity(
            recording_ids[role],
            role,
            EXPECTED_SOURCE_SHA256[role],
            pcm_sha256(audio_by_role[role]),
            audio_by_role[role].sample_rate,
            audio_by_role[role].frame_count,
        )
        for role in MultiReferenceRole
    )
    by_role = {item.role: item for item in recordings}
    case_a = ProblemCase(
        CASE_A_ID,
        CASE_A_RECORDING_ID,
        (MultiReferenceRole.ORIGINAL_REFERENCE,),
        MultiReferenceRole.ORIGINAL_CONVERTED,
        by_role[MultiReferenceRole.ORIGINAL_CONVERTED].canonical_pcm_sha256,
        ("PRONUNCIATION_PHONEME_ERROR",),
        (
            CaseHumanHint(
                CASE_A_RECORDING_ID,
                MultiReferenceRole.ORIGINAL_CONVERTED,
                "5.135",
                "5.454",
                HintUnit.SECONDS,
                "USER_AUDACITY_AND_SEMANTIC_CORRECTION",
                "HUMAN_SEMANTIC_HINT",
            ),
        ),
        (
            SemanticEvidence(
                "phase2i.case_a.user_pronunciation_report",
                "EXPECTED_VS_OBSERVED_PRONUNCIATION",
                "USER_CORRECTION",
                "いなく",
                "いなか",
                "RVC pronunciation failure reported on ORIGINAL_CONVERTED only",
            ),
        ),
        CASE_A_HINT_SPAN,
        SemanticSpanStatus.HUMAN_SEMANTIC_HINT,
        "PREPARED_HUMAN_HINT_BOUND_NO_CANDIDATE",
    )
    case_b = ProblemCase(
        CASE_B_ID,
        CASE_B_RECORDING_ID,
        (MultiReferenceRole.ORIGINAL_REFERENCE, MultiReferenceRole.GUIDE_REFERENCE),
        MultiReferenceRole.TARGET_CONVERTED,
        by_role[MultiReferenceRole.TARGET_CONVERTED].canonical_pcm_sha256,
        CASE_B_PROBLEMS,
        (
            CaseHumanHint(
                CASE_B_RECORDING_ID,
                MultiReferenceRole.TARGET_CONVERTED,
                None,
                None,
                HintUnit.SEMANTIC_DESCRIPTION,
                "USER_PROVIDED_LYRIC_AND_PERFORMANCE_DESCRIPTION",
                "SEMANTIC_ONLY_NO_TIME_BOUNDARY",
            ),
        ),
        (
            SemanticEvidence(
                "phase2i.case_b.user_performance_report",
                "EXPECTED_VS_OBSERVED_SINGING_PATTERN",
                "USER_DESCRIPTION",
                "犬みたいに一途になって、猫みたいにーいなく、ならないーでねー",
                "犬みたいに一途ーにーなって、猫みたいにいなくなーらーなーいでねー",
                "Composite syllable, vowel, note-allocation, phrase-timing and singing-pattern mismatch",
            ),
        ),
        None,
        SemanticSpanStatus.UNKNOWN_PENDING_TARGET_LOCALIZATION,
        "PENDING_TARGET_LOCALIZATION",
    )
    return CaseAwareFixture(
        "phase2i.fixture.case_aware_multi_reference_v2",
        "phase2i.recording_group.romantic_four_asset_v1",
        recordings,
        (case_a, case_b),
        "2026-09-01T01:00:00Z",
    )


class Phase2I1CaseIsolationTests(unittest.TestCase):
    def test_case_a_exact_hint_is_bound_only_to_original_converted(self) -> None:
        value = fixture().case(CASE_A_ID)
        self.assertEqual(value.recording_id, CASE_A_RECORDING_ID)
        self.assertEqual(value.target_role, MultiReferenceRole.ORIGINAL_CONVERTED)
        self.assertEqual(value.semantic_span, CASE_A_HINT_SPAN)
        self.assertEqual(value.problem_types, ("PRONUNCIATION_PHONEME_ERROR",))
        hint = value.human_hints[0]
        self.assertEqual((hint.start, hint.end, hint.unit), ("5.135", "5.454", HintUnit.SECONDS))
        self.assertEqual(hint.recording_id, value.recording_id)

    def test_case_b_preserves_description_but_has_no_time_span(self) -> None:
        value = fixture().case(CASE_B_ID)
        self.assertEqual(value.recording_id, CASE_B_RECORDING_ID)
        self.assertEqual(value.target_role, MultiReferenceRole.TARGET_CONVERTED)
        self.assertEqual(value.problem_types, CASE_B_PROBLEMS)
        self.assertIsNone(value.semantic_span)
        self.assertFalse(value.candidate_generation_permitted)
        self.assertEqual(value.human_hints[0].unit, HintUnit.SEMANTIC_DESCRIPTION)
        evidence = value.semantic_evidence[0]
        self.assertIn("一途ーにーなって", evidence.observed or "")
        self.assertIn("いなくなーらーなーいでねー", evidence.observed or "")

    def test_case_a_seconds_hint_cannot_bind_to_case_b(self) -> None:
        value = fixture()
        case_a = value.case(CASE_A_ID)
        case_b = value.case(CASE_B_ID)
        wrong_hint = replace(
            case_a.human_hints[0],
            recording_id=CASE_B_RECORDING_ID,
            timeline_role=MultiReferenceRole.TARGET_CONVERTED,
        )
        wrong_case_b = replace(
            case_b,
            human_hints=(wrong_hint,),
            semantic_span=CASE_A_HINT_SPAN,
            semantic_span_status="HUMAN_SEMANTIC_HINT",
        )
        with self.assertRaisesRegex(ValidationError, "human hint|CASE B"):
            CaseAwareFixture(
                value.fixture_id,
                value.recording_group_id,
                value.recordings,
                (case_a, wrong_case_b),
                value.created_at,
            )

    def test_same_numeric_span_cannot_cross_recording(self) -> None:
        value = fixture()
        case_a = value.case(CASE_A_ID)
        case_b = value.case(CASE_B_ID)
        wrong_case_a = replace(
            case_a,
            recording_id=CASE_B_RECORDING_ID,
            target_role=MultiReferenceRole.TARGET_CONVERTED,
            target_asset_hash=value.recording(CASE_B_RECORDING_ID).canonical_pcm_sha256,
        )
        with self.assertRaises(ValidationError):
            CaseAwareFixture(
                value.fixture_id,
                value.recording_group_id,
                value.recordings,
                (wrong_case_a, case_b),
                value.created_at,
            )

    def test_case_b_cannot_target_original_converted(self) -> None:
        value = fixture()
        case_a = value.case(CASE_A_ID)
        case_b = replace(
            value.case(CASE_B_ID),
            recording_id=CASE_A_RECORDING_ID,
            target_role=MultiReferenceRole.ORIGINAL_CONVERTED,
            target_asset_hash=value.recording(CASE_A_RECORDING_ID).canonical_pcm_sha256,
        )
        with self.assertRaises(ValidationError):
            CaseAwareFixture(
                value.fixture_id,
                value.recording_group_id,
                value.recordings,
                (case_a, case_b),
                value.created_at,
            )

    def test_case_record_hash_is_canonical_and_time_span_is_fully_bound(self) -> None:
        record = fixture().to_record()
        expected = record.pop("record_sha256")
        self.assertEqual(canonical_sha256(record), expected)
        case_a = next(item for item in record["cases"] if item["case_id"] == CASE_A_ID)
        span = case_a["semantic_span"]
        self.assertEqual(span["recording_id"], CASE_A_RECORDING_ID)
        self.assertEqual(span["timeline_role"], "ORIGINAL_CONVERTED")
        self.assertEqual(span["start_sample"], 226_454)
        self.assertTrue(span["end_exclusive"])

    def test_authoritative_builder_rejects_a_replaced_source_identity(self) -> None:
        assets, derived = fixture_inputs()
        replaced_assets = (replace(assets[0], file_sha256=digest(99)), *assets[1:])
        with self.assertRaisesRegex(ValidationError, "source identities"):
            build_authoritative_case_fixture(replaced_assets, derived)

    def test_authoritative_builder_rejects_unqualified_canonical_pcm(self) -> None:
        assets, derived = fixture_inputs()
        with self.assertRaisesRegex(ValidationError, "canonical PCM identities"):
            build_authoritative_case_fixture(assets, derived)

    def test_authoritative_builder_accepts_frozen_canonical_metadata(self) -> None:
        assets, _ = fixture_inputs()
        qualified = tuple(
            DerivedAsset(
                asset.role,
                asset.file_sha256,
                EXPECTED_CANONICAL_PCM[asset.role][0],
                44_100,
                1,
                EXPECTED_CANONICAL_PCM[asset.role][1],
                "QUALIFIED_TEST_IDENTITY",
            )
            for asset in assets
        )
        value = build_authoritative_case_fixture(
            assets,
            qualified,
            created_at="2026-09-01T01:00:00Z",
        )
        self.assertEqual(value.case(CASE_A_ID).semantic_span, CASE_A_HINT_SPAN)
        self.assertIsNone(value.case(CASE_B_ID).semantic_span)

    def test_invalid_seconds_hint_fails_with_validation_error(self) -> None:
        with self.assertRaisesRegex(ValidationError, "finite decimal"):
            CaseHumanHint(
                CASE_A_RECORDING_ID,
                MultiReferenceRole.ORIGINAL_CONVERTED,
                "not-a-decimal",
                "5.454",
                HintUnit.SECONDS,
                "USER_TEST",
                "HUMAN_SEMANTIC_HINT",
            )


class Phase2I1CandidateBindingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = fixture()
        self.case_a = self.fixture.case(CASE_A_ID)
        self.case_b = self.fixture.case(CASE_B_ID)

    def binding(self, **changes: object) -> CandidateBinding:
        values: dict[str, object] = {
            "candidate_id": "candidate_" + "1" * 32,
            "case_id": CASE_A_ID,
            "recording_id": self.case_a.recording_id,
            "target_role": self.case_a.target_role,
            "target_asset_hash": self.case_a.target_asset_hash,
            "semantic_span": self.case_a.semantic_span,
        }
        values.update(changes)
        return CandidateBinding(**values)  # type: ignore[arg-type]

    def test_case_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "recording_id"):
            validate_candidate_binding(self.fixture, self.binding(case_id=CASE_B_ID))

    def test_recording_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "recording_id"):
            validate_candidate_binding(
                self.fixture,
                self.binding(recording_id=CASE_B_RECORDING_ID),
            )

    def test_target_role_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "target role"):
            validate_candidate_binding(
                self.fixture,
                self.binding(target_role=MultiReferenceRole.TARGET_CONVERTED),
            )

    def test_target_hash_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "target asset hash"):
            validate_candidate_binding(self.fixture, self.binding(target_asset_hash=digest(99)))

    def test_span_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "semantic span"):
            validate_candidate_binding(
                self.fixture,
                self.binding(semantic_span=SampleSpan(226_455, 240_521)),
            )

    def test_case_b_unknown_span_blocks_candidate(self) -> None:
        binding = self.binding(
            case_id=CASE_B_ID,
            recording_id=self.case_b.recording_id,
            target_role=self.case_b.target_role,
            target_asset_hash=self.case_b.target_asset_hash,
            semantic_span=None,
        )
        with self.assertRaisesRegex(ValidationError, "unknown case semantic span"):
            validate_candidate_binding(self.fixture, binding)

    def test_case_a_is_prepare_only_even_with_exact_binding(self) -> None:
        with self.assertRaisesRegex(ValidationError, "policy blocks"):
            validate_candidate_binding(self.fixture, self.binding())

    def test_superseded_binding_fails_before_generation(self) -> None:
        with self.assertRaisesRegex(ValidationError, "superseded evidence"):
            validate_candidate_binding(
                self.fixture,
                self.binding(evidence_status=SUPERSEDED_STATUS),
            )

    def test_exact_old_candidate_is_rejected_even_if_claimed_active(self) -> None:
        old_candidate = sorted(OLD_PHASE2I_CANDIDATE_IDS)[0]
        with self.assertRaisesRegex(ValidationError, "superseded evidence"):
            validate_candidate_binding(
                self.fixture,
                self.binding(candidate_id=old_candidate, evidence_status="ACTIVE"),
            )


class Phase2I1SupersessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture_record = fixture().to_record()
        self.supersession = build_phase2i_supersession(
            self.fixture_record["record_sha256"],
            created_at="2026-09-01T01:01:00Z",
        )

    def test_exact_old_candidate_and_blind_chain_is_superseded(self) -> None:
        record = self.supersession.to_record()
        self.assertEqual(record["status"], SUPERSEDED_STATUS)
        self.assertEqual(len(record["affected_candidate_ids"]), 3)
        self.assertEqual(record["previous_case_record_sha256"], "94D45AD356DEE4A23CFACFBE11A711C2AFF08E957D45CC6B391EEA0ED56EA931")
        self.assertEqual(record["previous_blind_preparation_sha256"], "7E60CE99A2EDDC1FAA749C74E1B4C63D0C95D72DAF9CE00FC4FE47A4E9D8BE36")
        self.assertFalse(record["valid_evidence_chain_member"])

    def test_old_review_ranking_adoption_benchmark_and_calibration_are_denied(self) -> None:
        self.assertEqual(tuple(ALL_DISALLOWED_SUPERSEDED_USES), tuple(EvidenceUse))
        for use in EvidenceUse:
            with self.subTest(use=use), self.assertRaisesRegex(ValidationError, "use is denied"):
                self.supersession.assert_use_permitted(use)

    def test_supersession_record_hash_is_canonical(self) -> None:
        record = self.supersession.to_record()
        expected = record.pop("record_sha256")
        self.assertEqual(canonical_sha256(record), expected)


class Phase2I1LocalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audio = {role: synthetic_audio(role) for role in MultiReferenceRole}
        cls.fixture = fixture(cls.audio)

    def test_model_free_localization_is_deterministic_and_non_authoritative(self) -> None:
        first = localize_case_b_target(
            self.fixture,
            self.audio,
            top_k=3,
            frame_samples=1_764,
            hop_samples=882,
            created_at="2026-09-01T01:02:00Z",
        )
        second = localize_case_b_target(
            self.fixture,
            self.audio,
            top_k=3,
            frame_samples=1_764,
            hop_samples=882,
            created_at="2026-09-01T01:02:00Z",
        )
        self.assertEqual(first.to_record(), second.to_record())
        record = first.to_record()
        self.assertIsNone(record["semantic_span"])
        self.assertEqual(record["semantic_span_status"], "UNKNOWN_PENDING_TARGET_LOCALIZATION")
        self.assertFalse(record["candidate_generation_permitted"])
        self.assertTrue(all(item["boundary_authority"] == "NONE" for item in record["regions"]))

    def test_wrong_target_pcm_is_rejected(self) -> None:
        changed = dict(self.audio)
        mutated = changed[MultiReferenceRole.TARGET_CONVERTED].copy()
        mutated.samples[100] += 1
        changed[MultiReferenceRole.TARGET_CONVERTED] = mutated
        with self.assertRaisesRegex(ValidationError, "recording registry"):
            localize_case_b_target(self.fixture, changed)

    def test_localization_requires_exact_four_roles(self) -> None:
        changed = dict(self.audio)
        del changed[MultiReferenceRole.ORIGINAL_CONVERTED]
        with self.assertRaisesRegex(ValidationError, "exactly four"):
            localize_case_b_target(self.fixture, changed)

    def test_boolean_frame_configuration_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "frame configuration"):
            localize_case_b_target(self.fixture, self.audio, frame_samples=True)

    def test_boolean_region_duration_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "region duration"):
            localize_case_b_target(self.fixture, self.audio, region_seconds=True)

    def test_non_informative_audio_fails_closed(self) -> None:
        silent = {
            role: PCM16Audio(44_100, 1, array("h", [0]) * (6 * 44_100))
            for role in MultiReferenceRole
        }
        silent_fixture = fixture(silent)
        with self.assertRaisesRegex(ValidationError, "non-informative"):
            localize_case_b_target(
                silent_fixture,
                silent,
                frame_samples=1_764,
                hop_samples=882,
            )


if __name__ == "__main__":
    unittest.main()
