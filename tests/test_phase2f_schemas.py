from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import re
import unittest

from vocal_repairer.calibration import (
    CalibrationSplit,
    HumanFixtureAnnotation,
    VersionedAnnotationLabel,
)
from vocal_repairer.domain import SampleSpan
from vocal_repairer.fixture_admission import (
    AnnotationAgreementRecord,
    AnnotationAgreementStatus,
    CanonicalFixturePcmReceipt,
    CanonicalPcmAudioReceipt,
    FinalizedFixtureAnnotation,
    FixtureAdmissionRecord,
    FixtureAdmissionStatus,
    RightsDecision,
    RightsVerificationReceipt,
    SourceProvenanceVerificationReceipt,
    measure_annotation_agreement,
)
from vocal_repairer.real_benchmarks import (
    BlendRelation,
    BoundaryAnnotationComparison,
    BoundaryComparisonStatus,
    RealFixtureBenchmarkRecord,
)


SCHEMA_NAMES = (
    "fixture-canonical-pcm-receipt.schema.json",
    "source-provenance-verification-receipt.schema.json",
    "rights-verification-receipt.schema.json",
    "finalized-fixture-annotation.schema.json",
    "annotation-agreement.schema.json",
    "fixture-admission-record.schema.json",
    "boundary-annotation-comparison.schema.json",
    "real-fixture-benchmark-record.schema.json",
)


class _SchemaViolation(AssertionError):
    pass


def _json_equal(left: object, right: object) -> bool:
    return type(left) is type(right) and left == right


def _matches_type(value: object, expected: str) -> bool:
    return {
        "null": value is None,
        "boolean": isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value),
        "string": isinstance(value, str),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
    }[expected]


class _LocalSchemaValidator:
    """Small dependency-free validator for the schema subset used by these contracts.

    The project intentionally has no runtime dependencies.  This keeps the normal
    venv test suite independent of the optional ``jsonschema`` QA tool while still
    exercising serialized instances, local references, and state conditionals.
    """

    def __init__(self, documents: dict[str, dict[str, object]]) -> None:
        self.documents = documents

    def _resolve(self, reference: str, current: str) -> tuple[object, str]:
        filename, _separator, fragment = reference.partition("#")
        target_name = filename or current
        if target_name.startswith(("http://", "https://")) or target_name not in self.documents:
            raise _SchemaViolation(f"unresolved or remote schema reference: {reference}")
        target: object = self.documents[target_name]
        if fragment:
            if not fragment.startswith("/"):
                raise _SchemaViolation(f"unsupported schema fragment: {reference}")
            for encoded in fragment[1:].split("/"):
                token = encoded.replace("~1", "/").replace("~0", "~")
                if not isinstance(target, dict) or token not in target:
                    raise _SchemaViolation(f"unresolved schema fragment: {reference}")
                target = target[token]
        return target, target_name

    def matches(self, instance: object, schema: object, current: str) -> bool:
        try:
            self.validate(instance, schema, current)
        except _SchemaViolation:
            return False
        return True

    def validate(self, instance: object, schema: object, current: str, path: str = "$") -> None:
        if isinstance(schema, bool):
            if not schema:
                raise _SchemaViolation(f"{path}: false schema")
            return
        if not isinstance(schema, dict):
            raise _SchemaViolation(f"{path}: schema is not an object")

        reference = schema.get("$ref")
        if isinstance(reference, str):
            target, target_name = self._resolve(reference, current)
            self.validate(instance, target, target_name, path)

        for item in schema.get("allOf", []):
            self.validate(instance, item, current, path)
        if "anyOf" in schema and not any(
            self.matches(instance, item, current) for item in schema["anyOf"]
        ):
            raise _SchemaViolation(f"{path}: no anyOf branch matched")
        if "oneOf" in schema:
            count = sum(self.matches(instance, item, current) for item in schema["oneOf"])
            if count != 1:
                raise _SchemaViolation(f"{path}: expected one oneOf branch, observed {count}")
        if "not" in schema and self.matches(instance, schema["not"], current):
            raise _SchemaViolation(f"{path}: forbidden schema matched")
        if "if" in schema:
            branch = "then" if self.matches(instance, schema["if"], current) else "else"
            if branch in schema:
                self.validate(instance, schema[branch], current, path)

        expected_type = schema.get("type")
        if expected_type is not None:
            expected_types = [expected_type] if isinstance(expected_type, str) else expected_type
            if not any(_matches_type(instance, value) for value in expected_types):
                raise _SchemaViolation(f"{path}: type mismatch")
        if "const" in schema and not _json_equal(instance, schema["const"]):
            raise _SchemaViolation(f"{path}: const mismatch")
        if "enum" in schema and not any(_json_equal(instance, value) for value in schema["enum"]):
            raise _SchemaViolation(f"{path}: enum mismatch")

        if isinstance(instance, dict):
            required = schema.get("required", [])
            missing = set(required) - set(instance)
            if missing:
                raise _SchemaViolation(f"{path}: missing fields {sorted(missing)}")
            properties = schema.get("properties", {})
            for name, child_schema in properties.items():
                if name in instance:
                    self.validate(instance[name], child_schema, current, f"{path}.{name}")
            additional = schema.get("additionalProperties", True)
            for name in set(instance) - set(properties):
                if additional is False:
                    raise _SchemaViolation(f"{path}: unknown field {name}")
                if isinstance(additional, dict):
                    self.validate(instance[name], additional, current, f"{path}.{name}")
            if "propertyNames" in schema:
                for name in instance:
                    self.validate(name, schema["propertyNames"], current, f"{path}.<key>")
            if len(instance) < schema.get("minProperties", 0):
                raise _SchemaViolation(f"{path}: too few properties")
            if "maxProperties" in schema and len(instance) > schema["maxProperties"]:
                raise _SchemaViolation(f"{path}: too many properties")

        if isinstance(instance, list):
            if len(instance) < schema.get("minItems", 0):
                raise _SchemaViolation(f"{path}: too few items")
            if "maxItems" in schema and len(instance) > schema["maxItems"]:
                raise _SchemaViolation(f"{path}: too many items")
            if schema.get("uniqueItems"):
                encoded = [
                    json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    for item in instance
                ]
                if len(encoded) != len(set(encoded)):
                    raise _SchemaViolation(f"{path}: duplicate items")
            if "items" in schema:
                for index, item in enumerate(instance):
                    self.validate(item, schema["items"], current, f"{path}[{index}]")
            if "contains" in schema:
                count = sum(self.matches(item, schema["contains"], current) for item in instance)
                minimum = schema.get("minContains", 1)
                maximum = schema.get("maxContains")
                if count < minimum or (maximum is not None and count > maximum):
                    raise _SchemaViolation(f"{path}: contains count mismatch")

        if isinstance(instance, str):
            if len(instance) < schema.get("minLength", 0):
                raise _SchemaViolation(f"{path}: string too short")
            pattern = schema.get("pattern")
            if isinstance(pattern, str) and re.search(pattern, instance) is None:
                raise _SchemaViolation(f"{path}: pattern mismatch")
            if schema.get("format") == "date-time":
                try:
                    parsed = datetime.fromisoformat(instance.replace("Z", "+00:00"))
                except ValueError as exc:
                    raise _SchemaViolation(f"{path}: invalid date-time") from exc
                if parsed.tzinfo is None:
                    raise _SchemaViolation(f"{path}: date-time lacks timezone")

        if isinstance(instance, (int, float)) and not isinstance(instance, bool):
            if "minimum" in schema and instance < schema["minimum"]:
                raise _SchemaViolation(f"{path}: below minimum")
            if "maximum" in schema and instance > schema["maximum"]:
                raise _SchemaViolation(f"{path}: above maximum")


def digest(value: int) -> str:
    return f"{value:064X}"


def annotation(*, annotation_id: str = "annotation-a", annotator: str = "annotator-a") -> HumanFixtureAnnotation:
    return HumanFixtureAnnotation(
        annotation_id=annotation_id,
        annotation_version=1,
        supersedes_annotation_hash=None,
        fixture_id="fixture-easy",
        fixture_identity_sha256=digest(1),
        source_audio_hashes=(
            ("original_vocal", digest(2)),
            ("current_cover", digest(3)),
            ("corrected_guide", digest(4)),
        ),
        annotator_pseudonym=annotator,
        annotation_protocol_id="fixture-boundary-annotation",
        annotation_protocol_version="1.0.0",
        annotated_at="2026-08-29T10:00:00+09:00",
        span_schema_version="sample-half-open/1",
        sample_rate=48_000,
        timeline_frame_count=9_600,
        semantic_span=SampleSpan(3_200, 3_500),
        coarse_phone_span=SampleSpan(3_100, 3_600),
        acoustic_contamination_span=SampleSpan(3_000, 3_700),
        stable_left_anchor=SampleSpan(2_500, 2_800),
        stable_right_anchor=SampleSpan(4_000, 4_300),
        blend_span=SampleSpan(2_800, 4_000),
        donor_reference="corrected-guide:fixture-easy",
        contamination_severity=VersionedAnnotationLabel("severity", "1.0", "MEDIUM"),
        annotation_confidence=VersionedAnnotationLabel("confidence", "1.0", "HIGH"),
    )


def representative_instances() -> dict[str, list[dict[str, object]]]:
    pcm = CanonicalFixturePcmReceipt(
        "fixture-easy",
        digest(10),
        tuple(
            CanonicalPcmAudioReceipt(role, digest(20 + index), digest(30 + index), digest(40 + index), 1_024 + index, 48_000, 1, 9_600)
            for index, role in enumerate(("original_vocal", "current_cover", "corrected_guide"))
        ),
    )
    source = SourceProvenanceVerificationReceipt(
        "source-verification-1", "fixture-easy", digest(10), digest(50), digest(51),
        digest(52), digest(53),
        (("original_vocal", digest(30)), ("current_cover", digest(31)), ("corrected_guide", digest(32))),
        "local-user", "hash-and-record-review", "2026-08-29T10:01:00+09:00",
    )
    rights = RightsVerificationReceipt(
        "rights-verification-1", "fixture-easy", digest(10), digest(54), digest(55),
        digest(56), digest(50), digest(51), "PRIVATE_TEST_AND_CALIBRATION",
        RightsDecision.VERIFIED, "local-user", "human-review", "2026-08-29T10:02:00+09:00",
    )
    first_annotation = FinalizedFixtureAnnotation(
        annotation(), "representative fixture annotation", "local-user",
        "fixture-finalization", "1.0.0", "2026-08-29T10:03:00+09:00",
    )
    second_annotation = FinalizedFixtureAnnotation(
        replace(
            annotation(annotation_id="annotation-b", annotator="annotator-b"),
            acoustic_contamination_span=SampleSpan(3_010, 3_720),
            stable_left_anchor=SampleSpan(2_490, 2_790),
            stable_right_anchor=SampleSpan(4_010, 4_310),
            blend_span=SampleSpan(2_790, 4_010),
        ),
        "independent annotation", "reviewer-b", "fixture-finalization", "1.0.0",
        "2026-08-29T10:04:00+09:00",
    )
    insufficient = measure_annotation_agreement(
        "agreement-one", (first_annotation,), created_at="2026-08-29T10:05:00+09:00"
    )
    measured = measure_annotation_agreement(
        "agreement-two", (first_annotation, second_annotation), created_at="2026-08-29T10:06:00+09:00"
    )

    previous = digest(60)
    manifest = digest(61)
    identity_values = (digest(10), digest(1), pcm.identity_sha256, source.verification_sha256)

    def admission(
        status: FixtureAdmissionStatus,
        *,
        evidence: bool = False,
        rights_bound: bool = False,
        annotations_bound: bool = False,
    ) -> FixtureAdmissionRecord:
        return FixtureAdmissionRecord(
            record_id=f"record-{status.value.lower()}",
            admission_id="admission-easy",
            fixture_id="fixture-easy",
            fixture_version="1.0.0",
            status=status,
            previous_record_sha256=None if status is FixtureAdmissionStatus.MISSING_AUDIO else previous,
            manifest_sha256=manifest if status is not FixtureAdmissionStatus.MISSING_AUDIO else None,
            fixture_receipt_sha256=identity_values[0] if evidence else None,
            fixture_identity_sha256=identity_values[1] if evidence else None,
            canonical_pcm_identity_sha256=identity_values[2] if evidence else None,
            source_provenance_verification_sha256=identity_values[3] if evidence else None,
            rights_verification_sha256=rights.verification_sha256 if rights_bound else None,
            annotation_hashes=(first_annotation.annotation.annotation_hash,) if annotations_bound else (),
            annotation_finalization_hashes=(first_annotation.finalization_sha256,) if annotations_bound else (),
            created_at="2026-08-29T10:07:00+09:00",
            reason_codes=(status.value,),
        )

    admission_records = [
        admission(FixtureAdmissionStatus.MISSING_AUDIO),
        admission(FixtureAdmissionStatus.RECEIVED),
        admission(FixtureAdmissionStatus.IDENTITY_VERIFIED, evidence=True),
        admission(FixtureAdmissionStatus.RIGHTS_VERIFIED, evidence=True, rights_bound=True),
        admission(FixtureAdmissionStatus.ANNOTATION_PENDING, evidence=True, rights_bound=True),
        admission(
            FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION,
            evidence=True,
            rights_bound=True,
            annotations_bound=True,
        ),
        FixtureAdmissionRecord(
            "record-blocked", "admission-blocked", "fixture-blocked", "1.0.0",
            FixtureAdmissionStatus.BLOCKED, None, None, None, None, None, None, None,
            (), (), "2026-08-29T10:08:00+09:00", ("RIGHTS_UNRESOLVED",),
        ),
    ]
    boundary_measured = BoundaryAnnotationComparison(
        "comparison-1", "fixture-easy", "candidate-1", first_annotation.annotation.annotation_hash,
        first_annotation.finalization_sha256, digest(70), digest(71), digest(72),
        0, 0, 10, 20, 10, 10, 10, 10,
        BlendRelation.CONTAINS_ANNOTATED_CONTAMINATION, 1.0,
        BoundaryComparisonStatus.MEASURED_UNCALIBRATED, "2026-08-29T10:09:00+09:00",
    )
    boundary_incomplete = BoundaryAnnotationComparison(
        "comparison-2", "fixture-easy", "candidate-2", first_annotation.annotation.annotation_hash,
        first_annotation.finalization_sha256, digest(73), digest(74), digest(75),
        0, 0, None, None, None, None, 10, 10,
        BlendRelation.PARTIAL_OVERLAP, 0.5,
        BoundaryComparisonStatus.EVIDENCE_INCOMPLETE, "2026-08-29T10:10:00+09:00",
    )
    benchmark = RealFixtureBenchmarkRecord(
        "benchmark-real-1", "phase2f-real/1", "fixture-easy", "1.0.0",
        admission_records[5].record_sha256, digest(10), digest(1), pcm.identity_sha256,
        digest(3), (("candidate-1", digest(72)),),
        (("f0-evaluator", "1.0.0"), ("boundary-evaluator", "1.0.0")),
        ("f0-metric/1", "boundary-metric/1"), (digest(80), digest(81)), digest(82),
        (digest(83), digest(84)), digest(85), "phase2f-uncalibrated/1",
        first_annotation.annotation.annotation_id, first_annotation.annotation.annotation_version,
        first_annotation.annotation.annotation_hash, first_annotation.finalization_sha256,
        measured.agreement_sha256, boundary_measured.comparison_sha256,
        CalibrationSplit.CALIBRATION, "execution-1", "phase2f-evaluation/1", digest(86),
        "2026-08-29T10:11:00+09:00",
    )
    return {
        SCHEMA_NAMES[0]: [pcm.to_dict()],
        SCHEMA_NAMES[1]: [source.to_dict()],
        SCHEMA_NAMES[2]: [rights.to_dict()],
        SCHEMA_NAMES[3]: [first_annotation.to_dict()],
        SCHEMA_NAMES[4]: [insufficient.to_dict(), measured.to_dict()],
        SCHEMA_NAMES[5]: [item.to_dict() for item in admission_records],
        SCHEMA_NAMES[6]: [boundary_measured.to_dict(), boundary_incomplete.to_dict()],
        SCHEMA_NAMES[7]: [benchmark.to_dict()],
    }


class Phase2FSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[1]
        cls.documents = {
            path.name: json.loads(path.read_text(encoding="utf-8"))
            for path in (cls.root / "schemas").glob("*.schema.json")
        }
        cls.validator = _LocalSchemaValidator(cls.documents)
        cls.instances = representative_instances()

    def test_phase2f_schemas_are_strict_unique_and_locally_closed(self) -> None:
        ids: set[str] = set()

        def references(value: object):
            if isinstance(value, dict):
                if isinstance(value.get("$ref"), str):
                    yield value["$ref"]
                for child in value.values():
                    yield from references(child)
            elif isinstance(value, list):
                for child in value:
                    yield from references(child)

        for name in SCHEMA_NAMES:
            document = self.documents[name]
            self.assertEqual(document["$schema"], "https://json-schema.org/draft/2020-12/schema")
            self.assertTrue(document["$id"].endswith("/" + name))
            self.assertNotIn(document["$id"], ids)
            ids.add(document["$id"])
            self.assertIs(document["additionalProperties"], False)
            self.assertEqual(set(document["required"]), set(document["properties"]), name)
            for reference in references(document):
                filename = reference.partition("#")[0]
                self.assertFalse(filename.startswith(("http://", "https://")), reference)
                self.validator._resolve(reference, name)

    def test_to_dict_instances_validate_against_declared_schemas(self) -> None:
        for name, instances in self.instances.items():
            for index, instance in enumerate(instances):
                with self.subTest(schema=name, index=index):
                    self.validator.validate(instance, self.documents[name], name)

    def test_state_and_gate_conditionals_fail_closed(self) -> None:
        admission_schema = self.documents[SCHEMA_NAMES[5]]
        received = deepcopy(self.instances[SCHEMA_NAMES[5]][1])
        received["rights_verification_sha256"] = digest(999)
        with self.assertRaises(_SchemaViolation):
            self.validator.validate(received, admission_schema, SCHEMA_NAMES[5])

        qualified = deepcopy(self.instances[SCHEMA_NAMES[5]][5])
        qualified["evaluation_permitted"] = False
        with self.assertRaises(_SchemaViolation):
            self.validator.validate(qualified, admission_schema, SCHEMA_NAMES[5])
        qualified = deepcopy(self.instances[SCHEMA_NAMES[5]][5])
        qualified["checkpoint_loading_permitted"] = True
        with self.assertRaises(_SchemaViolation):
            self.validator.validate(qualified, admission_schema, SCHEMA_NAMES[5])

        blocked = deepcopy(self.instances[SCHEMA_NAMES[5]][6])
        blocked["annotation_hashes"] = [digest(998)]
        blocked["annotation_finalization_hashes"] = [digest(997)]
        with self.assertRaises(_SchemaViolation):
            self.validator.validate(blocked, admission_schema, SCHEMA_NAMES[5])

        rights = deepcopy(self.instances[SCHEMA_NAMES[2]][0])
        rights["scope"] = "PRIVATE_TEST_ONLY"
        with self.assertRaises(_SchemaViolation):
            self.validator.validate(rights, self.documents[SCHEMA_NAMES[2]], SCHEMA_NAMES[2])

    def test_measurement_nullability_and_finalization_constants_fail_closed(self) -> None:
        agreement = deepcopy(self.instances[SCHEMA_NAMES[4]][0])
        agreement["disagreement_samples"]["blend_start"] = 0
        with self.assertRaises(_SchemaViolation):
            self.validator.validate(agreement, self.documents[SCHEMA_NAMES[4]], SCHEMA_NAMES[4])

        boundary = deepcopy(self.instances[SCHEMA_NAMES[6]][0])
        boundary["errors_samples"]["left_anchor_edge"] = None
        with self.assertRaises(_SchemaViolation):
            self.validator.validate(boundary, self.documents[SCHEMA_NAMES[6]], SCHEMA_NAMES[6])

        benchmark = deepcopy(self.instances[SCHEMA_NAMES[7]][0])
        benchmark["threshold_fitted"] = True
        with self.assertRaises(_SchemaViolation):
            self.validator.validate(benchmark, self.documents[SCHEMA_NAMES[7]], SCHEMA_NAMES[7])

        finalized = deepcopy(self.instances[SCHEMA_NAMES[3]][0])
        finalized["private_path"] = "C:/private/fixture.wav"
        with self.assertRaises(_SchemaViolation):
            self.validator.validate(finalized, self.documents[SCHEMA_NAMES[3]], SCHEMA_NAMES[3])


if __name__ == "__main__":
    unittest.main()
