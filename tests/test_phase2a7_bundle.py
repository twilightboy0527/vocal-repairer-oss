from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import inspect
import json
from pathlib import Path
import tempfile
import unittest

from vocal_repairer.generation import (
    ApprovalStatus,
    ApprovedAssetResolver,
    AssetIdentityVerifier,
    BundleAssetPolicy,
    ClosureState,
    CompatibilityStatus,
    EvidenceStatus,
    FailureCode,
    FileArtifactRequirement,
    GenerationFailure,
    ModelBundlePreloadVerifier,
    NetworkIsolation,
    ObservedFileIdentity,
    OfflineSchemaRegistry,
    PreloadPermission,
    RightsStatus,
    RuntimePreloadObservation,
    RuntimePreloadPolicy,
)
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.guide_pipeline import (
    ControlArtifactReference,
    ControlDataFormat,
    ControlInterpolation,
    ControlRole,
)


ROOT = Path(__file__).parents[1]
PROFILE = ROOT / "runtime-profiles" / "rvc-v2-f0"
DESCRIPTOR = PROFILE / "model-bundle-preload.json"
SCHEMA = ROOT / "schemas" / "model-bundle-preload.schema.json"
PACKAGE_MANIFEST = PROFILE / "package-artifact-manifest.json"


def _requirement(
    *,
    name: str = "checkpoint",
    filename: str = "models/checkpoint.pth",
    payload: bytes = b"static-test-asset",
    required: bool = True,
    approval: ApprovalStatus = ApprovalStatus.PENDING_USER_APPROVAL,
) -> FileArtifactRequirement:
    return FileArtifactRequirement(
        logical_name=name,
        filename=filename,
        source_url=f"https://example.invalid/{name}",
        publisher="test publisher",
        role="static test asset",
        license="test-only fixture",
        required=required,
        expected_size=len(payload),
        expected_sha256=sha256(payload).hexdigest().upper(),
        provenance_status=EvidenceStatus.CONFIRMED,
        approval_status=approval,
    )


def _policy(
    requirement: FileArtifactRequirement,
    *,
    rights: RightsStatus = RightsStatus.SUFFICIENT_PERSONAL_LOCAL,
    compatibility: CompatibilityStatus = CompatibilityStatus.CONFIRMED,
    optional: bool = False,
) -> BundleAssetPolicy:
    return BundleAssetPolicy(requirement, rights, compatibility, optional)


def _runtime_policy() -> RuntimePreloadPolicy:
    return RuntimePreloadPolicy(
        runtime_profile_id="rvc_upstream_81eed5e_win_py312_cu128",
        python_version="3.12.10",
        torch_version="2.7.1+cu128",
        torchaudio_version="2.7.1+cu128",
        rvc_commit="81eed5e8f68b6bed1789f682fe78cdd324495afc",
        dependency_lock_sha256="3" * 64,
        requested_device="cuda:0",
        gpu_name="NVIDIA GeForce RTX 5060 Ti",
        network_isolation=NetworkIsolation.PARTIAL,
    )


def _runtime_observation() -> RuntimePreloadObservation:
    policy = _runtime_policy()
    return RuntimePreloadObservation(
        runtime_profile_id=policy.runtime_profile_id,
        python_version=policy.python_version,
        torch_version=policy.torch_version,
        torchaudio_version=policy.torchaudio_version,
        rvc_commit=policy.rvc_commit,
        dependency_lock_sha256=policy.dependency_lock_sha256,
        requested_device=policy.requested_device,
        actual_device="cuda:0",
        gpu_name=policy.gpu_name,
        network_isolation=policy.network_isolation,
        network_attempted=False,
        auto_download_observed=False,
    )


class Phase2A7DescriptorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.value = json.loads(DESCRIPTOR.read_text(encoding="utf-8"))
        cls.schema = json.loads(SCHEMA.read_text(encoding="utf-8"))

    def test_checkpoint_static_identity_matches_official_zip_observation(self) -> None:
        identity = self.value["checkpoint_identity"]
        self.assertEqual(identity["publisher_filename"], "01 つくよみちゃん公式RVCモデル 通常1.pth")
        self.assertEqual(identity["zip_size"], 255_700_053)
        self.assertEqual(identity["zip_sha256"], "1207590E7BAC95BBBDEECED54714933390D73F0F7795A8F97FA1BE60E542F201")
        self.assertEqual(identity["archive_member_size"], 55_237_177)
        self.assertEqual(identity["archive_member_sha256"], "CD4996435D0E9C9F93858A13D9DDF5442A011388478DAAB1F732E0AC2B2C4020")
        self.assertEqual(identity["quarantine_policy"], "external_archive_only_no_runtime_embedding")

    def test_checkpoint_unknowns_are_not_promoted_to_confirmed(self) -> None:
        metadata = self.value["metadata"]
        self.assertEqual(metadata["if_f0"]["status"], "unknown")
        self.assertEqual(metadata["sample_rate"]["status"], "unknown")
        self.assertEqual(metadata["exact_architecture"]["status"], "unknown")
        self.assertEqual(metadata["architecture_family"]["status"], "derived")
        self.assertEqual(metadata["feature_dimension"]["status"], "derived")

    def test_index_is_optional_only_for_explicit_zero_rate_profile(self) -> None:
        profile = self.value["index_profile"]
        self.assertFalse(profile["index_present"])
        self.assertEqual(profile["index_rate"], 0)
        self.assertFalse(profile["auto_discovery"])
        self.assertFalse(profile["index_required_for_current_profile"])
        index = next(item for item in self.value["assets"] if item["logical_name"] == "retrieval_index")
        self.assertFalse(index["required"])
        self.assertTrue(index["optional_enhancement"])

    def test_required_content_encoder_is_absent_and_open(self) -> None:
        encoder = [item for item in self.value["assets"] if item["logical_name"].startswith("content_encoder_")]
        self.assertEqual(len(encoder), 3)
        self.assertTrue(all(item["required"] for item in encoder))
        self.assertTrue(all(item["local_state"] == "absent" for item in encoder))
        self.assertEqual(self.value["closure"]["content_encoder"], "open")
        weights = next(item for item in encoder if item["logical_name"] == "content_encoder_weights")
        self.assertEqual(weights["rights_status"], "unknown")

    def test_pm_is_closed_runtime_dependency_but_rmvpe_is_optional(self) -> None:
        packages = json.loads(PACKAGE_MANIFEST.read_text(encoding="utf-8"))["artifacts"]
        pm = next(item for item in packages if item["distribution"] == "praat-parselmouth")
        self.assertEqual(pm["version"], "0.4.7")
        self.assertEqual(pm["sha256"], "7CFD6941A4E8DD1D8398260F1269A831B84E9F230B03C569993E144A20704F99")
        f0 = self.value["f0_control_profile"]
        self.assertTrue(f0["pm_package_present"])
        self.assertFalse(f0["rmvpe_required"])
        self.assertFalse(f0["rmvpe_present"])
        self.assertEqual(f0["closure"], "open")

    def test_lead_assets_are_optional_open_and_not_default(self) -> None:
        lead = self.value["lead_extraction"]
        self.assertFalse(lead["required_for_base_rvc_bundle"])
        self.assertIsNone(lead["selected_default"])
        self.assertFalse(lead["assets_downloaded"])
        self.assertEqual(lead["closure"], "open_optional")

    def test_final_gate_remains_false_denied(self) -> None:
        self.assertEqual(self.value["closure"]["model_bundle"], "open")
        self.assertTrue(self.value["closure"]["blockers"])
        self.assertEqual(self.value["approval"], {
            "checkpoint_loading_permitted": False,
            "production_approved": False,
            "load_authority": "DENIED",
            "only_user_authorization_remains": False,
        })
        self.assertTrue(all(value is False for value in self.value["prohibited_actions"].values()))

    def test_descriptor_and_schema_have_identical_top_level_contract(self) -> None:
        self.assertEqual(set(self.value), set(self.schema["required"]))
        self.assertEqual(set(self.value), set(self.schema["properties"]))
        approval = self.schema["properties"]["approval"]["properties"]
        self.assertFalse(approval["checkpoint_loading_permitted"]["const"])
        self.assertFalse(approval["production_approved"]["const"])
        self.assertEqual(approval["load_authority"]["const"], "DENIED")

    def test_schema_references_are_closed_without_network_resolution(self) -> None:
        registry = OfflineSchemaRegistry((self.schema,))
        registry.verify_reference_closure()
        self.assertEqual(registry.schema_ids, (self.schema["$id"],))

    def test_committed_descriptor_has_no_local_absolute_path(self) -> None:
        source = DESCRIPTOR.read_text(encoding="utf-8")
        self.assertNotIn("C:" + "\\Users\\", source)
        self.assertNotIn("C:" + "/Users/", source)
        for item in self.value["assets"]:
            relative = item["approved_relative_path"]
            if relative is not None:
                self.assertFalse(Path(relative).is_absolute())
                self.assertNotIn("..", Path(relative).parts)


class Phase2A7PathPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _materialize(self, requirement: FileArtifactRequirement, payload: bytes = b"static-test-asset") -> None:
        path = self.root / requirement.filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    def test_declaration_rejects_absolute_and_traversal_model_paths(self) -> None:
        for path in ("../checkpoint.pth", "C:/models/checkpoint.pth", "/models/checkpoint.pth"):
            with self.subTest(path=path), self.assertRaises(GenerationFailure):
                _requirement(filename=path)

    def test_resolver_accepts_only_declared_logical_asset_names(self) -> None:
        requirement = _requirement()
        resolver = ApprovedAssetResolver("bundle_test", self.root, (_policy(requirement),))
        with self.assertRaises(GenerationFailure) as raised:
            resolver.inspect("arbitrary_model")
        self.assertEqual(raised.exception.code, FailureCode.ASSET_MISSING)
        self.assertEqual(tuple(inspect.signature(resolver.resolve_for_load).parameters), ("logical_name",))

    def test_denied_or_pending_asset_path_is_never_released_for_loading(self) -> None:
        for approval in (ApprovalStatus.DENIED, ApprovalStatus.PENDING_USER_APPROVAL):
            requirement = _requirement(approval=approval)
            self._materialize(requirement)
            resolver = ApprovedAssetResolver("bundle_test", self.root, (_policy(requirement),))
            with self.subTest(approval=approval), self.assertRaises(GenerationFailure) as raised:
                resolver.resolve_for_load("checkpoint")
            self.assertEqual(raised.exception.code, FailureCode.BUNDLE_NOT_APPROVED)

    def test_explicitly_approved_synthetic_asset_resolves_after_identity_check(self) -> None:
        requirement = _requirement(approval=ApprovalStatus.APPROVED)
        self._materialize(requirement)
        resolver = ApprovedAssetResolver("bundle_test", self.root, (_policy(requirement),))
        resolved = resolver.resolve_for_load("checkpoint")
        self.assertEqual(resolved, (self.root / requirement.filename).resolve())

    def test_approval_alone_cannot_release_asset_with_open_rights(self) -> None:
        requirement = _requirement(approval=ApprovalStatus.APPROVED)
        self._materialize(requirement)
        resolver = ApprovedAssetResolver(
            "bundle_test",
            self.root,
            (_policy(requirement, rights=RightsStatus.UNKNOWN),),
        )
        with self.assertRaises(GenerationFailure) as raised:
            resolver.resolve_for_load("checkpoint")
        self.assertEqual(raised.exception.code, FailureCode.BUNDLE_NOT_APPROVED)

    def test_hash_mismatch_uses_asset_identity_mismatch_code(self) -> None:
        requirement = _requirement()
        wrong = b"wrong-static-test-asset"
        self._materialize(requirement, wrong)
        observation = ObservedFileIdentity.inspect("checkpoint", self.root, requirement.filename)
        with self.assertRaises(GenerationFailure) as raised:
            AssetIdentityVerifier.verify(requirement, observation)
        self.assertEqual(raised.exception.code, FailureCode.ASSET_IDENTITY_MISMATCH)

    def test_hardlink_indirection_is_rejected(self) -> None:
        requirement = _requirement()
        self._materialize(requirement)
        second = self.root / "models/linked.pth"
        try:
            second.hardlink_to(self.root / requirement.filename)
        except OSError as exc:
            self.skipTest(f"hardlinks unavailable: {exc}")
        with self.assertRaises(GenerationFailure) as raised:
            ObservedFileIdentity.inspect("checkpoint", self.root, requirement.filename)
        self.assertEqual(raised.exception.code, FailureCode.VERIFY_FAILED)


class Phase2A7PreloadVerifierTests(unittest.TestCase):
    def test_exact_runtime_observation_passes_with_partial_network_label(self) -> None:
        ModelBundlePreloadVerifier.verify_runtime(_runtime_policy(), _runtime_observation())

    def test_runtime_or_dependency_mismatch_fails_closed(self) -> None:
        for field, value in (("python_version", "3.12.9"), ("dependency_lock_sha256", "4" * 64)):
            observation = replace(_runtime_observation(), **{field: value})
            with self.subTest(field=field), self.assertRaises(GenerationFailure) as raised:
                ModelBundlePreloadVerifier.verify_runtime(_runtime_policy(), observation)
            self.assertEqual(raised.exception.code, FailureCode.RUNTIME_NOT_READY)

    def test_device_fallback_is_rejected(self) -> None:
        observation = replace(_runtime_observation(), actual_device="cpu")
        with self.assertRaises(GenerationFailure) as raised:
            ModelBundlePreloadVerifier.verify_runtime(_runtime_policy(), observation)
        self.assertEqual(raised.exception.code, FailureCode.DEVICE_UNAVAILABLE)

    def test_network_or_auto_download_observation_is_rejected(self) -> None:
        for field in ("network_attempted", "auto_download_observed"):
            observation = replace(_runtime_observation(), **{field: True})
            with self.subTest(field=field), self.assertRaises(GenerationFailure) as raised:
                ModelBundlePreloadVerifier.verify_runtime(_runtime_policy(), observation)
            self.assertEqual(raised.exception.code, FailureCode.RUNTIME_NOT_READY)

    def test_missing_required_denied_and_unknown_rights_block_bundle(self) -> None:
        denied = _requirement(approval=ApprovalStatus.DENIED)
        policy = _policy(denied, rights=RightsStatus.UNKNOWN, compatibility=CompatibilityStatus.UNKNOWN)
        report = ModelBundlePreloadVerifier.evaluate(
            (policy,),
            {},
            checkpoint_metadata_complete=False,
            external_f0_consumption_supported=False,
            control_artifact_contract_closed=True,
        )
        self.assertEqual(report.closure_state, ClosureState.OPEN)
        self.assertEqual(report.checkpoint_loading_permitted, PreloadPermission.FALSE)
        self.assertIn("required_asset_missing:checkpoint", report.blockers)
        self.assertIn("required_asset_rights_open:checkpoint", report.blockers)
        self.assertIn("required_asset_compatibility_open:checkpoint", report.blockers)
        self.assertIn("required_asset_approval_denied:checkpoint", report.blockers)

    def test_optional_asset_missing_does_not_block_technical_closure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            required = _requirement()
            path = root / required.filename
            path.parent.mkdir(parents=True)
            path.write_bytes(b"static-test-asset")
            verified = AssetIdentityVerifier.verify(
                required,
                ObservedFileIdentity.inspect(required.logical_name, root, required.filename),
            )
            optional = _requirement(
                name="retrieval_index",
                filename="index/optional.index",
                required=False,
                approval=ApprovalStatus.DENIED,
            )
            report = ModelBundlePreloadVerifier.evaluate(
                (_policy(required), _policy(optional, rights=RightsStatus.UNKNOWN, optional=True)),
                {required.logical_name: verified},
                checkpoint_metadata_complete=True,
                external_f0_consumption_supported=True,
                control_artifact_contract_closed=True,
            )
        self.assertEqual(report.closure_state, ClosureState.CLOSED)
        self.assertEqual(report.checkpoint_loading_permitted, PreloadPermission.PENDING_USER_APPROVAL)
        self.assertFalse(report.production_approved)
        self.assertEqual(report.load_authority, "denied")

    def test_undeclared_observed_asset_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            required = _requirement()
            path = root / required.filename
            path.parent.mkdir(parents=True)
            path.write_bytes(b"static-test-asset")
            verified = AssetIdentityVerifier.verify(
                required,
                ObservedFileIdentity.inspect(required.logical_name, root, required.filename),
            )
            with self.assertRaises(GenerationFailure) as raised:
                ModelBundlePreloadVerifier.evaluate(
                    (),
                    {required.logical_name: verified},
                    checkpoint_metadata_complete=True,
                    external_f0_consumption_supported=True,
                    control_artifact_contract_closed=True,
                )
        self.assertEqual(raised.exception.code, FailureCode.ASSET_IDENTITY_MISMATCH)

    def test_preload_source_has_no_loader_network_process_or_inference_code(self) -> None:
        source = (ROOT / "src/vocal_repairer/generation/bundle_preload.py").read_text(encoding="utf-8").lower()
        for forbidden in (
            "import torch",
            "torch.load(",
            "torch.jit.load(",
            "safetensors",
            "onnxruntime",
            "inferencesession(",
            "import requests",
            "import urllib",
            "import subprocess",
            "urlretrieve(",
            ".from_pretrained(",
        ):
            self.assertNotIn(forbidden, source)

    def test_f0_frame_mapping_is_sample_exact_and_clipped_to_render_span(self) -> None:
        reference = ControlArtifactReference(
            artifact_id="control_f0_phase2a7",
            sha256_digest="A" * 64,
            source_audio_sha256="B" * 64,
            role=ControlRole.ORIGINAL_F0,
            data_format=ControlDataFormat.F32_LE_HZ_ZERO_UNVOICED,
            interpolation=ControlInterpolation.LINEAR,
            covered_span=SampleSpan(1_000, 5_000),
            frame_origin_sample=1_000,
            frame_count=10,
            hop_length_samples=400,
            window_length_samples=1_024,
            byte_size=40,
        )
        self.assertEqual(reference.frame_index_for_sample(1_000), 0)
        self.assertEqual(reference.frame_index_for_sample(1_399), 0)
        self.assertEqual(reference.frame_index_for_sample(1_400), 1)
        self.assertEqual(reference.frame_index_for_sample(4_999), 9)
        for outside in (999, 5_000):
            with self.subTest(outside=outside), self.assertRaises(ValidationError):
                reference.frame_index_for_sample(outside)


if __name__ == "__main__":
    unittest.main()
