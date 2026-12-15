from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from vocal_repairer.generation import (
    ApprovalStatus,
    AssetIdentityVerifier,
    ClosureState,
    CudaRuntimeEvidence,
    DependencyLockManifest,
    EvidenceStatus,
    FailureCode,
    FileArtifactRequirement,
    GenerationFailure,
    GpuHardwareEvidence,
    ObservedFileIdentity,
    OfflineSchemaRegistry,
    PackageArtifactIdentity,
    RuntimeSourceIdentity,
    StrictCudaVerifier,
    evaluate_closure,
)


ROOT = Path(__file__).parents[1]
RUNTIME_MANIFEST = ROOT / "runtime-profiles/rvc-v2-f0/runtime-artifact-manifest.json"
BUNDLE_MANIFEST = ROOT / "runtime-profiles/rvc-v2-f0/model-bundle-closure.json"


def _source() -> RuntimeSourceIdentity:
    return RuntimeSourceIdentity(
        repository_url="https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI",
        commit="81eed5e8f68b6bed1789f682fe78cdd324495afc",
        tree_sha1="5b92bba40b9f1ece6c5565d3de61e59a00797129",
        source_archive_url="https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/archive/81eed5e8f68b6bed1789f682fe78cdd324495afc.zip",
        source_archive_sha256="C" * 64,
        source_archive_size=821_646,
        entrypoint="infer/cli.py",
        entrypoint_sha256="D" * 64,
        config_sha256="E" * 64,
        requirements_sha256="F" * 64,
        release_tag=None,
    )


def _requirement(payload: bytes, *, approved: bool = True) -> FileArtifactRequirement:
    return FileArtifactRequirement(
        logical_name="runtime_asset",
        filename="assets/runtime.bin",
        source_url="https://example.invalid/runtime.bin",
        publisher="test publisher",
        role="test runtime asset",
        license="MIT",
        required=True,
        expected_size=len(payload),
        expected_sha256=sha256(payload).hexdigest().upper(),
        provenance_status=EvidenceStatus.CONFIRMED,
        approval_status=ApprovalStatus.APPROVED if approved else ApprovalStatus.DENIED,
    )


def _lock(*, closed: bool) -> DependencyLockManifest:
    package = PackageArtifactIdentity(
        package="example",
        version="1.2.3",
        filename="example-1.2.3-py3-none-any.whl",
        sha256_digest="A" * 64,
        source_url="https://files.pythonhosted.org/example.whl",
        direct=True,
    )
    return DependencyLockManifest(
        lock_id="rvc_test_lock",
        target_python="3.12.10",
        target_platform="win_amd64",
        source_requirements_sha256="B" * 64,
        resolver="uv",
        packages=(package,),
        transitive_resolution_complete=closed,
        native_dll_inventory_complete=closed,
    )


class Phase2A5QualificationTests(unittest.TestCase):
    def test_filesystem_identity_is_observed_under_an_approved_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "assets/runtime.bin"
            path.parent.mkdir()
            payload = b"static runtime bytes"
            path.write_bytes(payload)
            observation = ObservedFileIdentity.inspect("runtime_asset", root, "assets/runtime.bin")
            verified = AssetIdentityVerifier.verify(_requirement(payload), observation)
            self.assertEqual(verified.observation.sha256_digest, sha256(payload).hexdigest().upper())
            self.assertFalse(verified.observation.reparse_point)

    def test_asset_mismatch_and_escape_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "assets/runtime.bin"
            path.parent.mkdir()
            path.write_bytes(b"observed")
            observation = ObservedFileIdentity.inspect("runtime_asset", root, "assets/runtime.bin")
            with self.assertRaises(GenerationFailure) as mismatch:
                AssetIdentityVerifier.verify(_requirement(b"declared"), observation)
            self.assertEqual(mismatch.exception.code, FailureCode.ASSET_IDENTITY_MISMATCH)
            with self.assertRaises(GenerationFailure):
                ObservedFileIdentity.inspect("runtime_asset", root, "../runtime.bin")

    def test_unconfirmed_or_unapproved_asset_cannot_close(self) -> None:
        payload = b"asset"
        with self.assertRaises(GenerationFailure):
            replace(_requirement(payload), expected_sha256=None)
        denied = _requirement(payload, approved=False)
        self.assertEqual(denied.approval_status, ApprovalStatus.DENIED)

    def test_dependency_lock_distinguishes_range_input_from_closed_lock(self) -> None:
        self.assertEqual(_lock(closed=False).closure_state, ClosureState.OPEN)
        self.assertEqual(_lock(closed=True).closure_state, ClosureState.CLOSED)
        self.assertRegex(_lock(closed=True).sha256(), r"^[0-9A-F]{64}$")

    def test_gpu_hardware_parser_and_strict_verifier(self) -> None:
        evidence = GpuHardwareEvidence.parse_nvidia_smi_csv(
            "0, NVIDIA GeForce RTX 5060 Ti, 16311, GPU-redacted, 595.97, 12.0"
        )
        verifier = StrictCudaVerifier(expected_name="NVIDIA GeForce RTX 5060 Ti")
        verifier.verify_hardware("cuda:0", evidence)
        with self.assertRaises(GenerationFailure) as blocked:
            verifier.verify_hardware("cuda:1", evidence)
        self.assertEqual(blocked.exception.code, FailureCode.DEVICE_UNAVAILABLE)

    def test_runtime_cuda_evidence_must_match_executable_and_versions(self) -> None:
        hardware = GpuHardwareEvidence(0, "NVIDIA GeForce RTX 5060 Ti", 16_311, "595.97", "12.0")
        runtime = CudaRuntimeEvidence(
            requested_device="cuda:0",
            runtime_executable_sha256="A" * 64,
            torch_version="2.7.1+cu128",
            torch_cuda_version="12.8",
            cuda_available=True,
            observed_device_name=hardware.name,
            observed_memory_mib=16_311,
            probe_exit_code=0,
        )
        verifier = StrictCudaVerifier(expected_name=hardware.name)
        verifier.verify_runtime(
            "cuda:0",
            hardware,
            runtime,
            executable_sha256="A" * 64,
            torch_version="2.7.1+cu128",
            torch_cuda_version="12.8",
        )
        with self.assertRaises(GenerationFailure):
            verifier.verify_runtime(
                "cuda:0", hardware, replace(runtime, cuda_available=False),
                executable_sha256="A" * 64,
                torch_version="2.7.1+cu128",
                torch_cuda_version="12.8",
            )

    def test_bundle_closure_stays_open_for_missing_runtime_probe_and_external_f0(self) -> None:
        report = evaluate_closure(
            source=_source(),
            dependency_lock=_lock(closed=False),
            required_assets=(_requirement(b"asset"),),
            verified_assets=(),
            hardware_evidence=GpuHardwareEvidence(
                0, "NVIDIA GeForce RTX 5060 Ti", 16_311, "595.97", "12.0"
            ),
            runtime_cuda_evidence=None,
            checkpoint_metadata_complete=False,
            rights_complete=False,
            external_f0_path_supported=False,
        )
        self.assertEqual(report.closure_state, ClosureState.OPEN)
        self.assertIn("isolated_runtime_cuda_probe_missing", report.blockers)
        self.assertIn("external_f0_path_not_supported_by_cli", report.blockers)
        self.assertFalse(report.checkpoint_loading_permitted)

    def test_missing_ffmpeg_content_encoder_and_f0_assets_are_named_blockers(self) -> None:
        requirements = tuple(
            FileArtifactRequirement(
                logical_name=name,
                filename=f"assets/{name}.bin",
                source_url=f"https://example.invalid/{name}.bin",
                publisher="qualification fixture",
                role=name,
                license="test-only",
                required=True,
                expected_size=1,
                expected_sha256=digest * 64,
                provenance_status=EvidenceStatus.CONFIRMED,
                approval_status=ApprovalStatus.APPROVED,
            )
            for name, digest in (
                ("ffmpeg", "1"),
                ("content_encoder", "2"),
                ("f0_backend", "3"),
            )
        )
        report = evaluate_closure(
            source=_source(),
            dependency_lock=_lock(closed=True),
            required_assets=requirements,
            verified_assets=(),
            hardware_evidence=GpuHardwareEvidence(0, "NVIDIA GeForce RTX 5060 Ti", 16_311, "595.97", "12.0"),
            runtime_cuda_evidence=None,
            checkpoint_metadata_complete=True,
            rights_complete=True,
            external_f0_path_supported=True,
        )
        self.assertIn("required_asset_unverified:ffmpeg", report.blockers)
        self.assertIn("required_asset_unverified:content_encoder", report.blockers)
        self.assertIn("required_asset_unverified:f0_backend", report.blockers)

    def test_offline_schema_registry_accepts_only_in_memory_refs(self) -> None:
        schemas = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((ROOT / "schemas").glob("*.schema.json"))
        ]
        registry = OfflineSchemaRegistry(schemas)
        registry.verify_reference_closure()
        self.assertGreaterEqual(len(registry.schema_ids), 10)
        blocked = {
            "$id": "https://vocal-repairer.local/schemas/blocked.schema.json",
            "$ref": "https://example.com/remote.schema.json",
        }
        with self.assertRaises(GenerationFailure) as caught:
            OfflineSchemaRegistry([blocked]).verify_reference_closure()
        self.assertEqual(caught.exception.code, FailureCode.VERIFY_FAILED)

    def test_checked_in_runtime_and_bundle_records_remain_denied(self) -> None:
        runtime = json.loads(RUNTIME_MANIFEST.read_text(encoding="utf-8"))
        bundle = json.loads(BUNDLE_MANIFEST.read_text(encoding="utf-8"))
        runtime_schema = json.loads(
            (ROOT / "schemas/runtime-artifact-manifest.schema.json").read_text(encoding="utf-8")
        )
        bundle_schema = json.loads(
            (ROOT / "schemas/model-bundle-closure.schema.json").read_text(encoding="utf-8")
        )
        self.assertEqual(set(runtime_schema["required"]), set(runtime))
        self.assertEqual(set(runtime_schema["properties"]), set(runtime))
        self.assertEqual(set(bundle_schema["required"]), set(bundle))
        self.assertEqual(set(bundle_schema["properties"]), set(bundle))
        self.assertEqual(runtime["source"]["commit"], "81eed5e8f68b6bed1789f682fe78cdd324495afc")
        self.assertEqual(runtime["source"]["tree_sha1"], "5b92bba40b9f1ece6c5565d3de61e59a00797129")
        self.assertIsNone(runtime["source"]["release_tag"])
        self.assertEqual(runtime["closure_status"], "open")
        self.assertEqual(bundle["closure_status"], "open")
        self.assertFalse(bundle["external_control_profile"]["raw_cli_support"])
        self.assertFalse(runtime["checkpoint_loading_permitted"])
        self.assertFalse(bundle["checkpoint_loading_permitted"])
        self.assertEqual(bundle["load_authority"], "denied")
        combined = RUNTIME_MANIFEST.read_text(encoding="utf-8") + BUNDLE_MANIFEST.read_text(encoding="utf-8")
        self.assertNotRegex(combined, r"[A-Za-z]:\\")

    def test_checkpoint_descriptor_keeps_unknown_metadata_and_exact_identity_separate(self) -> None:
        bundle = json.loads(BUNDLE_MANIFEST.read_text(encoding="utf-8"))
        checkpoint = next(item for item in bundle["assets"] if item["logical_name"] == "checkpoint")
        self.assertEqual(checkpoint["size"], 55_237_177)
        self.assertEqual(
            checkpoint["sha256"],
            "CD4996435D0E9C9F93858A13D9DDF5442A011388478DAAB1F732E0AC2B2C4020",
        )
        self.assertEqual(checkpoint["provenance_status"], "confirmed")
        self.assertEqual(checkpoint["approval_status"], "denied")
        self.assertEqual(bundle["metadata"]["if_f0"], {"status": "unknown", "value": None})
        self.assertEqual(bundle["metadata"]["sample_rate"], {"status": "unknown", "value": None})


if __name__ == "__main__":
    unittest.main()
