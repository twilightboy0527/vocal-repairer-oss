"""Experimental, opt-in Vevo2 FM-only bridge; not a production registration.

Uses the existing POC directory layout and the application's process controller,
request/result, ProjectStore, Candidate and Audition contracts. The legacy
profile accepts complete short phrases; explicit repair_render input uses the
frozen Repair's local render. No offset is inferred.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import threading

from .base import (
    AdapterDescriptor, AdapterProbe, AdapterResult, AdapterOutputPurpose,
    Capability, CapabilityStatus, CandidateRoute, TimeMap, TimeMapKnot,
    VoiceConversionAdapter, VoiceConversionRequest, adapter_descriptor_sha256,
    adapter_request_manifest_sha256, validate_candidate_handoff, MAX_ADAPTER_OUTPUT_BYTES,
)
from ..artifacts import ArtifactStore
from ..audio import PCM16Audio, decode_pcm16_wav, encode_pcm16_wav, slice_audio
from ..domain import RepairSpans, new_id, repair_revision_sha256, resolve_frozen_guide_render_span
from ..errors import AdapterUnavailableError, ValidationError
from ..generation.process_control import ManagedSubprocessController, _sanitized_environment
from ..project_store import ProjectStore
from ..quality import pcm_sha256


_FM = "ckpts/Vevo2/acoustic_modeling/fm_emilia101k_singnet7k_repa"
_ASSETS = (
    ".venv/Scripts/python.exe",
    "Amphion/models/svc/vevo2/infer_vevo2_fm.py",
    "Amphion/models/svc/vevo2/vevo2_utils.py",
    "Amphion/models/svc/vevosing/config/whisper_stats.pt",
    f"{_FM}/config.json", f"{_FM}/model.safetensors",
    "ckpts/Vevo2/vocoder/config.json", "ckpts/Vevo2/vocoder/model.safetensors",
    "ckpts/Vevo2/tokenizer/contentstyle_fvq16384_12.5hz/model.safetensors",
    "cache/whisper/medium.pt",
)
_PARAMETERS = {"shifted_src": False}

# The selected isolated FM runtime emits 24 kHz audio (vevo2_fm_worker.py).
# Its pinned mel/vocoder config uses a 480-sample hop, and FM/Coco groups four
# mel frames. This grid is an execution constraint for repair_render only.
_LOCAL_MODEL_RATE = 24_000
_LOCAL_MEL_HOP = 480
_LOCAL_FM_FRAME_GROUP = 4


def _validate_local_frame_compatibility(render_samples: int, project_rate: int) -> tuple[int, int]:
    """Require an exact Project-to-model duration and a complete local FM frame group."""
    if (type(render_samples) is not int or type(project_rate) is not int
            or render_samples <= 0 or project_rate <= 0):
        raise ValidationError("Local Vevo2 render length/rate must be positive integers; inference was not started")
    numerator = render_samples * _LOCAL_MODEL_RATE
    model_samples, rate_remainder = divmod(numerator, project_rate)
    mel_frames, hop_remainder = divmod(model_samples, _LOCAL_MEL_HOP)
    if rate_remainder or hop_remainder or mel_frames % _LOCAL_FM_FRAME_GROUP:
        model_count = str(model_samples) if not rate_remainder else f"{numerator}/{project_rate}"
        mel_count = str(mel_frames) if not (rate_remainder or hop_remainder) else "non-integral"
        raise ValidationError(
            "このRepairのrender長は現在のVevo2 frame gridと互換ではありません。"
            "推論は開始していません "
            f"(render={render_samples} samples at {project_rate} Hz, "
            f"model_samples={model_count}, mel_frames={mel_count}, "
            f"mel_hop={_LOCAL_MEL_HOP}, required_frame_group={_LOCAL_FM_FRAME_GROUP})"
        )
    return model_samples, mel_frames


def _hash_bytes(payload: bytes) -> str:
    return sha256(payload).hexdigest().upper()


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _vevo2_environment() -> dict[str, str]:
    environment = _sanitized_environment()
    # Windows parso (imported by IPython) requires its cache root at import time.
    # Keep this one-variable exception local to Vevo2, not other adapters.
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data or not Path(local_app_data).is_absolute():
        raise AdapterUnavailableError("Vevo2 worker requires an absolute LOCALAPPDATA")
    environment["LOCALAPPDATA"] = local_app_data
    return environment


def _place_on_target(
    natural: PCM16Audio, target: PCM16Audio, request: VoiceConversionRequest,
) -> tuple[PCM16Audio, dict]:
    """Bounded, sample-exact placement, not stretch or perceptual validation."""
    parameters = json.loads(request.parameters_json)
    offset = parameters["alignment_offset_samples"]
    render = request.spans.render_span
    count = render.length
    start = max(0, offset)
    end = min(count, offset + natural.frame_count)
    if start >= end:
        raise ValidationError("Aligned FM output does not overlap render_span")
    source_start, source_end = start - offset, end - offset
    retained = [(a, b) for a, b in ((0, start), (end, count)) if a < b]
    blend = request.spans.blend_span
    confirmed = parameters["target_preservation_confirmed"]
    # Outside blend, the Composer keeps TARGET regardless of the Candidate.
    # Inside blend, nonzero uncovered TARGET requires explicit caller review;
    # amplitude/onset metrics are not automatically promoted to safety gates.
    for a, b in retained:
        first = max(a, blend.start_sample - render.start_sample)
        last = min(b, blend.end_sample - render.start_sample)
        if first < last and any(target.samples[first:last]) and not confirmed:
            raise ValidationError("Uncovered nonzero TARGET requires explicit preservation confirmation")
    aligned = target.copy()
    aligned.samples[start:end] = natural.samples[source_start:source_end]
    excluded_start = source_start
    excluded_end = natural.frame_count - source_end
    return aligned, {
        "natural_output_length": natural.frame_count,
        "alignment_offset_samples": offset,
        "alignment_offset_ms": offset * 1000 / request.canonical_sample_rate,
        "aligned_output_length": aligned.frame_count,
        "target_render_span": render.to_dict(),
        "placed_natural_start_sample": render.start_sample + offset,
        "placed_natural_end_sample": render.start_sample + offset + natural.frame_count,
        "copied_natural_span": {"start_sample": source_start, "end_sample": source_end},
        "copied_project_span": {
            "start_sample": render.start_sample + start, "end_sample": render.start_sample + end,
        },
        "target_preserved_spans": [
            {"start_sample": render.start_sample + a, "end_sample": render.start_sample + b}
            for a, b in retained
        ],
        "target_preservation_confirmed": confirmed,
        "boundary_policy": "explicit_offset_then_render_intersection_with_target_retention",
        "excluded_natural_leading_samples": excluded_start,
        "excluded_natural_trailing_samples": excluded_end,
        "crop": bool(excluded_start or excluded_end),
        "crop_scope": "candidate_render_window_only_natural_file_preserved",
        "padding": False, "time_stretch": False, "alignment_resampling": False,
        "copied_fm_pcm_exact": True, "perceptual_alignment_validated": False,
        "locality_validated": False,
    }


class Vevo2FMOnlyAdapter(VoiceConversionAdapter):
    def __init__(
        self, runtime_root: Path, jobs_root: Path, *, guide_audio: bytes,
        target_audio: bytes, experimental_authorized: bool = False,
    ) -> None:
        self.runtime_root = runtime_root.resolve(strict=True)
        self.jobs_root = jobs_root.resolve()
        if self.jobs_root.is_relative_to(self.runtime_root):
            raise ValidationError("Job writes must stay outside the existing Vevo2 runtime")
        self.guide_audio = bytes(guide_audio)
        self.target_audio = bytes(target_audio)
        self.experimental_authorized = experimental_authorized is True
        self.worker = Path(__file__).with_name("vevo2_fm_worker.py").resolve()
        self.worker_hash = _hash_bytes(self.worker.read_bytes())
        self.asset_hashes = self._asset_hashes()
        # Identifies these selected POC files, not a qualified production bundle.
        self.runtime_hash = _hash_bytes(_json({
            "root": str(self.runtime_root), "assets": self.asset_hashes,
            "worker_sha256": self.worker_hash,
        }).encode("utf-8"))
        self._cancellations: dict[str, threading.Event] = {}

    def _asset_hashes(self) -> dict[str, str]:
        hashes = {}
        for relative in _ASSETS:
            path = (self.runtime_root / relative).resolve(strict=True)
            if not path.is_relative_to(self.runtime_root):
                raise ValidationError("Runtime asset escapes the isolated POC directory")
            with path.open("rb") as stream:
                hashes[relative] = file_digest(stream, "sha256").hexdigest().upper()
        return hashes

    def describe(self) -> AdapterDescriptor:
        return AdapterDescriptor(
            adapter_id="vevo2-fm-only-experimental", contract_version="1.0",
            engine_name="Vevo2 FM-only (isolated POC)", request_family="voice_conversion",
            runtime_manifest_sha256=self.runtime_hash,
            capabilities=(
                Capability("reference_audio", CapabilityStatus.CONDITIONAL,
                           "Explicitly authorized isolated experiment only"),
                Capability("phoneme_constraint", CapabilityStatus.UNSUPPORTED),
                Capability("external_f0", CapabilityStatus.UNSUPPORTED),
            ),
        )

    def probe(self) -> AdapterProbe:
        available = all((self.runtime_root / name).is_file() for name in _ASSETS)
        return AdapterProbe(
            available, None, None, self.runtime_hash, (),
            ("EXPERIMENTAL_ONLY", "CUDA_UNPROBED", "PRODUCTION_NOT_APPROVED",
             "PARTIAL_BLOCKED: OS network containment is not established"),
        )

    def validate(self, request: VoiceConversionRequest) -> tuple[str, ...]:
        if not self.experimental_authorized:
            raise AdapterUnavailableError("Explicit isolated-experiment authorization is required")
        descriptor = self.describe()
        if not isinstance(request, VoiceConversionRequest) or (
            request.adapter_id != descriptor.adapter_id
            or request.adapter_descriptor_sha256 != adapter_descriptor_sha256(descriptor)
            or request.runtime_manifest_sha256 != self.runtime_hash
            or request.route != CandidateRoute.GUIDE_TO_VOICE_CONVERSION
            or request.target_model_hash is not None
        ):
            raise ValidationError("Request does not match the experimental FM-only adapter")
        parameters = json.loads(request.parameters_json)
        aligned_keys = {"shifted_src", "alignment_offset_samples", "target_preservation_confirmed"}
        local_keys = {"shifted_src", "input_scope", "frozen_inputs"}
        local = parameters.get("input_scope") == "repair_render"
        if (set(parameters) not in ({"shifted_src"}, aligned_keys, local_keys)
                or parameters.get("shifted_src") is not False):
            raise ValidationError("Only literal shifted_src=False and explicit alignment parameters are accepted")
        if set(parameters) == local_keys and not local:
            raise ValidationError("Unknown FM input scope")
        if local:
            frozen = parameters.get("frozen_inputs")
            expected_fields = {"repair_id", "guide_artifact_id", "guide_blob_sha256",
                               "target_artifact_id", "target_blob_sha256",
                               "guide_pcm_sha256", "target_pcm_sha256"}
            if (set(parameters) != local_keys or not isinstance(frozen, dict)
                    or set(frozen) != expected_fields
                    or any(not isinstance(value, str) or not value for value in frozen.values())
                    or not re.fullmatch(r"repair_[0-9a-f]{32}", frozen["repair_id"])
                    or any(not re.fullmatch(r"artifact_[0-9a-f]{32}", frozen[field]) for field in (
                        "guide_artifact_id", "target_artifact_id"))
                    or any(not re.fullmatch(r"[0-9A-F]{64}", frozen[field]) for field in (
                        "guide_blob_sha256", "target_blob_sha256",
                        "guide_pcm_sha256", "target_pcm_sha256"))):
                raise ValidationError("Local FM inputs require frozen Repair and audio identities")
        if "alignment_offset_samples" in parameters:
            offset = parameters["alignment_offset_samples"]
            if (type(offset) is not int or abs(offset) >= request.spans.render_span.length
                    or type(parameters["target_preservation_confirmed"]) is not bool):
                raise ValidationError("Alignment needs a bounded integer sample offset and boolean confirmation")
        if request.resource_policy_json != "{}" or request.seed is None or not 0 <= request.seed < 2**32:
            raise ValidationError("Use an explicit 32-bit seed and the fixed POC resource policy")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", request.request_id):
            raise ValidationError("Unsafe request ID")
        render = request.spans.render_span
        if not local and (render.start_sample != 0 or render.end_sample != request.project_sample_count):
            raise ValidationError("Minimum FM profile supports a complete short phrase only")
        if render.length > 30 * request.canonical_sample_rate:
            raise ValidationError("Minimum FM profile is limited to 30 seconds")
        expected_map = TimeMap((TimeMapKnot(render.start_sample, 0),
                                TimeMapKnot(render.end_sample, render.length)))
        if request.content_time_map != expected_map:
            raise ValidationError("Identity render-span storage mapping is required")
        for role, payload, digest in (
            ("guide", self.guide_audio, request.content_source_artifact_hash),
            ("target", self.target_audio, request.reference_voice_artifact_hash),
        ):
            audio = decode_pcm16_wav(payload)
            if (_hash_bytes(payload) != digest or audio.channels != 1
                    or audio.sample_rate != request.canonical_sample_rate
                    or audio.frame_count != render.length or not any(audio.samples)):
                raise ValidationError(f"{role} must be frozen, non-silent canonical render audio")
            if local and pcm_sha256(audio) != frozen[f"{role}_pcm_sha256"]:
                raise ValidationError(f"{role} local PCM identity differs from the frozen request")
        if dict(request.input_artifact_hashes) != {
            "guide": _hash_bytes(self.guide_audio), "target": _hash_bytes(self.target_audio),
        } or dict(request.input_artifact_sample_counts) != {
            "guide": render.length, "target": render.length,
        }:
            raise ValidationError("Input bindings differ from the supplied GUIDE/TARGET")
        if dict(request.model_bundle_hashes) != self.asset_hashes:
            raise ValidationError("Request does not bind the existing POC assets")
        if local:
            _validate_local_frame_compatibility(render.length, request.canonical_sample_rate)
        return self.probe().diagnostics

    def output_path(self, request_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", request_id):
            raise ValidationError("Unsafe request ID")
        return self.jobs_root / request_id / "candidate.wav"

    def execute(self, request: VoiceConversionRequest) -> AdapterResult:
        warnings = self.validate(request)
        if self._asset_hashes() != self.asset_hashes or _hash_bytes(self.worker.read_bytes()) != self.worker_hash:
            raise ValidationError("Selected POC assets changed before execution")
        output = self.output_path(request.request_id)
        parameters = json.loads(request.parameters_json)
        apply_alignment = "alignment_offset_samples" in parameters
        natural_output = output.with_name("natural-output.wav") if apply_alignment else output
        output.parent.mkdir(parents=True, exist_ok=False)
        for name, payload in (("guide.wav", self.guide_audio), ("target.wav", self.target_audio)):
            with (output.parent / name).open("xb") as stream:
                stream.write(payload)
        with (output.parent / "request.json").open("x", encoding="utf-8") as stream:
            stream.write(_json(asdict(request)))
        cancellation = self._cancellations.setdefault(request.request_id, threading.Event())
        if cancellation.is_set():
            raise AdapterUnavailableError("FM-only request was cancelled before launch")
        command = (
            str(self.runtime_root / ".venv/Scripts/python.exe"), "-I", "-B", str(self.worker),
            "--runtime-root", str(self.runtime_root),
            "--guide", str(output.parent / "guide.wav"),
            "--target", str(output.parent / "target.wav"), "--output", str(natural_output),
            "--sample-rate", str(request.canonical_sample_rate), "--seed", str(request.seed),
        )
        process = ManagedSubprocessController().run(
            command, work_directory=output.parent, environment=_vevo2_environment(),
            timeout_seconds=request.timeout_seconds, cancellation=cancellation,
            redacted_paths=(self.runtime_root,),
        )
        with (output.parent / "process.json").open("x", encoding="utf-8") as stream:
            stream.write(_json(asdict(process)))
        if process.controller_failure is not None or process.exit_code != 0:
            raise AdapterUnavailableError(f"FM-only failed without retry; see {output.parent / 'process.json'}")
        if natural_output.stat().st_size > MAX_ADAPTER_OUTPUT_BYTES:
            raise ValidationError("FM output exceeds the existing Adapter WAV size limit")
        payload = natural_output.read_bytes()
        natural_hash = _hash_bytes(payload)
        audio = decode_pcm16_wav(payload)
        natural_count = audio.frame_count
        if audio.sample_rate != request.canonical_sample_rate or audio.channels != 1:
            raise ValidationError("FM natural output format does not match the Project")
        if not any(audio.samples) or any(sample in (-32768, 32767) for sample in audio.samples):
            raise ValidationError("FM natural output is silent or clips")
        alignment = None
        if apply_alignment:
            audio, alignment = _place_on_target(audio, decode_pcm16_wav(self.target_audio), request)
            payload = encode_pcm16_wav(audio)
        if (audio.frame_count != request.spans.render_span.length
                or audio.sample_rate != request.canonical_sample_rate or audio.channels != 1):
            raise ValidationError(
                f"FM output does not match the frozen Candidate length/format; retained {output}; "
                "no trimming, padding, stretching or Candidate publication performed"
            )
        if not any(audio.samples) or any(sample in (-32768, 32767) for sample in audio.samples):
            raise ValidationError("FM Candidate is silent or clips")
        if apply_alignment:
            with output.open("xb") as stream:
                stream.write(payload)
        result = AdapterResult(
            request_id=request.request_id, project_id=request.project_id,
            repair_revision_id=request.repair_revision_id,
            request_manifest_sha256=adapter_request_manifest_sha256(request),
            adapter_id=request.adapter_id, adapter_descriptor_sha256=request.adapter_descriptor_sha256,
            runtime_manifest_sha256=self.runtime_hash, output_artifact_hash=_hash_bytes(payload),
            output_purpose=AdapterOutputPurpose.DIRECT_CANDIDATE, route=request.route,
            time_map=request.content_time_map,
            provenance_json=_json({
                "experimental": True, "production_approved": False,
                "checkpoint_loading_permitted": True, "ar_loaded": False,
                "official_entry": "models.svc.vevo2.infer_vevo2_fm.vevo2_fm",
                "inference_calls": 1, "asset_hashes": self.asset_hashes,
                "standalone_full_resynthesis": (
                    parameters.get("input_scope") != "repair_render" and not apply_alignment),
                "target_reinsertion": bool(alignment and alignment["target_preserved_spans"]),
                "natural_output_path": str(natural_output), "natural_output_sha256": natural_hash,
                "natural_output_length": natural_count, "alignment": alignment,
                "resampling": f"24000->{request.canonical_sample_rate}; scipy.resample_poly",
                **({"input_scope": "repair_render"}
                   if parameters.get("input_scope") == "repair_render" else {}),
                "output_format": "mono PCM16", "post_generation_gain_db": 0, "time_stretch": False,
                "trim_or_pad": bool(alignment and alignment["crop"]),
                "network_containment": "PARTIAL_BLOCKED",
            }),
            effective_parameters_json=_json({**parameters, "flow_matching_steps": 32}),
            effective_seed=request.seed, warnings=warnings,
        )
        validate_candidate_handoff(request, result, payload)
        with (output.parent / "result.json").open("x", encoding="utf-8") as stream:
            stream.write(_json(asdict(result)))
        return result

    def cancel(self, request_id: str) -> None:
        self.output_path(request_id)
        self._cancellations.setdefault(request_id, threading.Event()).set()

    def cleanup(self, request_id: str) -> None:
        # Deliberately retain successful and failed job artifacts for audition/audit.
        self.output_path(request_id)


def generate_vevo2_fm_candidate(
    store: ProjectStore, project_id: str, repair_id: str, *, runtime_root: Path,
    jobs_root: Path, guide_audio: bytes, target_audio: bytes,
    experimental_authorized: bool = False, guide_alignment_confirmed: bool = False,
    seed: int = 20260905, alignment_offset_samples: int | None = None,
    target_preservation_confirmed: bool = False,
    input_scope: str = "full_project",
    expected_repair_revision_sha256: str | None = None,
) -> str:
    """Generate exactly one unadopted Candidate for an existing Repair.

    GUIDE/TARGET must match the Repair's selected canonical Guide and Current Cover.
    Alignment confirmation covers the intended output placement, including any
    explicit offset; identity input storage mapping does not prove acoustic timing.
    TARGET retention confirmation is a caller review, not automatic quality approval.
    This does not register/approve a production adapter or create/switch NO_OP.
    """
    if experimental_authorized is not True or guide_alignment_confirmed is not True:
        raise ValidationError("Explicit experiment authorization and Guide alignment confirmation required")
    if type(target_preservation_confirmed) is not bool:
        raise ValidationError("TARGET preservation confirmation must be boolean")
    if alignment_offset_samples is None and target_preservation_confirmed:
        raise ValidationError("TARGET preservation requires an explicit alignment offset")
    project = store.get_project(project_id)
    repair = next((r for r in project["repairs"] if r["repair_id"] == repair_id), None)
    if repair is None or repair.get("status") == "stale_base" or repair["strategy"] != "voice_conversion":
        raise ValidationError("A current voice-conversion Repair is required")
    guide_id = repair["guide_source"].get("resolved_audio_artifact_id")
    base_id = repair["base_current_cover_artifact_id"]
    if input_scope not in ("full_project", "repair_render"):
        raise ValidationError("Unknown FM input scope")
    if input_scope == "repair_render" and (
        expected_repair_revision_sha256 is None
        or repair_revision_sha256(repair) != expected_repair_revision_sha256
    ):
        raise ValidationError("Local FM Repair changed before the isolated attempt")
    if (guide_id not in project["artifacts"] or base_id not in project["artifacts"]
            or project["tracks"]["current_cover"]["canonical_artifact_id"] != base_id
            or repair["base_current_cover_sha256"] != project["artifacts"][base_id]["blob_sha256"]):
        raise ValidationError("GUIDE/TARGET do not match the Repair's selected artifacts")
    render = RepairSpans.from_dict(repair["spans"]).render_span
    if input_scope == "repair_render":
        if alignment_offset_samples is not None:
            raise ValidationError("Local FM generation requires exact render-length natural output")
        artifact_store = ArtifactStore(store.projects_root / project_id)
        guide_full = artifact_store.read_audio(project["artifacts"][guide_id])
        target_full = artifact_store.read_audio(project["artifacts"][base_id])
        if (guide_full.sample_rate != project["canonical_sample_rate"]
                or target_full.sample_rate != project["canonical_sample_rate"]
                or guide_full.channels != 1 or target_full.channels != 1
                or target_full.frame_count != project["timeline"]["end_sample"]
                or render.end_sample > target_full.frame_count):
            raise ValidationError("Frozen GUIDE/TARGET cannot supply the canonical local render")
        guide_span = resolve_frozen_guide_render_span(repair, guide_full.frame_count)
        guide_local = slice_audio(guide_full, guide_span)
        target_local = slice_audio(target_full, render)
        if (encode_pcm16_wav(guide_local) != guide_audio
                or encode_pcm16_wav(target_local) != target_audio):
            raise ValidationError("Local FM input differs from the frozen full audio slice")
        _validate_local_frame_compatibility(render.length, project["canonical_sample_rate"])
    elif (project["artifacts"][guide_id]["blob_sha256"] != _hash_bytes(guide_audio)
          or repair["base_current_cover_sha256"] != _hash_bytes(target_audio)):
        raise ValidationError("GUIDE/TARGET do not match the Repair's selected artifacts")
    adapter = Vevo2FMOnlyAdapter(
        runtime_root, jobs_root, guide_audio=guide_audio, target_audio=target_audio,
        experimental_authorized=experimental_authorized,
    )
    count = project["timeline"]["end_sample"]
    parameters = dict(_PARAMETERS)
    if input_scope == "repair_render":
        parameters.update(input_scope="repair_render", frozen_inputs={
            "repair_id": repair_id,
            "guide_artifact_id": guide_id,
            "guide_blob_sha256": project["artifacts"][guide_id]["blob_sha256"],
            "target_artifact_id": base_id,
            "target_blob_sha256": project["artifacts"][base_id]["blob_sha256"],
            "guide_pcm_sha256": pcm_sha256(guide_local),
            "target_pcm_sha256": pcm_sha256(target_local),
        })
    if alignment_offset_samples is not None:
        parameters.update(alignment_offset_samples=alignment_offset_samples,
                          target_preservation_confirmed=target_preservation_confirmed)
    request = VoiceConversionRequest(
        request_id=new_id("vevo2_fm"), project_id=project_id,
        repair_revision_id=repair_revision_sha256(repair),
        canonical_sample_rate=project["canonical_sample_rate"], project_sample_count=count,
        spans=RepairSpans.from_dict(repair["spans"]),
        input_artifact_hashes=(("guide", _hash_bytes(guide_audio)), ("target", _hash_bytes(target_audio))),
        input_artifact_sample_counts=(("guide", render.length), ("target", render.length)),
        model_bundle_hashes=tuple(adapter.asset_hashes.items()),
        runtime_manifest_sha256=adapter.runtime_hash, adapter_id=adapter.describe().adapter_id,
        adapter_descriptor_sha256=adapter_descriptor_sha256(adapter.describe()),
        parameters_json=_json(parameters), timeout_seconds=120, seed=seed,
        content_source_artifact_hash=_hash_bytes(guide_audio),
        reference_voice_artifact_hash=_hash_bytes(target_audio),
        content_time_map=TimeMap((TimeMapKnot(render.start_sample, 0),
                                  TimeMapKnot(render.end_sample, render.length))),
    )
    result = adapter.execute(request)
    verified = validate_candidate_handoff(request, result, adapter.output_path(request.request_id).read_bytes())
    # Reuse the host's atomic, revision-bound publisher, without fabricating the
    # checkpoint-free GenerationJobRepository evidence required by the fake sink.
    return store.publish_verified_adapter_candidate(
        request, result, verified, repair_id=repair_id, guide_source_artifact_id=guide_id,
        producer={
            "kind": "adapter_generated", "job_id": request.request_id,
            "adapter_id": request.adapter_id, "output_sha256": verified.audio.sha256,
            "request_manifest_sha256": result.request_manifest_sha256,
            "runtime_manifest_sha256": adapter.runtime_hash,
            "parameters": json.loads(result.effective_parameters_json),
            **({"input_scope": "repair_render", "input_bindings": {
                "frozen_full": parameters.get("frozen_inputs"),
                "local_wav_sha256": {"guide": _hash_bytes(guide_audio),
                                     "target": _hash_bytes(target_audio)},
                "local_sample_count": render.length,
                "spans": request.spans.to_dict(),
            }} if input_scope == "repair_render" else {}),
            "seed": result.effective_seed, **json.loads(result.provenance_json),
        },
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--repair-id", required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--jobs-root", type=Path, required=True)
    parser.add_argument("--guide", type=Path, required=True, help="Selected canonical mono PCM16 Guide WAV")
    parser.add_argument("--target", type=Path, required=True, help="Selected canonical Current Cover WAV")
    parser.add_argument("--allow-isolated-experiment", action="store_true")
    parser.add_argument("--confirm-guide-alignment", action="store_true")
    parser.add_argument("--alignment-offset-samples", type=int,
                        help="Reviewed signed offset at the Project rate; positive places FM later; no default")
    parser.add_argument("--confirm-target-preservation", action="store_true",
                        help="Explicitly authorize retaining uncovered TARGET after reviewing the frozen case")
    args = parser.parse_args(argv)
    candidate_id = generate_vevo2_fm_candidate(
        ProjectStore(args.data_dir), args.project_id, args.repair_id,
        runtime_root=args.runtime_root, jobs_root=args.jobs_root,
        guide_audio=args.guide.read_bytes(), target_audio=args.target.read_bytes(),
        experimental_authorized=args.allow_isolated_experiment,
        guide_alignment_confirmed=args.confirm_guide_alignment,
        alignment_offset_samples=args.alignment_offset_samples,
        target_preservation_confirmed=args.confirm_target_preservation,
    )
    print(_json({"candidate_id": candidate_id, "adopted": False, "production_approved": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
