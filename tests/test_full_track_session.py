"""Full-track Session readiness and presentation, without audio generation."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
import unittest

from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.domain import repair_revision_sha256
from vocal_repairer.project_store import ProjectStore, _full_track_timebase_readiness
from tests.helpers import wav_fixture
from tests import test_server


SPAN = {"semantic_span": {"start_sample": 100, "end_sample": 200},
        "blend_span": {"start_sample": 90, "end_sample": 210},
        "render_span": {"start_sample": 80, "end_sample": 220}}


def session_snapshot(project: dict) -> dict:
    artifact_id = project["tracks"]["current_cover"]["canonical_artifact_id"]
    return {
        "expected_document_revision": project["document_revision"],
        "expected_head_revision_id": project["history_state"]["head_revision_id"],
        "expected_current_cover_artifact_id": artifact_id,
        "expected_current_cover_blob_sha256": project["artifacts"][artifact_id]["blob_sha256"],
    }


class FullTrackReadinessTests(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile
        self.temporary = tempfile.TemporaryDirectory()
        self.store = ProjectStore(Path(self.temporary.name))
        self.project = self.store.create_project("Session", 44_100)
        self.project_id = self.project["project_id"]

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _load(self, role: str, samples: int = 4_410) -> None:
        self.project = self.store.set_track(
            self.project_id, role, wav_fixture(sample_rate=44_100, seconds=samples / 44_100), f"{role}.wav"
        )

    def test_missing_tracks_and_equal_canonical_shape(self) -> None:
        missing = self.store.full_track_timebase_readiness(self.project_id)
        self.assertFalse(missing["timebase_compatible"])
        self.assertIsNone(missing["original_vocal"])
        self.assertIsNone(missing["current_cover"])
        self._load("original_vocal")
        self.assertEqual(self.store.full_track_timebase_readiness(self.project_id)["reason"], "missing_current_cover")
        self._load("current_cover")
        ready = self.store.full_track_timebase_readiness(self.project_id)
        self.assertTrue(ready["timebase_compatible"])
        self.assertEqual(ready["mismatch_fields"], [])
        self.assertEqual(ready["original_vocal"], ready["current_cover"])
        self.assertEqual(ready["original_vocal"], {"sample_rate": 44_100, "channels": 1,
                                                  "sample_width_bytes": 2, "sample_count": 4_410})
        created = self.store.create_repair(self.project_id, {
            "spans": SPAN, "require_timebase_compatible": True, **session_snapshot(self.project)})
        self.assertEqual(created["repairs"][0]["spans"], SPAN)
        self.assertEqual(created["repairs"][0]["strategy"], "voice_conversion")
        self.assertNotIn("require_timebase_compatible", created["repairs"][0])

    def test_missing_original_blocks_session_but_not_general_repair(self) -> None:
        self._load("current_cover")
        self.assertEqual(self.store.full_track_timebase_readiness(self.project_id)["reason"], "missing_original")
        with self.assertRaises(ValidationError):
            self.store.create_repair(self.project_id, {
                "spans": SPAN, "require_timebase_compatible": True, **session_snapshot(self.project)})
        self.assertEqual(len(self.store.create_repair(self.project_id, {"spans": SPAN})["repairs"]), 1)

    def test_different_lengths_allow_bounded_session_without_changing_audio(self) -> None:
        self._load("original_vocal", 4_410)
        self._load("current_cover", 4_851)
        before = self.store.get_project(self.project_id)
        original_wav = self.store.track_wav_bytes(self.project_id, "original_vocal")
        converted_wav = self.store.track_wav_bytes(self.project_id, "current_cover")
        readiness = self.store.full_track_timebase_readiness(self.project_id)
        self.assertTrue(readiness["timebase_compatible"])
        self.assertEqual(readiness["mismatch_fields"], ["sample_count"])
        self.assertEqual(readiness["original_vocal"]["sample_count"], 4_410)
        self.assertEqual(readiness["current_cover"]["sample_count"], 4_851)
        self.assertEqual(self.store.get_project(self.project_id), before)
        created = self.store.create_repair(self.project_id, {
            "spans": SPAN, "require_timebase_compatible": True, **session_snapshot(before)})
        self.assertEqual(created["repairs"][0]["spans"], SPAN)
        self.assertEqual(created["repairs"][0]["guide_source"]["resolved_audio_artifact_id"],
                         before["tracks"]["original_vocal"]["canonical_artifact_id"])
        outside = {name: {"start_sample": 4_410, "end_sample": 4_500} for name in SPAN}
        with self.assertRaisesRegex(ValidationError, "outside the Original"):
            self.store.create_repair(self.project_id, {
                "spans": outside, "require_timebase_compatible": True, **session_snapshot(created)})
        self.assertEqual(self.store.get_project(self.project_id), created)
        self.assertEqual(self.store.track_wav_bytes(self.project_id, "original_vocal"), original_wav)
        self.assertEqual(self.store.track_wav_bytes(self.project_id, "current_cover"), converted_wav)
        self.assertEqual(self.store.create_repair(self.project_id, {"spans": SPAN})["repairs"][0]["spans"], SPAN)

    def test_longer_original_allows_session_and_preserves_cover_timeline(self) -> None:
        self._load("original_vocal", 4_851)
        self._load("current_cover", 4_410)
        self.assertTrue(self.store.full_track_timebase_readiness(self.project_id)["timebase_compatible"])
        created = self.store.create_repair(self.project_id, {
            "spans": SPAN, "require_timebase_compatible": True, **session_snapshot(self.project)})
        self.assertEqual(created["timeline"]["end_sample"], 4_410)
        self.assertEqual(created["adoptions"], [])
        self.assertEqual(self.store.export_full_wav(self.project_id),
                         self.store.track_wav_bytes(self.project_id, "current_cover"))

    def test_shorter_original_uses_frozen_translated_bounds_not_unshifted_end(self) -> None:
        from tests.test_guide_alignment import alignment_request
        self._load("original_vocal", 4_410)
        self._load("current_cover", 4_851)
        self.project = self.store.set_guide_alignment(
            self.project_id, alignment_request(self.project, -1_000))
        spans = {name: {"start_sample": 4_400, "end_sample": 4_600} for name in SPAN}
        created = self.store.create_repair(self.project_id, {
            "spans": spans, "require_timebase_compatible": True, **session_snapshot(self.project)})
        guide = created["repairs"][0]["guide_source"]
        self.assertEqual(guide["resolved_audio_artifact_id"],
                         created["tracks"]["original_vocal"]["canonical_artifact_id"])
        self.assertEqual(guide["source_time_map"]["knots"], [
            {"project_sample": 4_400, "artifact_sample": 3_400},
            {"project_sample": 4_600, "artifact_sample": 3_600}])

    def test_profile_expansion_past_short_guide_rejects_without_mutation(self) -> None:
        self._load("original_vocal", 4_410)
        self._load("current_cover", 8_820)
        before = self.store.get_project(self.project_id)
        spans = {name: {"start_sample": 3_000, "end_sample": 3_100} for name in SPAN}
        with self.assertRaisesRegex(ValidationError, "outside the Original"):
            self.store.create_repair(self.project_id, {
                "spans": spans, "require_timebase_compatible": True, **session_snapshot(before),
                "generation_profile": "vevo2_local",
                "span_controls": {"render_context_ms": 0, "blend_margin_ms": 0}})
        self.assertEqual(self.store.get_project(self.project_id), before)

    def test_shape_mismatch_and_non_boolean_flag_fail_closed(self) -> None:
        self._load("original_vocal")
        self._load("current_cover")
        project = self.store.get_project(self.project_id)
        original = project["artifacts"][project["tracks"]["original_vocal"]["canonical_artifact_id"]]
        for field, value in (("sample_rate", 48_000), ("channels", 2), ("sample_width_bytes", 3)):
            changed = deepcopy(project)
            changed["artifacts"][original["artifact_id"]]["audio"][field] = value
            result = _full_track_timebase_readiness(changed)
            self.assertFalse(result["timebase_compatible"])
            self.assertIn(field, result["mismatch_fields"])
        for flag in (1, "true", None):
            with self.subTest(flag=flag), self.assertRaises(ValidationError):
                self.store.create_repair(self.project_id, {"spans": SPAN, "require_timebase_compatible": flag})
        self.assertEqual(self.store.get_project(self.project_id), project)

    def test_same_length_current_cover_replacement_rejects_old_selection(self) -> None:
        self._load("original_vocal")
        self._load("current_cover")
        old_binding = session_snapshot(self.project)
        self.project = self.store.set_track(
            self.project_id, "current_cover",
            wav_fixture(sample_rate=44_100, seconds=0.1, frequency_hz=330), "cover-b.wav")
        self.assertTrue(self.store.full_track_timebase_readiness(self.project_id)["timebase_compatible"])
        self.assertNotEqual(old_binding["expected_current_cover_artifact_id"],
                            session_snapshot(self.project)["expected_current_cover_artifact_id"])
        before = self.store.get_project(self.project_id)
        with self.assertRaises(ConflictError):
            self.store.create_repair(self.project_id, {
                "spans": SPAN, "require_timebase_compatible": True, **old_binding})
        self.assertEqual(self.store.get_project(self.project_id), before)
        self.assertEqual(len(before["repairs"]), 0)

    def test_revision_or_head_change_rejects_old_selection_without_cover_change(self) -> None:
        self._load("original_vocal")
        self._load("current_cover")
        old_binding = session_snapshot(self.project)
        self.project = self.store.create_repair(self.project_id, {"spans": SPAN})
        self.assertEqual(session_snapshot(self.project)["expected_current_cover_artifact_id"],
                         old_binding["expected_current_cover_artifact_id"])
        before = self.store.get_project(self.project_id)
        with self.assertRaises(ConflictError):
            self.store.create_repair(self.project_id, {
                "spans": SPAN, "require_timebase_compatible": True, **old_binding})
        self.assertEqual(self.store.get_project(self.project_id), before)

    def test_current_snapshot_creates_repair_bound_to_current_cover(self) -> None:
        self._load("original_vocal")
        self._load("current_cover")
        binding = session_snapshot(self.project)
        created = self.store.create_repair(self.project_id, {
            "spans": SPAN, "require_timebase_compatible": True, **binding})
        repair = created["repairs"][0]
        self.assertEqual(repair["base_current_cover_artifact_id"], binding["expected_current_cover_artifact_id"])
        self.assertEqual(repair["base_current_cover_sha256"], binding["expected_current_cover_blob_sha256"])
        self.assertEqual(created["document_revision"], binding["expected_document_revision"] + 1)

    def test_current_cover_identity_mismatch_or_missing_binding_rejects_without_mutation(self) -> None:
        self._load("original_vocal")
        self._load("current_cover")
        binding = session_snapshot(self.project)
        before = self.store.get_project(self.project_id)
        for field, value in (("expected_current_cover_artifact_id", "artifact_wrong"),
                             ("expected_current_cover_blob_sha256", "0" * 64),
                             ("expected_head_revision_id", "revision_wrong"),
                             ("expected_document_revision", binding["expected_document_revision"] + 1)):
            with self.subTest(field=field), self.assertRaises(ConflictError):
                self.store.create_repair(self.project_id, {
                    "spans": SPAN, "require_timebase_compatible": True,
                    **{**binding, field: value}})
            self.assertEqual(self.store.get_project(self.project_id), before)
        for field in binding:
            with self.subTest(missing=field), self.assertRaises(ValidationError):
                self.store.create_repair(self.project_id, {
                    "spans": SPAN, "require_timebase_compatible": True,
                    **{key: value for key, value in binding.items() if key != field}})
            self.assertEqual(self.store.get_project(self.project_id), before)


class FullTrackServerTests(unittest.TestCase):
    setUp = test_server.LocalServerTests.setUp
    tearDown = test_server.LocalServerTests.tearDown
    _request = test_server.LocalServerTests._request
    _json_request = test_server.LocalServerTests._json_request

    def test_readiness_endpoint_and_session_create_gate(self) -> None:
        store = self.server.project_store
        project = store.create_project("server session", 44_100)
        project_id = project["project_id"]
        status, missing = self._json_request("GET", f"/api/projects/{project_id}/timebase-readiness", token=True)
        self.assertEqual(status, 200)
        self.assertFalse(missing["timebase_compatible"])
        store.set_track(project_id, "original_vocal", wav_fixture(sample_rate=44_100, seconds=0.1), "original.wav")
        store.set_track(project_id, "current_cover", wav_fixture(sample_rate=44_100, seconds=0.11), "current.wav")
        before = store.get_project(project_id)
        status, mismatch = self._json_request("GET", f"/api/projects/{project_id}/timebase-readiness", token=True)
        self.assertEqual(status, 200)
        self.assertEqual(mismatch["mismatch_fields"], ["sample_count"])
        self.assertTrue(mismatch["timebase_compatible"])
        outside = {name: {"start_sample": 4_410, "end_sample": 4_500} for name in SPAN}
        status, _ = self._json_request("POST", f"/api/projects/{project_id}/repairs",
                                       {"spans": outside, "require_timebase_compatible": True,
                                        **session_snapshot(before)}, token=True)
        self.assertEqual(status, 400)
        self.assertEqual(store.get_project(project_id), before)
        status, created = self._json_request("POST", f"/api/projects/{project_id}/repairs",
                                             {"spans": SPAN, "require_timebase_compatible": True,
                                              **session_snapshot(store.get_project(project_id))}, token=True)
        self.assertEqual(status, 201)
        self.assertEqual(len(created["repairs"]), 1)

    def test_stale_cover_binding_is_rejected_by_http_route(self) -> None:
        store = self.server.project_store
        project = store.create_project("stale session", 44_100)
        project_id = project["project_id"]
        store.set_track(project_id, "original_vocal", wav_fixture(sample_rate=44_100, seconds=0.1), "original.wav")
        project = store.set_track(project_id, "current_cover", wav_fixture(sample_rate=44_100, seconds=0.1), "a.wav")
        old_binding = session_snapshot(project)
        status, waveform = self._json_request(
            "GET", f"/api/projects/{project_id}/waveform/current_cover?points=64", token=True)
        self.assertEqual(status, 200)
        self.assertEqual(waveform["artifact_id"], old_binding["expected_current_cover_artifact_id"])
        self.assertEqual(waveform["blob_sha256"], old_binding["expected_current_cover_blob_sha256"])
        before = store.set_track(project_id, "current_cover",
                                 wav_fixture(sample_rate=44_100, seconds=0.1, frequency_hz=330), "b.wav")
        status, waveform = self._json_request(
            "GET", f"/api/projects/{project_id}/waveform/current_cover?points=64", token=True)
        self.assertEqual(status, 200)
        self.assertEqual(waveform["artifact_id"], session_snapshot(before)["expected_current_cover_artifact_id"])
        self.assertEqual(waveform["blob_sha256"], session_snapshot(before)["expected_current_cover_blob_sha256"])
        status, _ = self._json_request("POST", f"/api/projects/{project_id}/repairs",
                                       {"spans": SPAN, "require_timebase_compatible": True,
                                        **old_binding}, token=True)
        self.assertEqual(status, 409)
        self.assertEqual(store.get_project(project_id), before)

    def test_cancel_route_requires_snapshot_and_returns_updated_project(self) -> None:
        store = self.server.project_store
        project = store.create_project("cancel route", 44_100)
        project_id = project["project_id"]
        store.set_track(project_id, "original_vocal",
                        wav_fixture(sample_rate=44_100, seconds=0.1), "original.wav")
        store.set_track(project_id, "current_cover",
                        wav_fixture(sample_rate=44_100, seconds=0.1), "cover.wav")
        project = store.create_repair(project_id, {"spans": SPAN})
        repair = project["repairs"][0]
        route = f"/api/projects/{project_id}/repairs/{repair['repair_id']}/cancel"
        status, _ = self._json_request("POST", route, {}, token=True)
        self.assertEqual(status, 400)
        self.assertEqual(store.get_project(project_id), project)
        status, cancelled = self._json_request("POST", route, {
            "expected_document_revision": project["document_revision"],
            "expected_head_revision_id": project["history_state"]["head_revision_id"],
            "expected_repair_revision_sha256": repair_revision_sha256(repair),
        }, token=True)
        self.assertEqual(status, 200)
        self.assertEqual(cancelled["repairs"], [])
        self.assertEqual(store.get_project(project_id),
                         {key: value for key, value in cancelled.items() if key != "quality_state"})


class FullTrackUiTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node required for pointer lifecycle tests")
    def test_interrupted_drag_does_not_reuse_another_waveform_source(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        selection = app[app.index("  function beginSelectionDrag("):app.index("  function selectRepair(")]
        binding = app[app.index("  function selectionBindingMatchesProject("):app.index("  function beginSelectionDrag(")]
        pointer = app[app.index("  function sampleFromPointer("):app.index("  async function decodeAudioPeaks(")]
        harness = r'''
const assert=require('node:assert/strict'),MIN_DRAG_PIXELS=3;
const hash='a'.repeat(64);
const state={project:{project_id:'p',document_revision:10,history_state:{head_revision_id:'h10'},
  timeline:{end_sample:10000},tracks:{current_cover:{canonical_artifact_id:'cover'}},
  artifacts:{cover:{artifact_id:'cover',blob_sha256:hash,audio:{sample_count:10000}}}},
  waveforms:new Map([['current_cover',{artifactId:'cover',blobSha256:hash,sampleCount:10000}]]),
  view:{startSample:6000,endSample:8500},selection:null,selectionSourceRole:null,
  selectionBinding:null,drag:null,alignmentEditMode:false};
const elements={repairLabelInput:{value:''},targetTextInput:{value:''}};
const timelineSampleCount=()=>10000,clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const orderedSpan=(a,b)=>({start_sample:Math.min(a,b),end_sample:Math.max(a,b)});
const renderProject=()=>{},showToast=()=>{},formatSpan=()=>'',formatDurationSamples=()=>'';
const spanLength=s=>s.end_sample-s.start_sample;
const canvas=role=>({dataset:{role},getBoundingClientRect:()=>({left:0,width:100}),
  setPointerCapture(){},releasePointerCapture(){}});
const guide=canvas('original_vocal'),cover=canvas('current_cover');
const event=(target,x,buttons=1,id=1)=>({currentTarget:target,clientX:x,pointerId:id,button:0,buttons,isPrimary:true});
const drag=(target)=>{beginSelectionDrag(event(target,20));updateSelectionDrag(event(target,40));
  finishSelectionDrag(event(target,40,0));};
drag(guide);assert.equal(state.selectionSourceRole,'original_vocal');
assert.equal(state.selectionBinding,null);

// Missing pointerup must not let an unpressed hover keep the old Guide drag alive.
beginSelectionDrag(event(guide,20));
const previous=JSON.stringify(state.selection);
updateSelectionDrag(event(cover,60,0));
assert.equal(state.drag,null);
assert.equal(JSON.stringify(state.selection),previous);
drag(cover);
assert.deepEqual(state.selection,{start_sample:6500,end_sample:7000});
assert.equal(state.selectionSourceRole,'current_cover');
assert.equal(selectionBindingMatchesProject(state.selectionBinding,state.project),true);

// A foreign canvas/pointer cannot overwrite or cancel the captured gesture.
beginSelectionDrag(event(cover,20));
updateSelectionDrag(event(guide,70));
assert.deepEqual(state.selection,{start_sample:6500,end_sample:7000});
cancelSelectionDrag(event(guide,20,0));assert.equal(state.drag.canvas,cover);
cancelSelectionDrag(event(cover,20,0,2));assert.equal(state.drag.canvas,cover);
cancelSelectionDrag(event(cover,20,0));assert.equal(state.drag,null);
updateSelectionDrag(event(guide,80));assert.equal(state.selectionSourceRole,'current_cover');

// Pointer capture loss / window blur clean up; the next drag starts afresh.
beginSelectionDrag(event(guide,20));cancelSelectionDrag(event(guide,20,0));
drag(cover);assert.equal(state.selectionSourceRole,'current_cover');
beginSelectionDrag(event(guide,20));cancelSelectionDrag({type:'blur'});
assert.equal(state.drag,null);drag(cover);assert.equal(state.selectionSourceRole,'current_cover');

// Click-only Original audition must not rebind an existing Cover selection.
const selected=JSON.stringify(state.selection),bound=JSON.stringify(state.selectionBinding);
let seeks=0;seekTimeline=()=>{seeks++};
beginSelectionDrag(event(guide,50));finishSelectionDrag(event(guide,50,0));
assert.equal(seeks,1);assert.equal(state.selectionSourceRole,'current_cover');
assert.equal(JSON.stringify(state.selection),selected);assert.equal(JSON.stringify(state.selectionBinding),bound);
drag(guide);assert.equal(state.selectionSourceRole,'original_vocal');assert.equal(state.selectionBinding,null);
'''
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + binding + selection + pointer + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('canvas.addEventListener("lostpointercapture", cancelSelectionDrag)', app)
        self.assertIn('window.addEventListener("blur", cancelSelectionDrag)', app)

    @unittest.skipUnless(shutil.which("node"), "Node required for selection diagnostics")
    def test_session_disabled_reason_preserves_every_existing_gate(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        html = Path("src/vocal_repairer/static/index.html").read_text(encoding="utf-8")
        self.assertIn('aria-describedby="sessionRepairAvailability"', html)
        self.assertIn('id="sessionRepairAvailability"', html)
        reason = app[app.index("  function sessionRepairUnavailableReason("):
                     app.index("  function resetVevo2Inputs(")]
        controls = app[app.index("    elements.createSessionRepairButton.disabled ="):
                       app.index("    elements.createClipButton.disabled =")]
        harness = r'''
const assert=require('node:assert/strict');
const state={};
const elements={createSessionRepairButton:{},sessionRepairAvailability:{
  textContent:'',classList:{toggle(name,value){this.blocked=value}}}};
const selectionBindingMatchesProject=binding=>binding?.valid===true;
let hasSelection,hasCurrent;
const render=()=>{CONTROLS};
for (let mask=0;mask<128;mask++) {
  state.alignmentEditMode=Boolean(mask&1);
  hasSelection=Boolean(mask&2); state.selection=hasSelection?{start_sample:10,end_sample:20}:null;
  hasCurrent=Boolean(mask&4); state.project={tracks:{current_cover:hasCurrent?{}:null}};
  state.selectionSourceRole=mask&8?'current_cover':'original_vocal';
  state.selectionBinding={valid:Boolean(mask&16)};
  state.activeRepairId=mask&32?'repair_a':null;
  state.timebaseReadiness={timebase_compatible:Boolean(mask&64)};
  const before=JSON.stringify(state);
  const expected=state.alignmentEditMode || !hasSelection || !hasCurrent
    || state.selectionSourceRole!=='current_cover'
    || !selectionBindingMatchesProject(state.selectionBinding,state.project)
    || Boolean(state.activeRepairId) || !state.timebaseReadiness?.timebase_compatible;
  render();
  assert.equal(elements.createSessionRepairButton.disabled,expected);
  assert.equal(Boolean(sessionRepairUnavailableReason()),expected);
  const warning=Boolean(state.selection && !state.activeRepairId && !state.alignmentEditMode
    && state.selectionSourceRole==='current_cover'
    && (!selectionBindingMatchesProject(state.selectionBinding,state.project)
      || state.timebaseReadiness?.timebase_compatible===false));
  assert.equal(elements.sessionRepairAvailability.classList.blocked,warning);
  assert.equal(elements.createSessionRepairButton.title,sessionRepairUnavailableReason());
  assert.equal(JSON.stringify(state),before); // Display only; no binding or Project mutation.
}
state.alignmentEditMode=false; state.selection={start_sample:10,end_sample:20};
state.project={tracks:{current_cover:{}}}; state.activeRepairId=null;
state.timebaseReadiness={timebase_compatible:true};
state.selectionSourceRole='original_vocal';
assert.match(sessionRepairUnavailableReason(),/元ボーカル（Guide素材）/);
state.selectionSourceRole='reference_voice';
assert.match(sessionRepairUnavailableReason(),/補助音声/);
state.selectionSourceRole=null;
assert.match(sessionRepairUnavailableReason(),/選択元の記録なし/);
state.selectionSourceRole='current_cover'; state.selectionBinding=null;
assert.match(sessionRepairUnavailableReason(),/選択の識別情報なし/);
state.selectionBinding={valid:false};
assert.match(sessionRepairUnavailableReason(),/状態が一致しません/);
state.selectionBinding={valid:true}; state.timebaseReadiness=null;
assert.match(sessionRepairUnavailableReason(),/時間軸確認が未完了/);
state.timebaseReadiness={timebase_compatible:false};
assert.match(sessionRepairUnavailableReason(),/音声仕様/);
state.timebaseReadiness={timebase_compatible:true};
assert.equal(sessionRepairUnavailableReason(),'');
'''.replace("CONTROLS", controls)
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + reason + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node required for timeline tests")
    def test_main_timeline_zoom_scroll_keeps_shared_sample_coordinates(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        view = app[app.index("  function timelineCanvasWidth("):app.index("  function revealSpan(")]
        binding = app[app.index("  function selectionBindingMatchesProject("):app.index("  function beginSelectionDrag(")]
        selection = app[app.index("  function beginSelectionDrag("):app.index("  function selectRepair(")]
        numeric = app[app.index("  function applySelectionInputs("):app.index("  function handleSpanControlChange(")]
        overlays = app[app.index("  function drawSpanOverlays("):app.index("  function drawRuler(")]
        geometry = app[app.index("  function spanPixelBounds("):app.index("  async function decodeAudioPeaks(")]
        harness = r'''
const assert=require('node:assert/strict');
const MIN_DRAG_PIXELS=3;
const artifact={artifact_id:'artifact_a',blob_sha256:'a'.repeat(64),audio:{sample_count:10000}};
const state={project:{project_id:'project_test',document_revision:2,
  history_state:{head_revision_id:'revision_a'},tracks:{current_cover:{canonical_artifact_id:'artifact_a'}},
  artifacts:{artifact_a:artifact},timeline:{end_sample:10000},
  repairs:[{repair_id:'repair_a',status:'draft',spans:{blend_span:{start_sample:6500,end_sample:6750}}}]},
  waveforms:new Map([['current_cover',{artifactId:'artifact_a',blobSha256:'a'.repeat(64),sampleCount:10000}]]),
  view:{zoom:1,startSample:0,endSample:10000},selection:null,activeRepairId:null};
const elements={zoomRange:{value:'1'},zoomOutput:{textContent:''},
  timelineScroll:{value:'0',disabled:true},viewStartLabel:{textContent:''},viewEndLabel:{textContent:''},
  repairLabelInput:{value:''},targetTextInput:{value:''},
  semanticStartInput:{value:''},semanticEndInput:{value:''}};
const timelineSampleCount=()=>10000;
const clamp=(value,min,max)=>Math.min(max,Math.max(min,value));
const formatShortTime=sample=>String(sample);
const orderedSpan=(a,b)=>({start_sample:Math.min(a,b),end_sample:Math.max(a,b)});
const renderProject=()=>{},drawAll=()=>{},loadProjectWaveforms=()=>{},
  showToast=()=>{},renderSelection=()=>{};
const formatSpan=span=>`[${span.start_sample},${span.end_sample})`;
const formatDurationSamples=sampleCount=>String(sampleCount);
const spanLength=span=>span.end_sample-span.start_sample;
const setTimeout=()=>1,clearTimeout=()=>{};
updateViewBounds();
assert.equal(elements.timelineScroll.disabled,true);
assert.deepEqual([state.view.startSample,state.view.endSample],[0,10000]);
for (const zoom of [2,4,8,16]) {
  elements.zoomRange.value=String(Math.log(zoom)/Math.log(maximumTimelineZoom()));
  changeZoom();
  assert.ok(Math.abs(state.view.endSample-state.view.startSample-Math.ceil(10000/zoom))<=1);
  assert.equal(elements.timelineScroll.disabled,false);
  assert.ok(state.view.startSample>=0 && state.view.endSample<=10000);
}
elements.zoomRange.value=String(Math.log(4)/Math.log(maximumTimelineZoom())); changeZoom();
elements.timelineScroll.value='800'; changeTimelineScroll();
assert.deepEqual([state.view.startSample,state.view.endSample],[6000,8500]);
assert.equal(elements.timelineScroll.disabled,false);
assert.equal(sampleToX(6500,100),20);
const markerDraws=[];
const markerContext={fillRect(...args){markerDraws.push(args)},fillText(...args){markerDraws.push(args)}};
const activeRepairNumbers=()=>new Map([['repair_a',1]]);
drawRepairMarkers(markerContext,100);
assert.deepEqual(markerDraws[0].slice(0,2),[20,2]);
assert.equal(markerDraws[1][0],'#1');
const canvas={dataset:{role:'current_cover'},getBoundingClientRect:()=>({left:0,width:100}),
  setPointerCapture(){},releasePointerCapture(){}};
beginSelectionDrag({currentTarget:canvas,clientX:20,pointerId:1});
updateSelectionDrag({clientX:40,pointerId:1});
finishSelectionDrag({pointerId:1});
assert.deepEqual(state.selection,{start_sample:6500,end_sample:7000});
assert.equal(state.selectionSourceRole,'current_cover');
assert.equal(state.selectionBinding.artifactId,'artifact_a');
const computedSpans=()=>({semantic_span:state.selection,blend_span:state.selection,render_span:state.selection});
const painted=[];
const overlayContext={fillRect(x,y,width){painted.push([x,width])},beginPath(){},moveTo(){},lineTo(){},stroke(){}};
drawSpanOverlays(overlayContext,100,50); const cover=painted.slice(); painted.length=0;
drawSpanOverlays(overlayContext,100,50);
assert.deepEqual(painted,cover); // Original uses the same time window and selection coordinates.
assert.deepEqual(cover[0],[20,20]);
elements.semanticStartInput.value='6200'; elements.semanticEndInput.value='6250';
applySelectionInputs();
assert.deepEqual(state.selection,{start_sample:6200,end_sample:6250});
assert.equal(state.selectionBinding.artifactId,'artifact_a');
fitTimeline();
assert.equal(elements.timelineScroll.disabled,true);
assert.deepEqual([state.view.startSample,state.view.endSample],[0,10000]);
'''
        # Keep the JavaScript out of the Windows command-line length limit.
        script = "const t = text => text;\n" + view + binding + selection + numeric + overlays + geometry + harness
        result = subprocess.run([shutil.which("node"), "-"], input=script,
                                capture_output=True, encoding="utf-8", timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node required for timeline tests")
    def test_converted_drag_uses_shared_half_open_samples_after_zoom_scroll(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        selection = app[app.index("  function beginSelectionDrag("):app.index("  function selectRepair(")]
        binding = app[app.index("  function selectionBindingMatchesProject("):app.index("  function beginSelectionDrag(")]
        pointer = app[app.index("  function sampleFromPointer("):app.index("  async function decodeAudioPeaks(")]
        drawing = app[app.index("  function drawSpanOverlays("):app.index("  function drawRepairMarkers(")]
        harness = r'''
const assert = require('node:assert/strict');
const MIN_DRAG_PIXELS=3;
const artifact={artifact_id:'artifact_a',blob_sha256:'a'.repeat(64),audio:{sample_count:10000}};
const state={project:{project_id:'project_test',document_revision:2,
  history_state:{head_revision_id:'revision_a'},tracks:{current_cover:{canonical_artifact_id:'artifact_a'}},
  artifacts:{artifact_a:artifact},timeline:{end_sample:10000}},
  waveforms:new Map([['current_cover',{artifactId:'artifact_a',blobSha256:'a'.repeat(64),sampleCount:10000}]]),
  view:{startSample:1000,endSample:2000},selection:null,activeRepairId:null};
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const timelineSampleCount=()=>10000;
const orderedSpan=(a,b)=>({start_sample:Math.min(a,b),end_sample:Math.max(a,b)});
const renderProject=()=>{};
const formatSpan=s=>`[${s.start_sample},${s.end_sample})`;
const formatDurationSamples=n=>String(n);
const spanLength=s=>s.end_sample-s.start_sample;
const showToast=()=>{};
const elements={repairLabelInput:{value:''},targetTextInput:{value:''}};
const canvas={dataset:{role:'current_cover'},getBoundingClientRect:()=>({left:0,width:100}),
  setPointerCapture(){},releasePointerCapture(){}};
beginSelectionDrag({currentTarget:canvas,clientX:20,pointerId:1});
updateSelectionDrag({clientX:40,pointerId:1});
finishSelectionDrag({pointerId:1});
assert.deepEqual(state.selection,{start_sample:1200,end_sample:1400});
assert.equal(state.selectionSourceRole,'current_cover');
assert.deepEqual(state.selectionBinding,{projectId:'project_test',documentRevision:2,
  headRevisionId:'revision_a',artifactId:'artifact_a',blobSha256:'a'.repeat(64)});
const computedSpans=()=>({semantic_span:state.selection,blend_span:state.selection,render_span:state.selection});
const spanPixelBounds=(s,w)=>({start:(s.start_sample-state.view.startSample)/10,
  end:(s.end_sample-state.view.startSample)/10});
const draws=[];
const context={fillRect(x,y,w,h){draws.push([x,w]);},beginPath(){},moveTo(){},lineTo(){},stroke(){}};
drawSpanOverlays(context,100,50); const original=draws.slice(); draws.length=0;
drawSpanOverlays(context,100,50); assert.deepEqual(draws,original);
assert.deepEqual(draws[0],[20,20]);
state.view={startSample:0,endSample:10000};
assert.equal(sampleFromPointer({clientX:12},canvas),0);
assert.equal(sampleFromPointer({clientX:42.4},canvas),4000);
assert.equal(sampleFromPointer({clientX:88},canvas),10000);
'''
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + binding + selection + pointer + drawing + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node required for selection lifecycle tests")
    def test_project_snapshot_update_clears_selection_without_rebinding(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        binding = app[app.index("  function selectionBindingMatchesProject("):app.index("  function beginSelectionDrag(")]
        apply = app[app.index("  function applyProject("):app.index("  async function loadTimebaseReadiness(")]
        harness = r'''
const assert=require('node:assert/strict');
const artifact={artifact_id:'artifact_a',blob_sha256:'a'.repeat(64),audio:{sample_count:10000}};
const a={project_id:'project_test',document_revision:2,history_state:{head_revision_id:'revision_a'},
  tracks:{current_cover:{canonical_artifact_id:'artifact_a'}},artifacts:{artifact_a:artifact},
  timeline:{end_sample:10000},repairs:[],candidates:[]};
const state={project:a,selection:{start_sample:100,end_sample:200},selectionSourceRole:'current_cover',
  selectionBinding:null,waveforms:new Map([['current_cover',
    {artifactId:'artifact_a',blobSha256:'a'.repeat(64),sampleCount:10000}]]),
  waveformGeneration:0,readinessGeneration:0,playheadSample:0};
state.selectionBinding=currentCoverSelectionBinding();
const elements={projectSelect:{value:''}};
const localStorage={setItem(){}};
const PROJECT_STORAGE_KEY='test';
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const updateViewBounds=()=>{},renderProject=()=>{},loadProjectWaveforms=()=>{},
  loadTimebaseReadiness=()=>{},clearSelection=()=>{};
const b=structuredClone(a); b.document_revision=3; b.history_state.head_revision_id='revision_b';
applyProject(b);
assert.equal(state.selection,null);
assert.equal(state.selectionBinding,null);
assert.equal(state.selectionSourceRole,null);
assert.equal(state.waveforms.has('current_cover'),true);
state.selection={start_sample:100,end_sample:200};
state.selectionBinding=currentCoverSelectionBinding();
const c=structuredClone(b);
c.tracks.current_cover.canonical_artifact_id='artifact_c';
c.artifacts.artifact_c={artifact_id:'artifact_c',blob_sha256:'c'.repeat(64),audio:{sample_count:10000}};
applyProject(c);
assert.equal(state.selection,null);
assert.equal(state.selectionBinding,null);
assert.equal(state.waveforms.has('current_cover'),false);
assert.equal(currentCoverSelectionBinding(),null);
'''
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + binding + apply + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node required for numeric selection tests")
    def test_numeric_selection_uses_same_span_and_current_cover_binding(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        binding = app[app.index("  function selectionBindingMatchesProject("):app.index("  function beginSelectionDrag(")]
        selection = app[app.index("  function applySelectionInputs("):app.index("  function handleSpanControlChange(")]
        drawing = app[app.index("  function drawSpanOverlays("):app.index("  function drawRepairMarkers(")]
        harness = r'''
const assert=require('node:assert/strict');
const state={project:{project_id:'project_test',document_revision:2,
  history_state:{head_revision_id:'revision_a'},
  tracks:{current_cover:{canonical_artifact_id:'artifact_a'}},
  artifacts:{artifact_a:{blob_sha256:'a'.repeat(64),audio:{sample_count:10000}}}},
  waveforms:new Map([['current_cover',{artifactId:'artifact_a',blobSha256:'a'.repeat(64),sampleCount:10000}]]),
  selection:null};
const elements={semanticStartInput:{value:'1200'},semanticEndInput:{value:'1400'}};
const timelineSampleCount=()=>10000,renderProject=()=>{},showToast=()=>{},renderSelection=()=>{};
applySelectionInputs();
assert.deepEqual(state.selection,{start_sample:1200,end_sample:1400});
assert.equal(state.selectionSourceRole,'current_cover');
assert.equal(state.selectionBinding.artifactId,'artifact_a');
assert.equal(state.selectionBinding.documentRevision,2);
const computedSpans=()=>({semantic_span:state.selection,blend_span:state.selection,render_span:state.selection});
const spanPixelBounds=s=>({start:s.start_sample/100,end:s.end_sample/100});
const draws=[];
const context={fillRect(x,y,w,h){draws.push([x,w]);},beginPath(){},moveTo(){},lineTo(){},stroke(){}};
drawSpanOverlays(context,100,50); const original=draws.slice(); draws.length=0;
drawSpanOverlays(context,100,50); assert.deepEqual(draws,original);
assert.deepEqual(draws[0],[12,2]);
'''
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + binding + selection + drawing + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node required for UI numbering tests")
    def test_active_repair_numbering_is_snapshot_order_and_not_identity(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        block = app[app.index("  function canCancelDraftRepair("):app.index("  function renderCandidates(")]
        harness = r'''
const assert=require('node:assert/strict');
const state={project:{repairs:[
  {repair_id:'repair_a',status:'draft',label:'A',spans:{semantic_span:{start_sample:10,end_sample:20}}},
  {repair_id:'repair_stale',status:'stale_base',label:'old',spans:{semantic_span:{start_sample:30,end_sample:40}}},
  {repair_id:'repair_b',status:'draft',label:'B',spans:{semantic_span:{start_sample:50,end_sample:60}}},
  {repair_id:'repair_c',status:'draft',label:'C',spans:{semantic_span:{start_sample:70,end_sample:80}}}],
  candidates:[{repair_id:'repair_b'}],adoptions:[{repair_id:'repair_b'}],
  tracks:{current_cover:{canonical_artifact_id:'cover'}},
  artifacts:{cover:{blob_sha256:'hash'}}},activeRepairId:null};
const elements={repairCountBadge:{textContent:''},repairList:{replaceChildren(...items){this.items=items}}};
const document={createDocumentFragment:()=>({items:[],append(item){this.items.push(item)}}),
  createElement:()=>({items:[],append(...items){this.items.push(...items)},addEventListener(){},setAttribute(){}})};
const formatSpan=s=>`[${s.start_sample},${s.end_sample})`;
const selectRepair=()=>{};
const ids=state.project.repairs.map(r=>r.repair_id);
renderRepairs();
assert.deepEqual([...activeRepairNumbers().values()],[1,2,3]);
assert.deepEqual(state.project.repairs.map(r=>r.repair_id),ids);
const rows=elements.repairList.items[0].items;
const buttons=rows.map(row=>row.items[0]);
assert.deepEqual(buttons.map(b=>b.items[0].items[0].textContent),['#1 A','— old','#2 B','#3 C']);
assert.match(buttons[2].items[0].items[1].textContent,/Candidate 1 · 採用済み/);
renderRepairs();
assert.deepEqual([...activeRepairNumbers().values()],[1,2,3]);
state.project.repairs=[
  {repair_id:'repair_a',status:'draft',label:'A',spans:{semantic_span:{start_sample:10,end_sample:20}}},
  {repair_id:'repair_b',status:'draft',label:'B',spans:{semantic_span:{start_sample:50,end_sample:60}}},
  {repair_id:'repair_c',status:'draft',label:'C',spans:{semantic_span:{start_sample:70,end_sample:80}}}];
state.project.candidates=[]; state.project.adoptions=[];
for (const repair of state.project.repairs) {
  repair.base_current_cover_artifact_id='cover'; repair.base_current_cover_sha256='hash';
}
renderRepairs();
assert.equal(elements.repairList.items[0].items[1].items[1].textContent,'取消');
const cId=state.project.repairs[2].repair_id;
state.project.repairs.splice(1,1);
renderRepairs();
assert.deepEqual([...activeRepairNumbers().values()],[1,2]);
assert.equal(elements.repairList.items[0].items[1].items[0].items[0].items[0].textContent,'#2 C');
assert.equal(state.project.repairs[1].repair_id,cId);
'''
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + block + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node required for Local generation UI tests")
    def test_generate_button_uses_frozen_local_guide_bounds_not_full_track_length(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        block = app[app.index("  function canCancelDraftRepair("):app.index("  function renderCandidates(")]
        harness = r'''
const assert=require('node:assert/strict');
const repair={repair_id:'repair_a',status:'draft',strategy:'voice_conversion',
  base_current_cover_artifact_id:'cover',base_current_cover_sha256:'cover_hash',
  spans:{semantic_span:{start_sample:1800,end_sample:2300},render_span:{start_sample:1000,end_sample:4840}},
  guide_source:{resolved_audio_artifact_id:'guide',source_artifact_sha256:'guide_hash',
    source_time_map:{knots:[{project_sample:1000,artifact_sample:1000},{project_sample:4840,artifact_sample:4840}]}}};
const state={vevo2Enabled:true,vevo2Busy:false,project:{canonical_sample_rate:48000,
  repairs:[repair],candidates:[],adoptions:[],tracks:{current_cover:{canonical_artifact_id:'cover'}},
  artifacts:{cover:{blob_sha256:'cover_hash',audio:{sample_count:8000}},
    guide:{blob_sha256:'guide_hash',audio:{sample_count:6000}}}}};
const elements={repairCountBadge:{},repairList:{replaceChildren(...items){this.items=items}}};
const document={createDocumentFragment:()=>({items:[],append(item){this.items.push(item)}}),
  createElement:()=>({items:[],append(...items){this.items.push(...items)},addEventListener(){},setAttribute(){}})};
const timelineSampleCount=()=>8000,formatSpan=()=>'',selectRepair=()=>{},generateLocalVevo2Candidate=()=>{};
const generateShown=()=>elements.repairList.items[0].items[0].items.some(item=>item.textContent==='Generate Candidate');
for (const count of [6000,10000]) {
  state.project.artifacts.guide.audio.sample_count=count; renderRepairs(); assert.equal(generateShown(),true);
}
state.project.artifacts.guide.audio.sample_count=4839; renderRepairs(); assert.equal(generateShown(),false);
state.project.artifacts.guide.audio.sample_count=4000;
repair.guide_source.source_time_map.knots=[{project_sample:1000,artifact_sample:0},{project_sample:4840,artifact_sample:3840}];
renderRepairs(); assert.equal(generateShown(),true);
repair.guide_source.source_time_map.knots[1].artifact_sample=3841;
renderRepairs(); assert.equal(generateShown(),false);
state.vevo2Enabled=false; renderRepairs(); assert.equal(generateShown(),false);
'''
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + block + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_session_gate_keeps_existing_repair_creation(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        html = Path("src/vocal_repairer/static/index.html").read_text(encoding="utf-8")
        self.assertIn('id="fullTrackReadiness"', html)
        self.assertIn('id="createSessionRepairButton"', html)
        self.assertIn('id="sessionVevo2LocalProfile"', html)
        self.assertIn('elements.createRepairButton.addEventListener("click", () => createRepair(false))', app)
        self.assertIn('elements.createSessionRepairButton.addEventListener("click", () => createRepair(true))', app)
        self.assertIn('expected_document_revision: state.selectionBinding.documentRevision', app)
        self.assertIn('expected_head_revision_id: state.selectionBinding.headRevisionId', app)
        self.assertIn('expected_current_cover_artifact_id: state.selectionBinding.artifactId', app)
        self.assertIn('expected_current_cover_blob_sha256: state.selectionBinding.blobSha256', app)
        self.assertIn('state.selectionSourceRole = "current_cover"', app)
        self.assertIn('drawSpanOverlays(context, width, height);', app)
        self.assertIn('const numbers = activeRepairNumbers();', app)

    @unittest.skipUnless(shutil.which("node"), "Node required for cancel UI tests")
    def test_cancel_ui_posts_snapshot_then_reloads_without_touching_candidates(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        eligibility = app[app.index("  function canCancelDraftRepair("):app.index("  function renderRepairs(")]
        cancel = app[app.index("  async function cancelDraftRepair("):app.index("  async function createSelectionClip(")]
        harness = r'''
const assert=require('node:assert/strict');
const API='/api';
const repair={repair_id:'repair_test',status:'draft',label:'second',
  base_current_cover_artifact_id:'cover',base_current_cover_sha256:'hash'};
const original={project_id:'project_test',document_revision:5,
  history_state:{head_revision_id:'revision_before'},repairs:[repair],candidates:[],adoptions:[],
  tracks:{current_cover:{canonical_artifact_id:'cover'}},artifacts:{cover:{blob_sha256:'hash'}}};
const updated={...original,document_revision:6,repairs:[],
  history_state:{head_revision_id:'revision_after'}};
const state={project:original,activeRepairId:'repair_test'};
const window={confirm:()=>true};
const calls=[];
const request=async(path,options)=>{calls.push([path,options]); return options ? updated : updated;};
const setBusy=()=>{},setStatus=()=>{},showToast=()=>{},handleError=(error)=>{throw error;};
const clearSelection=()=>{calls.push(['clear']);state.activeRepairId=null;};
const applyProject=(value)=>{calls.push(['apply']);state.project=value;};
(async()=>{
  await cancelDraftRepair('repair_test');
  assert.deepEqual(calls[0],['/api/projects/project_test/repairs/repair_test/cancel',
    {method:'POST',json:{expected_document_revision:5,expected_head_revision_id:'revision_before'}}]);
  assert.deepEqual(calls[1],['/api/projects/project_test',undefined]);
  assert.deepEqual(calls.slice(2),[['clear'],['apply']]);
  assert.equal(state.activeRepairId,null);
  assert.equal(state.project.document_revision,6);
  state.project={...original,candidates:[{repair_id:'repair_test'}]};
  await cancelDraftRepair('repair_test');
  assert.equal(calls.length,4);
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + eligibility + cancel + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node required for UI gate tests")
    def test_session_create_fails_closed_but_general_create_keeps_existing_payload(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        handler = app[app.index("  async function createRepair("):app.index("  async function createSelectionClip(")]
        harness = r'''
const assert=require('node:assert/strict');
const API='/api';
const spans={semantic_span:{start_sample:100,end_sample:200},
  blend_span:{start_sample:90,end_sample:210},render_span:{start_sample:80,end_sample:220}};
const computedSpans=()=>spans;
const formatCompactTime=()=> '0:00';
const elements={repairLabelInput:{value:'test'},issueTypeSelect:{value:'pronunciation'},targetTextInput:{value:'text'},
  sessionVevo2LocalProfile:{checked:false},renderContextInput:{value:'120'},blendMarginInput:{value:'35'}};
const state={project:{project_id:'project_test',document_revision:2,
  history_state:{head_revision_id:'revision_a'},repairs:[]},timebaseReadiness:null,
  selectionSourceRole:'current_cover',selectionBinding:null,activeRepairId:null};
const selectionBindingMatchesProject=(binding,project)=>Boolean(binding &&
  binding.projectId===project.project_id && binding.documentRevision===project.document_revision);
const setBusy=()=>{},setStatus=()=>{},showToast=()=>{},handleError=e=>{throw e;};
const applyProject=p=>{state.project=p;};
const selectRepair=()=>{};
const calls=[];
const request=async (url,options)=>{calls.push({url,options});return {...state.project,repairs:[{repair_id:'repair_a'}]};};
(async()=>{
  await createRepair(true); assert.equal(calls.length,0);
  state.timebaseReadiness={timebase_compatible:false};
  await createRepair(true); assert.equal(calls.length,0);
  state.timebaseReadiness={timebase_compatible:true};
  state.selectionSourceRole='original_vocal';
  await createRepair(true); assert.equal(calls.length,0);
  state.selectionSourceRole='current_cover';
  state.selectionBinding={projectId:'project_test',documentRevision:2,
    headRevisionId:'revision_a',artifactId:'artifact_a',blobSha256:'a'.repeat(64)};
  await createRepair(true); assert.equal(calls.length,1);
  assert.equal(calls[0].options.json.require_timebase_compatible,true);
  assert.equal(calls[0].options.json.expected_document_revision,2);
  assert.equal(calls[0].options.json.expected_head_revision_id,'revision_a');
  assert.equal(calls[0].options.json.expected_current_cover_artifact_id,'artifact_a');
  assert.equal(calls[0].options.json.expected_current_cover_blob_sha256,'a'.repeat(64));
  assert.deepEqual(calls[0].options.json.spans,spans);
  assert.equal(Object.hasOwn(calls[0].options.json,'generation_profile'),false);
  await createRepair(false); assert.equal(calls.length,2);
  assert.equal(Object.hasOwn(calls[1].options.json,'require_timebase_compatible'),false);
  assert.equal(Object.hasOwn(calls[1].options.json,'generation_profile'),false);
  elements.sessionVevo2LocalProfile.checked=true;
  await createRepair(true); assert.equal(calls.length,3);
  assert.equal(calls[2].options.json.generation_profile,'vevo2_local');
  assert.deepEqual(calls[2].options.json.span_controls,{render_context_ms:120,blend_margin_ms:35});
  await createRepair(false); assert.equal(calls.length,4);
  assert.equal(Object.hasOwn(calls[3].options.json,'generation_profile'),false);
  elements.renderContextInput.value='';
  await createRepair(true); assert.equal(calls.length,4);
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + handler + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
