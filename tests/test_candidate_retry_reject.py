from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import tempfile
import threading
import unittest
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

from vocal_repairer.audio import encode_pcm16_wav
from vocal_repairer.domain import validate_project_document
from vocal_repairer.errors import ConflictError, NotFoundError, ValidationError
from vocal_repairer.project_store import ProjectStore
from vocal_repairer.quality_workflow import CandidateEvaluationWorkflowService
from tests.helpers import constant_audio


class CandidateRejectTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = ProjectStore(self.root)
        project = self.store.create_project("reject v0", 48_000)
        self.project_id = project["project_id"]
        self.store.set_track(self.project_id, "original_vocal",
                             encode_pcm16_wav(constant_audio(48_000, 6_000, 500)), "guide.wav")
        self.store.set_track(self.project_id, "current_cover",
                             encode_pcm16_wav(constant_audio(48_000, 6_000, 300)), "target.wav")
        project = self.store.create_repair(self.project_id, {"spans": {
            "semantic_span": {"start_sample": 1_800, "end_sample": 2_300},
            "blend_span": {"start_sample": 1_500, "end_sample": 2_600},
            "render_span": {"start_sample": 1_000, "end_sample": 4_840},
        }})
        self.repair_id = project["repairs"][0]["repair_id"]

    def add_candidate(self, value: int = 1200) -> tuple[dict, str]:
        before = {item["candidate_id"] for item in self.store.get_project(self.project_id)["candidates"]}
        project = self.store.import_candidate(
            self.project_id, self.repair_id,
            encode_pcm16_wav(constant_audio(48_000, 3_840, value)), "candidate.wav")
        candidate_id = next(item["candidate_id"] for item in project["candidates"]
                            if item["candidate_id"] not in before)
        return project, candidate_id

    def reject(self, candidate_id: str, project: dict | None = None) -> dict:
        project = project or self.store.get_project(self.project_id)
        return self.store.reject_candidate(self.project_id, candidate_id, {
            "document_revision": project["document_revision"],
            "head_revision_id": project["history_state"]["head_revision_id"],
        })

    def test_reject_persists_undo_redo_preserves_candidate_audio_and_export(self) -> None:
        before, candidate_id = self.add_candidate()
        old_candidate = deepcopy(before["candidates"][0])
        artifact = deepcopy(before["artifacts"][old_candidate["artifact_id"]])
        clip = self.store.candidate_wav_bytes(self.project_id, candidate_id)
        export = self.store.export_full_wav(self.project_id)
        rejected = self.reject(candidate_id, before)
        self.assertEqual(rejected["document_revision"], before["document_revision"] + 1)
        self.assertNotEqual(rejected["history_state"]["head_revision_id"],
                            before["history_state"]["head_revision_id"])
        self.assertEqual(rejected["candidates"], before["candidates"])
        self.assertEqual(rejected["repairs"], before["repairs"])
        self.assertEqual(rejected["adoptions"], before["adoptions"])
        self.assertEqual(rejected["quality"], before["quality"])
        self.assertEqual(rejected["composite_repair_regions"], before["composite_repair_regions"])
        self.assertEqual(rejected["artifacts"][old_candidate["artifact_id"]], artifact)
        self.assertEqual([item["candidate_id"] for item in rejected["candidate_rejections"]], [candidate_id])
        self.assertEqual(self.store.candidate_wav_bytes(self.project_id, candidate_id), clip)
        self.assertEqual(self.store.export_full_wav(self.project_id), export)
        self.assertEqual(ProjectStore(self.root).get_project(self.project_id)["candidate_rejections"],
                         rejected["candidate_rejections"])
        context_a, _ = self.store.contextual_candidate_wav(
            self.project_id, candidate_id, "a",
            expected_document_revision=rejected["document_revision"],
            expected_head_revision_id=rejected["history_state"]["head_revision_id"])
        self.assertEqual(context_a, export)
        with self.assertRaises(ConflictError):
            self.store.contextual_candidate_wav(
                self.project_id, candidate_id, "b",
                expected_document_revision=rejected["document_revision"],
                expected_head_revision_id=rejected["history_state"]["head_revision_id"])
        with self.assertRaises(ConflictError):
            self.store.adopt_candidate(self.project_id, candidate_id)
        with self.assertRaises(ConflictError):
            self.store.cancel_draft_repair(self.project_id, self.repair_id, {
                "expected_document_revision": rejected["document_revision"],
                "expected_head_revision_id": rejected["history_state"]["head_revision_id"],
            })
        undone = self.store.undo(self.project_id)
        self.assertEqual(undone.get("candidate_rejections", []), [])
        self.assertEqual(self.store.candidate_wav_bytes(self.project_id, candidate_id), clip)
        redone = self.store.redo(self.project_id)
        self.assertEqual(redone["candidate_rejections"], rejected["candidate_rejections"])
        self.assertEqual(self.store.candidate_wav_bytes(self.project_id, candidate_id), clip)
        self.assertEqual(self.store.export_full_wav(self.project_id), export)

    def test_stale_duplicate_adopted_missing_and_invalid_rejections_are_closed(self) -> None:
        before, candidate_id = self.add_candidate()
        stale = deepcopy(before)
        stale["document_revision"] -= 1
        with self.assertRaises(ConflictError):
            self.reject(candidate_id, stale)
        stale = deepcopy(before)
        stale["history_state"]["head_revision_id"] = "revision_" + "0" * 32
        with self.assertRaises(ConflictError):
            self.reject(candidate_id, stale)
        with self.assertRaises(NotFoundError):
            self.reject("candidate_" + "0" * 32, before)
        self.assertEqual(self.store.get_project(self.project_id), before)
        rejected = self.reject(candidate_id, before)
        with self.assertRaises(ConflictError):
            self.reject(candidate_id, rejected)
        self.assertEqual(self.store.get_project(self.project_id), rejected)
        self.store.undo(self.project_id)
        adopted = self.store.adopt_candidate(self.project_id, candidate_id)
        with self.assertRaises(ConflictError):
            self.reject(candidate_id, adopted)
        self.assertEqual(self.store.get_project(self.project_id), adopted)

    def test_project_validation_rejects_unknown_duplicate_and_adopted_references(self) -> None:
        project, candidate_id = self.add_candidate()
        rejected = self.reject(candidate_id, project)
        duplicate = deepcopy(rejected)
        duplicate["candidate_rejections"].append(deepcopy(duplicate["candidate_rejections"][0]))
        with self.assertRaises(ValidationError):
            validate_project_document(duplicate)
        missing = deepcopy(rejected)
        missing["candidate_rejections"][0]["candidate_id"] = "candidate_" + "0" * 32
        with self.assertRaises(ValidationError):
            validate_project_document(missing)
        adopted = deepcopy(rejected)
        adopted["adoptions"].append({"adoption_id": "adoption_" + "0" * 32,
                                     "repair_id": self.repair_id, "candidate_id": candidate_id,
                                     "composition_policy": "single_candidate_blend_phase_1",
                                     "created_at": "2026-09-24T00:00:00Z"})
        with self.assertRaisesRegex(ValidationError, "rejected candidate cannot be adopted"):
            validate_project_document(adopted)

    def test_quality_finalization_cannot_adopt_rejected_candidate(self) -> None:
        project, candidate_id = self.add_candidate()
        rejected = self.reject(candidate_id, project)
        with patch("vocal_repairer.project_store._append_quality_records_to_project"):
            with self.assertRaisesRegex(ConflictError, "rejected Candidate"):
                self.store.finalize_quality_selection(
                    self.project_id, {"decisions": [{}]}, selected_candidate_id=candidate_id,
                    quality_decision_record_id="decision_" + "0" * 32,
                    expected_head_revision_id=rejected["history_state"]["head_revision_id"],
                    expected_document_revision=rejected["document_revision"])
        self.assertEqual(self.store.get_project(self.project_id), rejected)

    def test_quality_evidence_is_preserved_on_reject(self) -> None:
        self.add_candidate()
        CandidateEvaluationWorkflowService(self.store).evaluate_repair(self.project_id, self.repair_id)
        before = self.store.get_project(self.project_id)
        candidate_id = before["candidates"][0]["candidate_id"]
        rejected = self.reject(candidate_id, before)
        self.assertEqual(rejected["quality"], before["quality"])
        self.assertEqual(rejected["candidates"], before["candidates"])

    def test_concurrent_reject_and_adopt_cannot_both_commit(self) -> None:
        before, candidate_id = self.add_candidate()
        other = ProjectStore(self.root)
        barrier = threading.Barrier(2)

        def reject() -> str:
            barrier.wait(timeout=5)
            try:
                self.reject(candidate_id, before)
                return "rejected"
            except ConflictError:
                return "conflict"

        def adopt() -> str:
            barrier.wait(timeout=5)
            try:
                other.adopt_candidate(self.project_id, candidate_id)
                return "adopted"
            except ConflictError:
                return "conflict"

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(reject), pool.submit(adopt)]
            outcomes = [future.result(timeout=10) for future in results]
        self.assertIn("conflict", outcomes)
        self.assertEqual(len([item for item in outcomes if item != "conflict"]), 1)
        current = self.store.get_project(self.project_id)
        self.assertNotEqual(bool(current.get("candidate_rejections")), bool(current["adoptions"]))
        validate_project_document(current)

    def test_legacy_project_reads_without_revision_or_snapshot_rewrite(self) -> None:
        project, candidate_id = self.add_candidate()
        self.assertNotIn("candidate_rejections", project)
        snapshot = self.store._snapshot_path(self.project_id, project["history_state"]["head_revision_id"])
        old_bytes = snapshot.read_bytes()
        loaded = ProjectStore(self.root).get_project(self.project_id)
        self.assertEqual(loaded.get("candidate_rejections", []), [])
        self.assertEqual(loaded["document_revision"], project["document_revision"])
        self.assertEqual(loaded["history_state"]["head_revision_id"], project["history_state"]["head_revision_id"])
        self.assertEqual(snapshot.read_bytes(), old_bytes)
        self.assertEqual(len(loaded["candidates"]), 1)
        self.assertEqual(loaded["candidates"][0]["candidate_id"], candidate_id)


class CandidateRetryRejectUITests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node required for Candidate UI tests")
    def test_retry_label_is_local_vevo2_only_not_manual_candidate(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        block = app[app.index("  function renderRepairs() {"):app.index("  function renderCandidates() {")]
        harness = r'''
const assert=require('node:assert/strict');
const repair=id=>({repair_id:id,status:'draft',strategy:'voice_conversion',label:id,
  spans:{semantic_span:{start_sample:10,end_sample:20},render_span:{start_sample:0,end_sample:100}},
  guide_source:{resolved_audio_artifact_id:'guide',source_artifact_sha256:'g',
    source_time_map:{knots:[{project_sample:0,artifact_sample:0},{project_sample:100,artifact_sample:100}]}},
  base_current_cover_artifact_id:'base',base_current_cover_sha256:'b'});
const state={project:{repairs:[repair('manual'),repair('local'),repair('empty')],
  candidates:[{candidate_id:'m',repair_id:'manual',producer:{kind:'manual_import'}},
    {candidate_id:'l',repair_id:'local',producer:{kind:'adapter_generated',input_scope:'repair_render'}}],
  candidate_rejections:[{candidate_id:'l'}],adoptions:[],tracks:{current_cover:{canonical_artifact_id:'base'}},
  artifacts:{base:{blob_sha256:'b',audio:{sample_count:1000}},
    guide:{blob_sha256:'g',audio:{sample_count:1000}}},canonical_sample_rate:48000},
  activeRepairId:null,vevo2Enabled:true,vevo2Busy:false};
const element=()=>({items:[],append(...items){this.items.push(...items)},
  addEventListener(){},setAttribute(){},replaceChildren(...items){this.items=items}});
const document={createElement:element,createDocumentFragment:element};
const elements={repairCountBadge:element(),repairList:element()};
const formatSpan=span=>`[${span.start_sample},${span.end_sample})`;
const timelineSampleCount=()=>1000;
const canCancelDraftRepair=()=>false;
const selectRepair=()=>{},generateLocalVevo2Candidate=()=>{};
renderRepairs();
assert.deepEqual(elements.repairList.items[0].items.map(row=>row.items[1].textContent),
  ['Generate Candidate','Retry / Generate Another','Generate Candidate']);
delete state.project.repairs[1].guide_source.source_time_map;
renderRepairs();
assert.equal(elements.repairList.items[0].items[1].items.length,1); // Missing frozen mapping still blocks Retry.
'''
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + block + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node required for Candidate UI tests")
    def test_repair_local_numbering_rejected_actions_and_audition_b_label(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        conflict = app[app.index("  function candidateAdoptionConflictReason("):app.index("  function renderCandidates(")]
        row = app[app.index("  function renderCandidates() {"):app.index("  function renderQualityState() {")]
        display = app[app.index("  function candidateDisplayInfo("):app.index("  function makeQualityBadge(")]
        labels = app[app.index("  function renderAuditionLabels() {"):app.index("  function isCandidateAdopted(")]
        rejected = app[app.index("  function isCandidateRejected("):app.index("  function hasExportableRepairRegion(")]
        harness = r'''
const assert=require('node:assert/strict');
const candidates=['a','b','c'].map((id,i)=>({candidate_id:id,repair_id:'repair_one',
  artifact_id:'artifact_'+id,render_span:{start_sample:100+i*10,end_sample:200+i*10},
  producer:{kind:'adapter_generated'}}));
const state={project:{candidates,adoptions:[],candidate_rejections:[{candidate_id:'a'}],
  artifacts:{artifact_a:{blob_sha256:'same'},artifact_b:{blob_sha256:'same'},
    artifact_c:{blob_sha256:'different'}}},activeRepairId:'repair_one',activeCandidateId:'b',
  contextBusy:false,reviewMode:false};
const el=()=>({items:[],handlers:{},disabled:false,append(...items){this.items.push(...items)},
  classList:{add(){}},
  addEventListener(kind,fn){this.handlers[kind]=fn},setAttribute(){},
  replaceChildren(...items){this.items=items}});
const document={createElement:el,createDocumentFragment:el};
const elements={candidateCountBadge:el(),candidateList:el(),activeCandidateName:el(),
  candidateStatusLabel:el(),auditionALabel:el(),auditionBLabel:el()};
const activeRepairCandidates=()=>state.project.candidates.filter(c=>c.repair_id===state.activeRepairId);
const activeCandidateQualitySummaries=()=>[];
const candidateQualitySummary=()=>null;
const latestDecision=()=>null,latestReview=()=>null,reviewCandidateOrder=()=>[];
const blindLabel=()=> 'A',drawCandidatePreview=()=>{};
const isCandidateAdopted=id=>state.project.adoptions.some(a=>a.candidate_id===id);
const candidateSelectionEligible=id=>!isCandidateRejected(id);
const makeQualityBadge=(label,tone)=>({label,tone});
const calls=[];
const selectCandidate=async id=>{calls.push(['select',id]);state.activeCandidateId=id};
const playFrom=async sample=>calls.push(['clip',sample]);
const activateContext=async side=>calls.push(['context',side]);
const adoptCandidate=async()=>calls.push(['adopt',state.activeCandidateId]);
const rejectCandidate=id=>calls.push(['reject',id]);
(async()=>{
  renderCandidates();renderAuditionLabels();
  const rows=elements.candidateList.items[0].items;
  assert.equal(rows.length,3);
  assert.deepEqual(rows.map(row=>row.items[0].items[1].items[0].textContent),
    ['Generated Candidate 1','Generated Candidate 2','Generated Candidate 3']);
  assert.equal(elements.auditionBLabel.textContent,'Generated Candidate 2');
  assert.ok(rows[0].items[0].items[1].items[1].items.some(b=>b.label==='Rejected'));
  assert.ok(rows[1].items[0].items[1].items[1].items.some(b=>b.label==='同一音声'));
  const actions=row=>row.items[1].items;
  assert.deepEqual(actions(rows[0]).map(a=>[a.textContent,a.disabled]),
    [['候補だけ聴く',false],['Context A',false],['Context B',true],['音量を調整',true],['Adopt',true],['Reject',true]]);
  assert.deepEqual(actions(rows[1]).map(a=>[a.textContent,a.disabled]),
    [['候補だけ聴く',false],['Context A',false],['Context B',false],['音量を調整',false],['Adopt',false],['Reject',false]]);
  await actions(rows[0])[0].handlers.click();
  assert.deepEqual(calls.slice(-2),[['select','a'],['clip',100]]);
  actions(rows[1])[5].handlers.click();
  assert.deepEqual(calls.at(-1),['reject','b']);
  state.project.adoptions=[{candidate_id:'c',repair_id:'repair_one'}];
  renderCandidates();
  const adoptedRows=elements.candidateList.items[0].items;
  assert.deepEqual(actions(adoptedRows[2]).map(a=>[a.textContent,a.disabled]),
    [['候補だけ聴く',false],['Context A',false],['Context B',true],['音量を調整',true],['Adopt',true],['Reject',true]]);
})().catch(e=>{console.error(e);process.exitCode=1});
'''
        result = subprocess.run([shutil.which("node")], input="const t = text => text;\n" + conflict + row + display + labels + rejected + harness,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node required for Candidate UI tests")
    def test_retry_confirm_submits_once_and_failure_recovers_controls(self) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        handler = app[app.index("  async function generateLocalVevo2Candidate("):
                      app.index("  function openNewProjectDialog(")]
        harness = r'''
const assert=require('node:assert/strict');
const API='/api';
const repair={repair_id:'repair_test',label:'repair',spans:{render_span:{start_sample:0,end_sample:3840}}};
const project={project_id:'project_test',document_revision:3,
  history_state:{head_revision_id:'revision_test'},repairs:[repair],candidates:[{candidate_id:'one'}]};
const state={project,vevo2Enabled:true,vevo2Busy:false};
const events=[],requests=[];
let resolveRequest,fail=false;
const window={confirm(){events.push('confirm');return true;}};
const formatSpan=()=> '[0,3840)';
const setBusy=active=>events.push('busy:'+active);
const renderRepairs=()=>events.push('render');
const setStatus=message=>events.push('status:'+message);
const showToast=()=>events.push('toast');
const handleError=()=>events.push('error');
const applyProject=value=>{state.project=value;events.push('apply');};
const selectRepair=()=>events.push('selectRepair');
const selectCandidate=async id=>events.push('select:'+id);
const request=(url,options)=>{requests.push({url,options});
  if(fail)return Promise.reject(new Error('fake worker failure'));
  return new Promise(resolve=>{resolveRequest=resolve;});};
(async()=>{
  const first=generateLocalVevo2Candidate(repair.repair_id);
  await generateLocalVevo2Candidate(repair.repair_id); // second click while request is pending
  assert.equal(requests.length,1);
  assert.equal(state.vevo2Busy,true);
  assert.equal(requests[0].options.retried,true);
  assert.equal(requests[0].options.json.document_revision,3);
  resolveRequest({project:{...project,candidates:[...project.candidates,{candidate_id:'two'}]},candidate_id:'two'});
  await first;
  assert.equal(state.vevo2Busy,false);
  assert.deepEqual(state.project.candidates.map(item=>item.candidate_id),['one','two']);
  assert.ok(events.includes('select:two'));
  assert.ok(events.includes('busy:false'));
  const stable=state.project;
  fail=true;
  await generateLocalVevo2Candidate(repair.repair_id);
  assert.equal(requests.length,2);
  assert.equal(state.project,stable);
  assert.equal(state.vevo2Busy,false);
  assert.equal(events.at(-1),'render');
  assert.ok(events.includes('error'));
  assert.equal(events.filter(event=>event==='confirm').length,2);
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + handler + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
