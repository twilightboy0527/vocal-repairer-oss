"""Recovery affordances must not bypass Cover binding or Composite adoption safety."""
from pathlib import Path
import shutil
import subprocess
import unittest

from tests import test_candidate_volume


APP = Path("src/vocal_repairer/static/app.js")


def block(start, end):
    source = APP.read_text(encoding="utf-8")
    return source[source.index(start):source.index(end)]


@unittest.skipUnless(shutil.which("node"), "Node required for UI recovery tests")
class RepairUiRecoveryTests(unittest.TestCase):
    run_candidate_list_scenario = test_candidate_volume.CandidateVolumeUiTests.run_candidate_list_scenario

    def run_node(self, source):
        result = subprocess.run([shutil.which("node")], input="const t = text => text;\n" + source, text=True,
                                capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_blend_only_overlap_allows_b_gain_and_explicit_adoption(self):
        self.run_candidate_list_scenario(r'''
state.project.candidates=[raw]; state.activeCandidateId=raw.candidate_id;
state.project.repairs=[
  {repair_id:'previous',label:'前の修復',spans:{
    semantic_span:{start_sample:10,end_sample:30},blend_span:{start_sample:5,end_sample:40}}},
  {repair_id:'repair_one',spans:{
    semantic_span:{start_sample:35,end_sample:60},blend_span:{start_sample:25,end_sample:70}}}];
state.project.composite_repair_regions=[{repair_ids:['previous','repair_one']}];
state.project.adoptions=[{repair_id:'previous',candidate_id:'adopted'}];
elements.contextAvailability=node();
const before=JSON.stringify(state.project);
renderCandidates();
const rowActions=actions(visible()[0]);
assert.equal(rowActions.find(a=>a.textContent==='候補だけ聴く').disabled,false);
assert.equal(rowActions.find(a=>a.textContent==='Context A').disabled,false);
for(const label of ['Context B','Adopt','音量を調整'])
  assert.equal(rowActions.find(a=>a.textContent===label).disabled,false,label);
assert.equal(rowActions.find(a=>a.textContent==='Context B').title,'');
assert.match(elements.contextAvailability.textContent,/両方を含む完成形/);
assert.equal(elements.contextAvailability.hidden,false);
await rowActions.find(a=>a.textContent==='候補だけ聴く').handlers.click();
await actions(visible()[0]).find(a=>a.textContent==='Context A').handlers.click();
assert.deepEqual(calls,[['select','raw'],['clip',10],['select','raw'],['context','a']]);
assert.equal(JSON.stringify(state.project),before);
''')

    def test_margin_adoption_requires_confirmation_and_sends_exact_snapshot_once(self):
        conflict = block("  function candidateAdoptionConflictReason(", "  function renderCandidates(")
        adopt = block("  async function adoptCandidate(", "  function resetCandidateVolume(")
        self.run_node(conflict + adopt + r'''
const assert=require('node:assert/strict'), API='/api';
const candidate={candidate_id:'new',repair_id:'r2'};
const project={project_id:'p',document_revision:8,history_state:{head_revision_id:'h8'},
 candidates:[candidate],repairs:[
 {repair_id:'r1',spans:{semantic_span:{start_sample:10,end_sample:20}}},
 {repair_id:'r2',spans:{semantic_span:{start_sample:21,end_sample:30}}}],
 adoptions:[{repair_id:'r1',candidate_id:'old'}],composite_repair_regions:[{repair_ids:['r1','r2']}]};
const state={project,activeCandidateId:'new'},activeCandidate=()=>candidate;
const calls=[],messages=[],setBusy=()=>{},setStatus=()=>{},applyProject=()=>{};
const handleError=e=>{throw e},showToast=(...m)=>messages.push(m);
let confirms=0,allow=false;
const window={confirm:text=>{++confirms;assert.match(text,/採用済み修復を残して/);return allow}};
const request=async(url,options)=>{calls.push({url,options});return project};
(async()=>{
 const before=JSON.stringify(project);
 await adoptCandidate();assert.equal(confirms,1);assert.equal(calls.length,0);
 allow=true;await adoptCandidate();assert.equal(confirms,2);assert.equal(calls.length,1);
 assert.equal(calls[0].url,'/api/projects/p/adoptions/new');
 assert.deepEqual(calls[0].options,{method:'POST',json:{document_revision:8,
   head_revision_id:'h8',resolve_margin_overlap:true}});
 assert.equal(JSON.stringify(project),before);
 project.repairs[1].spans.semantic_span.start_sample=19;
 await adoptCandidate();assert.equal(confirms,2);assert.equal(calls.length,1);
 assert.match(messages.at(-1)[0],/同時採用できません/);
})().catch(e=>{console.error(e);process.exitCode=1});
''')

    def test_conflict_uses_saved_composite_not_full_render_or_only_direct_overlap(self):
        self.run_candidate_list_scenario(r'''
state.project.candidates=[raw]; state.project.repairs=[{repair_id:'adopted',label:'離れた修復'}];
state.project.adoptions=[{repair_id:'adopted',candidate_id:'old'}];
state.project.composite_repair_regions=[{repair_ids:['adopted']},{repair_ids:['repair_one']}];
assert.equal(candidateAdoptionConflictReason('raw'),''); // Full render does not connect Regions.
state.project.composite_repair_regions=[{repair_ids:['adopted','bridge','repair_one']}];
assert.match(candidateAdoptionConflictReason('raw'),/離れた修復/); // Preserve transitive Region safety.
assert.equal(candidateAdoptionConflictReason('missing'),'');
state.project.adoptions=[{repair_id:'repair_one',candidate_id:'raw'}];
assert.equal(candidateAdoptionConflictReason('raw'),''); // Existing same-Repair guard handles this.
''')

    def test_overlap_context_preflight_does_not_request_replace_or_restart_audio(self):
        conflict = block("  function candidateAdoptionConflictReason(", "  function renderCandidates(")
        context = block("  function contextBindingMatchesProject(", "  async function playFrom(")
        self.run_node(conflict + context + r'''
const assert=require('node:assert/strict');
const project={candidates:[{candidate_id:'new',repair_id:'r2'}],
  repairs:[{repair_id:'r1',label:'採用済み'}],adoptions:[{repair_id:'r1',candidate_id:'old'}],
  composite_repair_regions:[{repair_ids:['r1','r2']}]};
const state={project,activeCandidateId:'new',contextBusy:false,playing:true};
const messages=[],setStatus=(text)=>messages.push(text);
const request=()=>{throw new Error('No HTTP request allowed for known conflict')};
const stopPlayback=()=>{throw new Error('Existing playback must not be stopped')};
const before=JSON.stringify(state);
(async()=>{
  await activateContext('b');
  assert.match(messages[0],/候補だけ聴く/);
  assert.equal(JSON.stringify(state),before);
})().catch(e=>{console.error(e);process.exitCode=1});
''')

    def test_explicit_same_time_transfer_keeps_samples_and_uses_existing_binding_path(self):
        reasons = block("  function sessionRepairUnavailableReason(", "  function resetVevo2Inputs(")
        numeric = block("  function applySelectionInputs(", "  function handleSpanControlChange(")
        self.run_node(reasons + numeric + r'''
const assert=require('node:assert/strict');
const project={tracks:{current_cover:{canonical_artifact_id:'cover'}}};
const span={start_sample:3933707,end_sample:4005077};
const state={project,selection:{...span},selectionSourceRole:'original_vocal',selectionBinding:null,
  activeRepairId:null,activeCandidateId:null,busyCount:0,alignmentEditMode:false,
  timebaseReadiness:{timebase_compatible:true},auditionMode:'contextB',contextAudio:{old:true}};
const elements={semanticStartInput:{value:''},semanticEndInput:{value:''}};
const timelineSampleCount=()=>14610000;
const currentCoverSelectionBinding=()=>({artifactId:'cover',revision:116,hash:'frozen-cover-hash'});
const selectionBindingMatchesProject=b=>b?.artifactId==='cover';
const showToast=()=>{throw new Error('Valid range must not be rejected')};
const setStatus=()=>{},renderProject=()=>{},renderSelection=()=>{};
let stopped=0;const stopPlayback=()=>{++stopped},clearContextAudio=()=>{state.contextAudio=null};
const before=JSON.stringify(project);
assert.equal(canUseSelectionForCurrentCover(),true);
assert.equal(sessionRepairNeedsWarning(),false); // A valid Guide selection is not an error.
assert.match(sessionRepairUnavailableReason(),/元ボーカル/);
assert.equal(state.selectionSourceRole,'original_vocal'); // Rendering never relabels a selection.
useSelectionForCurrentCover();
assert.deepEqual(state.selection,span);
assert.equal(state.selectionSourceRole,'current_cover');
assert.deepEqual(state.selectionBinding,currentCoverSelectionBinding());
assert.equal(state.auditionMode,'A');assert.equal(state.monitorRole,'current_cover');
assert.equal(state.contextAudio,null);assert.equal(stopped,1);
assert.equal(sessionRepairUnavailableReason(),'');
assert.equal(canUseSelectionForCurrentCover(),false);
assert.equal(JSON.stringify(project),before);
''')

    def test_transfer_never_rebinds_stale_cover_saved_repair_or_invalid_selection(self):
        reasons = block("  function sessionRepairUnavailableReason(", "  function resetVevo2Inputs(")
        self.run_node(reasons + r'''
const assert=require('node:assert/strict');
const state={project:{tracks:{current_cover:{}}},selection:{start_sample:10,end_sample:20},
  selectionSourceRole:'current_cover',selectionBinding:{stale:true},activeRepairId:null,
  busyCount:0,alignmentEditMode:false,timebaseReadiness:{timebase_compatible:true}};
const selectionBindingMatchesProject=()=>false,timelineSampleCount=()=>100;
const applySelectionInputs=()=>{throw new Error('Unsafe selection was rebound')};
const elements={},setStatus=()=>{};
const cases=[{}, {selectionSourceRole:'original_vocal',activeRepairId:'saved'},
  {selectionSourceRole:'original_vocal',alignmentEditMode:true},
  {selectionSourceRole:'original_vocal',selection:{start_sample:10,end_sample:101}},
  {selectionSourceRole:'original_vocal',selection:{start_sample:20,end_sample:10}},
  {selectionSourceRole:'original_vocal',selection:{start_sample:10.5,end_sample:20}},
  {selectionSourceRole:'original_vocal',timebaseReadiness:null},
  {selectionSourceRole:null}, {selectionSourceRole:'reference_voice'}];
const original=structuredClone(state);
for(const change of cases){
  Object.assign(state,structuredClone(original),change);
  const before=JSON.stringify(state);
  assert.equal(canUseSelectionForCurrentCover(),false);
  useSelectionForCurrentCover();
  assert.equal(JSON.stringify(state),before);
}
Object.assign(state,original);
assert.equal(sessionRepairNeedsWarning(),true);
state.selection=null;
assert.equal(sessionRepairNeedsWarning(),false);
state.selection={start_sample:10,end_sample:20};state.selectionSourceRole=null;state.activeRepairId='saved';
assert.match(sessionRepairUnavailableReason(),/保存済みの修復を確認中/);
assert.ok(!sessionRepairUnavailableReason().includes('選択元の記録なし'));
assert.equal(sessionRepairNeedsWarning(),false);
''')

    def test_failed_context_request_does_not_poison_the_next_cover_drag(self):
        context = block("  function contextBindingMatchesProject(", "  async function playFrom(")
        conflict = block("  function candidateAdoptionConflictReason(", "  function renderCandidates(")
        selection = block("  function beginSelectionDrag(", "  function selectRepair(")
        reasons = block("  function sessionRepairUnavailableReason(", "  function resetVevo2Inputs(")
        self.run_node(conflict + context + selection + reasons + r'''
const assert=require('node:assert/strict'),API='/api',MIN_DRAG_PIXELS=3;
const project={project_id:'p',document_revision:1,history_state:{head_revision_id:'h'},
  tracks:{current_cover:{}},candidates:[{candidate_id:'c',repair_id:'r'}],adoptions:[],
  repairs:[{repair_id:'r',spans:{render_span:{start_sample:10,end_sample:80}}}]};
const state={project,activeCandidateId:'c',activeRepairId:'r',contextBusy:false,
  auditionMode:'A',playing:false,playbackGeneration:0,alignmentEditMode:false,
  timebaseReadiness:{timebase_compatible:true},selection:{start_sample:20,end_sample:40},
  selectionSourceRole:'original_vocal',selectionBinding:null};
const activeCandidate=()=>project.candidates[0],currentPlaybackSample=()=>20;
const isCandidateRejected=()=>false,isCandidateAdopted=()=>false,activeCandidateQualitySummaries=()=>[];
const stopPlayback=()=>{state.playing=false;++state.playbackGeneration};
const renderProject=()=>{},renderCandidates=()=>{},updateControls=()=>{},showToast=()=>{};
const setStatus=()=>{},formatSpan=()=>'',formatDurationSamples=()=>'',spanLength=s=>s.end_sample-s.start_sample;
const errors=[],handleError=e=>errors.push(e);
const elements={repairLabelInput:{value:''},targetTextInput:{value:''}};
class ApiError extends Error{}
const request=async url=>{if(url==='/api/projects/p')return project;throw new ApiError('audio unavailable')};
const currentCoverSelectionBinding=()=>({valid:true});
const selectionBindingMatchesProject=b=>b?.valid===true;
const timelineSampleCount=()=>100,pointerInProjectAudio=()=>true,sampleFromPointer=e=>e.clientX;
const orderedSpan=(a,b)=>({start_sample:Math.min(a,b),end_sample:Math.max(a,b)});
const canvas={dataset:{role:'current_cover'},setPointerCapture(){},releasePointerCapture(){}};
(async()=>{
  const before=JSON.stringify(project);
  await activateContext('a');
  assert.equal(errors.length,1);assert.equal(state.contextBusy,false);
  state.auditionMode='contextB';state.contextAudio={old:true}; // An earlier successful audition window.
  beginSelectionDrag({currentTarget:canvas,clientX:30,pointerId:1,button:0});
  updateSelectionDrag({currentTarget:canvas,clientX:60,pointerId:1,buttons:1});
  finishSelectionDrag({currentTarget:canvas,clientX:60,pointerId:1});
  assert.equal(state.selectionSourceRole,'current_cover');
  assert.equal(state.activeRepairId,null);assert.equal(state.activeCandidateId,null);
  assert.deepEqual(state.selection,{start_sample:30,end_sample:60});
  assert.equal(state.auditionMode,'A');assert.equal(state.monitorRole,'current_cover');
  assert.equal(state.contextAudio,null);
  assert.equal(sessionRepairUnavailableReason(),'');
  assert.equal(JSON.stringify(project),before);
})().catch(e=>{console.error(e);process.exitCode=1});
''')


if __name__ == "__main__":
    unittest.main()
