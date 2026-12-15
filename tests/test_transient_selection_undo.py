"""Local Repair selection undo must not consume Project history."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import unittest


APP = Path("src/vocal_repairer/static/app.js")


def run_node(source: str) -> None:
    result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + source],
                            capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise AssertionError(result.stderr)


class TransientSelectionUndoTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node required for UI state tests")
    def test_local_undo_escape_new_selection_and_project_fallback(self) -> None:
        app = APP.read_text(encoding="utf-8")
        blocks = (
            app[app.index("  function renderSelection("):app.index("  function updateControls(")]
            + app[app.index("  function beginSelectionDrag("):app.index("  function selectRepair(")]
            + app[app.index("  function hasTransientRepairSelection("):app.index("  function applySelectionInputs(")]
            + app[app.index("  async function moveHistory("):app.index("  async function exportFull(")]
            + app[app.index("  function spanPixelBounds("):app.index("  async function decodeAudioPeaks(")]
            + app[app.index("  function handleKeyboardShortcuts("):app.rindex("})();")]
        )
        harness = r'''
const assert=require('node:assert/strict');
const API='/api',MIN_DRAG_PIXELS=3,total=132300,width=1000;
class HTMLInputElement{} class HTMLSelectElement{} class HTMLTextAreaElement{}
const project={project_id:'project',document_revision:8,
  history_state:{head_revision_id:'head8',can_undo:true,can_redo:true},
  guide_alignment_offset_samples:6772,repairs:[{repair_id:'saved'}],
  tracks:{current_cover:{canonical_artifact_id:'cover'}},timeline:{end_sample:total}};
const canvas={dataset:{role:'current_cover'},getBoundingClientRect:()=>({left:0,width}),
  setPointerCapture(){},releasePointerCapture(){}};
const state={project,view:{zoom:77,startSample:30000,endSample:31719},
  selection:null,selectionSourceRole:null,selectionBinding:null,spanOverride:null,
  drag:null,alignmentEditMode:false,alignmentDrag:null,alignmentBusy:false,
  playheadSample:0,playing:false,activeRepairId:null,activeCandidateId:null,
  contextAudio:{kind:'context'},waveforms:new Map(),candidateWaveforms:new Map()};
const text=()=>({textContent:'',value:''});
const elements={semanticStartInput:text(),semanticEndInput:text(),selectionDuration:text(),
  selectionSamples:text(),semanticSpanValue:text(),blendSpanValue:text(),renderSpanValue:text(),
  inspectorStateBadge:{textContent:'',className:''},repairLabelInput:text(),targetTextInput:text(),
  timelineScroll:{value:'700'},undoButton:{disabled:false},redoButton:{disabled:false},
  newProjectDialog:{open:false}};
const timelineSampleCount=()=>total,clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const orderedSpan=(a,b)=>({start_sample:Math.min(a,b),end_sample:Math.max(a,b)});
const formatSpan=s=>`[${s.start_sample},${s.end_sample})`,
  formatDurationSamples=n=>`${n} samples`,spanLength=s=>s.end_sample-s.start_sample;
const computedSpans=()=>state.selection?{semantic_span:state.selection,
  blend_span:state.selection,render_span:state.selection}:null;
let paints=0,stops=0,contextClears=0;
const renderProject=()=>{paints++;renderSelection();};
const stopPlayback=()=>{stops++},clearContextAudio=()=>{contextClears++};
const currentCoverSelectionBinding=()=>({artifactId:'cover'});
const showToast=()=>{},setBusy=()=>{},loadProjectWaveforms=async()=>{};
const handleError=e=>{throw e;};
const statuses=[],setStatus=(text)=>statuses.push(text);
const requests=[];
async function request(path){requests.push(path);
  return {...state.project,document_revision:state.project.document_revision+1,
    history_state:{...state.project.history_state,head_revision_id:'head'+(state.project.document_revision+1)}};
}
const applyProject=p=>{state.project=p;};
const cancelAlignmentDrag=()=>{},leaveAlignmentEditMode=()=>{};
const updateTimeReadout=()=>{},drawPlayhead=()=>{};
const playFrom=()=>{};
const makeEvent=(sample,id)=>({currentTarget:canvas,clientX:sampleToX(sample,width),pointerId:id});
function drag(start,end,id){beginSelectionDrag(makeEvent(start,id));
  updateSelectionDrag(makeEvent(end,id));finishSelectionDrag({pointerId:id});}
(async()=>{
  drag(30300,30400,1);
  assert.deepEqual(state.selection,{start_sample:30300,end_sample:30400});
  assert.equal(state.selectionSourceRole,'current_cover');
  assert.equal(elements.selectionSamples.textContent,'[30300,30400)');
  const original=structuredClone(state.project),beforeView={...state.view},
    beforeScroll=elements.timelineScroll.value,beforePlayhead=state.playheadSample;
  await moveHistory('undo');
  assert.deepEqual(state.project,original);assert.equal(requests.length,0);
  assert.equal(state.selection,null);assert.equal(state.selectionBinding,null);
  assert.equal(state.spanOverride,null);assert.equal(state.selectionSourceRole,null);
  assert.equal(elements.selectionSamples.textContent,'[—, —)');
  assert.equal(elements.selectionDuration.textContent,'範囲をドラッグして選択');
  assert.equal(elements.semanticSpanValue.textContent,'[—, —)');
  assert.equal(elements.blendSpanValue.textContent,'[—, —)');
  assert.equal(elements.renderSpanValue.textContent,'[—, —)');
  assert.equal(elements.inspectorStateBadge.textContent,'範囲未選択');
  assert.equal(statuses.at(-1),'選択範囲を取り消しました。');
  assert.deepEqual(state.view,beforeView);assert.equal(elements.timelineScroll.value,beforeScroll);
  assert.equal(state.playheadSample,beforePlayhead);
  assert.equal(stops,0);assert.equal(contextClears,0);
  assert.equal(state.contextAudio.kind,'context');
  assert.equal(state.project.guide_alignment_offset_samples,6772);
  assert.equal(state.project.repairs.length,1);
  assert.equal(state.project.history_state.can_redo,true); // local clear did not touch redo
  drag(30600,30700,2);
  assert.deepEqual(state.selection,{start_sample:30600,end_sample:30700});
  let prevented=0;
  const escape=(target={})=>handleKeyboardShortcuts({key:'Escape',code:'Escape',target,
    preventDefault(){prevented++}});
  elements.newProjectDialog.open=true;escape();assert.ok(state.selection);
  elements.newProjectDialog.open=false;escape(new HTMLInputElement());assert.ok(state.selection);
  escape();assert.equal(prevented,1);assert.equal(state.selection,null);
  assert.equal(requests.length,0);assert.deepEqual(state.project,original);
  drag(30800,30900,3);assert.ok(state.selection);
  elements.undoButton.disabled=false;
  handleKeyboardShortcuts({key:'z',code:'KeyZ',ctrlKey:true,shiftKey:false,altKey:false,
    target:{},preventDefault(){prevented++}});
  assert.equal(state.selection,null);assert.equal(requests.length,0);
  assert.equal(prevented,2);
  await moveHistory('undo'); // no transient selection: original history route
  assert.deepEqual(requests,['/api/projects/project/history/undo']);
  assert.equal(state.project.document_revision,9);
  assert.equal(statuses.at(-1),'Project historyを移動しました。');
  assert.equal(state.project.guide_alignment_offset_samples,6772);
  await moveHistory('redo');
  assert.equal(requests.at(-1),'/api/projects/project/history/redo');
  state.selection={start_sample:31000,end_sample:31100};state.activeRepairId='saved';
  await moveHistory('undo'); // a persisted Repair selection is not local undo
  assert.equal(requests.at(-1),'/api/projects/project/history/undo');
  assert.equal(requests.length,3);
})().catch(e=>{console.error(e);process.exitCode=1});
'''
        run_node(blocks + harness)

    @unittest.skipUnless(shutil.which("node"), "Node required for button state tests")
    def test_undo_button_accepts_transient_selection_without_project_undo(self) -> None:
        app = APP.read_text(encoding="utf-8")
        controls = app[app.index("  function updateControls("):
                       app.index("  function resetVevo2Inputs(")]
        local = app[app.index("  function hasTransientRepairSelection("):
                    app.index("  function applySelectionInputs(")]
        harness = r'''
const assert=require('node:assert/strict');
const blank=()=>({disabled:false,classList:{toggle(){}},setAttribute(){},
  querySelector(){return {textContent:''}}});
const elements=new Proxy({}, {get(object,key){return object[key]??=(blank());}});
const document={querySelectorAll:()=>[]};
const state={token:'token',project:{history_state:{can_undo:false,can_redo:true},
  tracks:{current_cover:{}},adoptions:[]},selection:{start_sample:10,end_sample:20},
  activeRepairId:null,alignmentEditMode:false,view:{zoom:1,startSample:0,endSample:100},
  playing:false,contextBusy:false,auditionMode:'A'};
const timelineSampleCount=()=>100,maximumTimelineZoom=()=>16;
const activeCandidate=()=>null,playableSource=()=>null,
  isCandidateRejected=()=>false,isCandidateAdopted=()=>false,
  activeCandidateQualitySummaries=()=>[],candidateSelectionEligible=()=>false,
  activeRepairCandidates=()=>[],latestReview=()=>null,hasExportableRepairRegion=()=>false,
  selectionBindingMatchesProject=()=>true,auditionLabel=()=>'',renderVevo2=()=>{};
updateControls();
assert.equal(elements.undoButton.disabled,false); // history unavailable, local selection undo available
assert.equal(elements.redoButton.disabled,false);
state.selection=null;updateControls();
assert.equal(elements.undoButton.disabled,true);
assert.equal(elements.redoButton.disabled,false);
state.project.history_state.can_undo=true;updateControls();
assert.equal(elements.undoButton.disabled,false);
state.project.history_state.can_undo=false;
state.selection={start_sample:10,end_sample:20};state.activeRepairId='saved';updateControls();
assert.equal(elements.undoButton.disabled,true); // persisted Repair selection is not local state
state.activeRepairId=null;state.alignmentEditMode=true;updateControls();
assert.equal(elements.undoButton.disabled,true);
assert.equal(elements.redoButton.disabled,true);
'''
        run_node(controls + local + harness)


if __name__ == "__main__":
    unittest.main()
