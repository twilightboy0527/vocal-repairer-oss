"""ALIGN-3 frontend gesture and monitor-coordinate regression tests."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import unittest


ROOT = Path("src/vocal_repairer/static")
APP = ROOT / "app.js"


def run_node(source: str) -> None:
    # stdin avoids Windows' command-line limit without changing the JS harness.
    result = subprocess.run([shutil.which("node"), "-"], input="const t = text => text;\n" + source,
                            capture_output=True, text=True, encoding="utf-8", timeout=10)
    if result.returncode:
        raise AssertionError(result.stderr)


class AlignmentUiTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node required for alignment handoff tests")
    def test_confirm_auto_exits_with_deep_zoom_and_immediate_cover_selection(self) -> None:
        app = APP.read_text(encoding="utf-8")
        apply = app[app.index("  function applyProject("):
                    app.index("  async function loadTimebaseReadiness(")]
        binding = app[app.index("  function selectionBindingMatchesProject("):
                      app.index("  function committedAlignmentOffset(")]
        alignment = app[app.index("  function committedAlignmentOffset("):
                        app.index("  function beginSelectionDrag(")]
        selection = app[app.index("  function beginSelectionDrag("):
                        app.index("  function selectRepair(")]
        local_selection = app[app.index("  function hasTransientRepairSelection("):
                              app.index("  function applySelectionInputs(")]
        history = app[app.index("  async function moveHistory("):
                      app.index("  async function exportFull(")]
        view = app[app.index("  function timelineCanvasWidth("):
                   app.index("  function revealSpan(")]
        geometry = app[app.index("  function spanPixelBounds("):
                       app.index("  async function decodeAudioPeaks(")]
        harness = r'''
const assert=require('node:assert/strict');
const API='/api',PROJECT_STORAGE_KEY='test',MIN_DRAG_PIXELS=3;
const total=132300,width=1000,hash='a'.repeat(64),coverHash='b'.repeat(64);
const project={project_id:'p',document_revision:3,canonical_sample_rate:44100,
  guide_alignment_offset_samples:0,history_state:{head_revision_id:'h3'},repairs:[],candidates:[],
  timeline:{end_sample:total},
  tracks:{original_vocal:{canonical_artifact_id:'guide'},current_cover:{canonical_artifact_id:'cover'}},
  artifacts:{guide:{artifact_id:'guide',blob_sha256:hash,
      audio:{sample_count:total,sample_rate:44100,channels:1,sample_width_bytes:2}},
    cover:{artifact_id:'cover',blob_sha256:coverHash,
      audio:{sample_count:total,sample_rate:44100,channels:1,sample_width_bytes:2}}}};
const canvas={dataset:{role:'current_cover'},getBoundingClientRect:()=>({left:0,width}),
  setPointerCapture(){},releasePointerCapture(){}};
const grip={classList:{add(){},remove(){}},setPointerCapture(){},releasePointerCapture(){}};
const elements={canvases:new Map([['current_cover',canvas]]),projectSelect:{value:''},
  alignmentGrip:grip,alignmentBadge:{},alignmentExact:{},alignmentHelp:{},alignmentState:{},
  alignmentStart:{},alignmentConfirm:{},alignmentCancel:{},alignmentExit:{},
  alignmentSamples:{},alignmentApply:{},alignmentReset:{},repairLabelInput:{},targetTextInput:{},
  zoomRange:{value:'0'},zoomOutput:{},zoomInButton:{},zoomOutButton:{},
  timelineScroll:{value:'0'},viewStartLabel:{},viewEndLabel:{}};
const state={project,contextAudio:null,waveforms:new Map([['current_cover',
  {artifactId:'cover',blobSha256:coverHash,sampleCount:total}]]),
  candidateWaveforms:new Map(),waveformGeneration:0,readinessGeneration:0,
  alignmentEditMode:true,alignmentDraftOffsetSamples:321,alignmentConfirmed:false,
  alignmentBusy:false,alignmentDrag:null,drag:null,selection:null,selectionSourceRole:null,
  selectionBinding:null,spanOverride:null,activeRepairId:null,activeCandidateId:null,
  view:{zoom:77,startSample:60000,endSample:60000+Math.ceil(total/77)},playheadSample:60500};
const localStorage={setItem(){}},timelineSampleCount=()=>total;
const clamp=(n,lo,hi)=>Math.min(hi,Math.max(lo,n));
const formatShortTime=n=>String(n),formatSpan=s=>JSON.stringify(s),
  formatDurationSamples=n=>String(n),spanLength=s=>s.end_sample-s.start_sample;
const orderedSpan=(a,b)=>({start_sample:Math.min(a,b),end_sample:Math.max(a,b)});
const drawAll=()=>{},drawRuler=()=>{},drawWaveform=()=>{},drawPlayhead=()=>{},
  updateTimeReadout=()=>{},stopPlayback=()=>{},loadProjectWaveforms=()=>{},
  loadTimebaseReadiness=()=>{},showToast=()=>{};
const statuses=[],setStatus=message=>statuses.push(message);
const renderProject=()=>{renderAlignment();drawAll();};
const handleError=e=>{throw e;};
const setTimeout=()=>1,clearTimeout=()=>{};
const requests=[];
async function request(url,options){requests.push([url,options]);
  return {...project,guide_alignment_offset_samples:options.json.guide_alignment_offset_samples,
    document_revision:4,history_state:{head_revision_id:'h4'}};
}
(async()=>{
  updateViewBounds();renderAlignment();
  const before={...state.view},scroll=elements.timelineScroll.value,playhead=state.playheadSample;
  await submitAlignment(321);
  assert.equal(requests.length,1);
  assert.equal(requests[0][0],'/api/projects/p/alignment');
  assert.equal(state.project.document_revision,4);
  assert.equal(state.project.guide_alignment_offset_samples,321);
  assert.equal(state.alignmentEditMode,false);
  assert.equal(state.alignmentDraftOffsetSamples,null);
  assert.equal(state.alignmentConfirmed,false);
  assert.equal(state.alignmentDrag,null);
  assert.equal(elements.alignmentConfirm.hidden,true);
  assert.equal(elements.alignmentCancel.hidden,true);
  assert.deepEqual(state.view,before);
  assert.equal(elements.timelineScroll.value,scroll);
  assert.equal(state.playheadSample,playhead);
  assert.equal(state.project.repairs.length,0);
  assert.equal(monitorAlignmentOffsetSamples(),321); // normal Guide uses committed mapping
  const start=state.view.startSample+300,end=start+100;
  beginSelectionDrag({currentTarget:canvas,clientX:sampleToX(start,width),pointerId:1});
  updateSelectionDrag({clientX:sampleToX(end,width),pointerId:1});
  finishSelectionDrag({pointerId:1});
  assert.deepEqual(state.selection,{start_sample:start,end_sample:end});
  assert.equal(state.selectionSourceRole,'current_cover');
  assert.equal(state.selectionBinding.artifactId,'cover');
  assert.equal(state.project.repairs.length,0);
  const confirmed=structuredClone(state.project),beforeUndo={...state.view};
  await moveHistory('undo');
  assert.equal(requests.length,1); // only the successful Alignment POST
  assert.deepEqual(state.project,confirmed);
  assert.equal(state.project.guide_alignment_offset_samples,321);
  assert.equal(state.project.document_revision,4);
  assert.equal(state.project.history_state.head_revision_id,'h4');
  assert.equal(state.selection,null);
  assert.equal(statuses.at(-1),'選択範囲を取り消しました。');
  assert.deepEqual(state.view,beforeUndo);
  enterAlignmentEditMode();
  assert.equal(state.alignmentEditMode,true); // still possible before a Repair exists
  assert.equal(state.alignmentDraftOffsetSamples,321);
})().catch(e=>{console.error(e);process.exitCode=1});
'''
        run_node(apply + binding + alignment + selection + local_selection + history + view + geometry + harness)

    def test_dom_grip_controls_and_unique_ids(self) -> None:
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        css = (ROOT / "app.css").read_text(encoding="utf-8")
        ids = re.findall(r'\bid="([^"]+)"', html)
        self.assertEqual(len(ids), len(set(ids)))
        for name in ("alignmentGrip", "alignmentBadge", "alignmentExact", "alignmentSamples",
                     "alignmentSampleForm", "alignmentReset", "alignmentHelp", "alignmentState",
                     "alignmentStart", "alignmentConfirm", "alignmentCancel", "alignmentExit"):
            self.assertIn(name, ids)
        self.assertIn("cursor: grab", css)
        self.assertIn("cursor: grabbing", css)

    @unittest.skipUnless(shutil.which("node"), "Node required for gesture tests")
    def test_sticky_draft_multiple_drags_confirm_cancel_stale_and_selection(self) -> None:
        app = APP.read_text(encoding="utf-8")
        handlers = app[app.index("  function selectionBindingMatchesProject("):
                       app.index("  function selectRepair(")]
        pointer = app[app.index("  function sampleFromPointer("):
                      app.index("  async function decodeAudioPeaks(")]
        harness = r'''
const assert=require('node:assert/strict');
const API='/api', MIN_DRAG_PIXELS=3;
const hash='a'.repeat(64), coverHash='b'.repeat(64);
const project={project_id:'p',canonical_sample_rate:48000,guide_alignment_offset_samples:0,
  document_revision:3,history_state:{head_revision_id:'h3'},repairs:[],timeline:{end_sample:10000},
  tracks:{original_vocal:{canonical_artifact_id:'guide'},current_cover:{canonical_artifact_id:'cover'}},
  artifacts:{guide:{artifact_id:'guide',blob_sha256:hash,audio:{sample_count:10000,sample_rate:48000,channels:1,sample_width_bytes:2}},
    cover:{artifact_id:'cover',blob_sha256:coverHash,audio:{sample_count:10000,sample_rate:48000,channels:1,sample_width_bytes:2}}}};
const canvas={dataset:{role:'current_cover'},getBoundingClientRect:()=>({left:0,width:1000}),
  setPointerCapture(){},releasePointerCapture(){}};
const grip={disabled:false,title:'',classList:{value:new Set(),add(x){this.value.add(x)},remove(x){this.value.delete(x)}},
  setPointerCapture(){},releasePointerCapture(){}};
const elements={canvases:new Map([['current_cover',canvas]]),alignmentGrip:grip,
  alignmentBadge:{textContent:'',title:''},alignmentExact:{textContent:''},alignmentHelp:{textContent:''},
  alignmentState:{textContent:'',className:''},alignmentStart:{hidden:false,disabled:false},
  alignmentConfirm:{hidden:true,disabled:true},alignmentCancel:{hidden:true,disabled:true},
  alignmentExit:{hidden:true,disabled:true},alignmentSamples:{value:'0',disabled:false},
  alignmentApply:{disabled:false},alignmentReset:{disabled:true},
  repairLabelInput:{value:''},targetTextInput:{value:''}};
const state={project,waveforms:new Map([['current_cover',{artifactId:'cover',blobSha256:coverHash,sampleCount:10000}]]),
  view:{startSample:0,endSample:10000},alignmentDrag:null,alignmentBusy:false,
  alignmentEditMode:false,alignmentDraftOffsetSamples:null,alignmentConfirmed:false,
  selection:null,selectionSourceRole:null,selectionBinding:null,drag:null,
  activeRepairId:null,activeCandidateId:null,spanOverride:null,playheadSample:0};
const calls=[],paints=[],errors=[];
let fail=false,failureStatus=409;
const clamp=(value,min,max)=>Math.min(max,Math.max(min,Number(value)||0));
const timelineSampleCount=()=>10000;
const drawWaveform=role=>paints.push([role,role==='current_cover'&&state.alignmentEditMode?visualAlignmentOffsetSamples():0]);
const drawRuler=()=>{};
const drawAll=()=>drawWaveform('current_cover');
const renderProject=()=>{renderAlignment();drawAll();};
const stopPlayback=()=>{};
const setStatus=()=>{};
const showToast=()=>{};
const handleError=error=>errors.push(error);
let reloaded=0;
const loadProject=async()=>{reloaded++;leaveAlignmentEditMode(false);};
const orderedSpan=(a,b)=>({start_sample:Math.min(a,b),end_sample:Math.max(a,b)});
const formatSpan=s=>`[${s.start_sample},${s.end_sample})`;
const formatDurationSamples=n=>String(n);
const spanLength=s=>s.end_sample-s.start_sample;
const updateTimeReadout=()=>{},drawPlayhead=()=>{};
async function request(url,options){calls.push({url,options});
  if(fail){const e=new Error('save failed');e.status=failureStatus;throw e;}
  const next=JSON.parse(JSON.stringify(state.project));
  next.guide_alignment_offset_samples=options.json.guide_alignment_offset_samples;
  next.document_revision++;next.history_state.head_revision_id='h'+next.document_revision;
  return next;
}
const applyProject=(next,options={})=>{if(!options.preserveAlignmentEdit)leaveAlignmentEditMode(false);state.project=next;renderProject();};
const settle=()=>new Promise(resolve=>setImmediate(resolve));
const event=(x,id=1)=>({button:0,pointerId:id,clientX:x,preventDefault(){},stopPropagation(){}});
(async()=>{
  renderAlignment();assert.equal(grip.disabled,false);assert.equal(elements.alignmentReset.disabled,true);
  assert.equal(elements.alignmentExact.textContent,'0 samples');
  beginAlignmentDrag(event(100));updateAlignmentDrag(event(101));finishAlignmentDrag(event(101));await settle();
  assert.equal(calls.length,0);assert.equal(state.selection,null); // click only enters edit mode
  assert.equal(state.alignmentEditMode,true);
  beginAlignmentDrag(event(100));updateAlignmentDrag(event(120));
  assert.equal(state.alignmentDrag.previewOffsetSamples,216);
  assert.equal(state.project.guide_alignment_offset_samples,0); // transient only
  assert.equal(state.selection,null);assert.ok(grip.classList.value.has('is-grabbing'));
  finishAlignmentDrag(event(120));await settle();
  assert.equal(calls.length,0);assert.equal(state.project.guide_alignment_offset_samples,0);
  assert.equal(state.alignmentDraftOffsetSamples,216);
  assert.equal(elements.alignmentExact.textContent,'+216 samples');
  assert.equal(elements.alignmentState.textContent,'未確定');
  assert.equal(elements.alignmentConfirm.disabled,false);
  assert.equal(state.selection,null);assert.equal(grip.classList.value.has('is-grabbing'),false);
  beginAlignmentDrag(event(200));updateAlignmentDrag(event(190));finishAlignmentDrag(event(190));await settle();
  assert.equal(state.alignmentDraftOffsetSamples,108); // second drag starts at first draft
  assert.equal(calls.length,0);
  beginAlignmentDrag(event(100,10));updateAlignmentDrag(event(90,10));finishAlignmentDrag(event(90,10));
  assert.equal(state.alignmentDraftOffsetSamples,0); // 1x visual zero snap, exact integer
  assert.equal(elements.alignmentExact.textContent,'0 samples');
  assert.equal(elements.alignmentBadge.textContent,'位置: 0.000 ms');
  beginAlignmentDrag(event(100,11));updateAlignmentDrag(event(110,11));finishAlignmentDrag(event(110,11));
  assert.equal(state.alignmentDraftOffsetSamples,108); // escape zero beyond 6px
  beginSelectionDrag({currentTarget:canvas,clientX:45.28,pointerId:3});
  updateSelectionDrag(event(63.84,3));finishSelectionDrag(event(63.84,3));
  assert.equal(state.selection,null); // body selection disabled in edit mode
  assert.equal(calls.length,0);assert.equal(state.project.guide_alignment_offset_samples,0);
  state.view={startSample:5000,endSample:7500}; // 4x with nonzero horizontal scroll
  beginAlignmentDrag(event(100,4));updateAlignmentDrag(event(120,4));finishAlignmentDrag(event(120,4));await settle();
  assert.equal(state.alignmentDraftOffsetSamples,158);assert.equal(calls.length,0);
  assert.deepEqual(paints.filter(([role])=>role==='current_cover').at(-1),['current_cover',158]); // sticky
  beginAlignmentDrag(event(100,12));updateAlignmentDrag(event(37,12));finishAlignmentDrag(event(37,12));
  assert.equal(state.alignmentDraftOffsetSamples,0); // 4x snap with scrolled view
  beginAlignmentDrag(event(100,13));updateAlignmentDrag(event(110,13));finishAlignmentDrag(event(110,13));
  assert.equal(state.alignmentDraftOffsetSamples,25); // no nonzero snap or grid
  setAlignmentDraft(158);
  beginAlignmentDrag(event(100,6));updateAlignmentDrag(event(130,6));cancelAlignmentDrag();
  assert.equal(state.alignmentDrag,null);assert.equal(state.alignmentDraftOffsetSamples,158);
  elements.alignmentSamples.value='-20';applyAlignmentSamples({preventDefault(){}});await settle();
  assert.equal(state.alignmentDraftOffsetSamples,-20);assert.equal(calls.length,0);
  assert.equal(state.project.guide_alignment_offset_samples,0);
  const confirm=submitAlignment(state.alignmentDraftOffsetSamples);
  const duplicate=submitAlignment(state.alignmentDraftOffsetSamples);
  await Promise.all([confirm,duplicate]);
  assert.equal(calls.length,1);assert.equal(state.project.guide_alignment_offset_samples,-20);
  assert.equal(state.project.document_revision,4);assert.equal(state.alignmentEditMode,false);
  assert.equal(state.alignmentDraftOffsetSamples,null);assert.equal(state.alignmentConfirmed,false);
  assert.equal(elements.alignmentConfirm.hidden,true);assert.equal(elements.alignmentCancel.hidden,true);
  assert.equal(elements.alignmentState.textContent,'位置合わせを反映した修復表示');
  assert.equal(calls[0].options.json.expected_document_revision,3);
  assert.equal(calls[0].options.json.expected_head_revision_id,'h3');
  assert.equal(calls[0].options.json.expected_original_vocal_blob_sha256,hash);
  assert.equal(calls[0].options.json.expected_current_cover_blob_sha256,coverHash);
  assert.equal(calls[0].options.json.guide_alignment_offset_samples,-20);
  beginSelectionDrag({currentTarget:canvas,clientX:200,pointerId:5});
  updateSelectionDrag(event(400,5));finishSelectionDrag(event(400,5));
  assert.deepEqual(state.selection,{start_sample:5500,end_sample:6000});
  assert.equal(state.selectionSourceRole,'current_cover');
  assert.equal(state.selectionBinding.artifactId,'cover');
  assert.equal(state.project.repairs.length,0); // confirming alignment did not create a Repair
  enterAlignmentEditMode();assert.equal(state.alignmentEditMode,true);
  assert.equal(state.selection,null); // re-entry is still available before any Repair
  beginAlignmentDrag(event(100,14));updateAlignmentDrag(event(108,14));finishAlignmentDrag(event(108,14));
  assert.equal(state.alignmentDraftOffsetSamples,0); // 4x exact zero snap from committed -20
  assert.equal(elements.alignmentExact.textContent,'0 samples');
  assert.equal(calls.length,1); // zero button/numeric draft action does not save
  await submitAlignment(0);
  assert.equal(calls.length,2);assert.equal(state.project.guide_alignment_offset_samples,0);
  assert.equal(state.alignmentEditMode,false);assert.equal(state.alignmentDraftOffsetSamples,null);
  assert.equal(elements.alignmentBadge.textContent,'位置: 0.000 ms');
  enterAlignmentEditMode();setAlignmentDraft(125);
  assert.equal(state.alignmentDraftOffsetSamples,125);
  leaveAlignmentEditMode();assert.equal(state.alignmentEditMode,false);
  assert.equal(state.alignmentDraftOffsetSamples,null);assert.equal(calls.length,2);
  assert.equal(visualAlignmentOffsetSamples(),0); // cancel = committed visual representation
  enterAlignmentEditMode();setAlignmentDraft(50);fail=true;
  await submitAlignment(50);
  assert.equal(calls.length,3);assert.equal(errors.length,1);assert.equal(reloaded,1);
  assert.equal(state.alignmentEditMode,false);assert.equal(state.alignmentDraftOffsetSamples,null);
  enterAlignmentEditMode();setAlignmentDraft(70);failureStatus=0;
  await submitAlignment(70);
  assert.equal(calls.length,4);assert.equal(errors.length,2);
  assert.equal(state.alignmentEditMode,true);assert.equal(state.alignmentDraftOffsetSamples,70);
  assert.equal(state.project.guide_alignment_offset_samples,0); // network failure retains local draft
  beginSelectionDrag({currentTarget:canvas,clientX:200,pointerId:7});
  assert.equal(state.drag,null);assert.equal(state.selection,null);
  failureStatus=400;await submitAlignment(70);
  assert.equal(calls.length,5);assert.equal(errors.length,3);
  assert.equal(state.alignmentEditMode,true);assert.equal(state.alignmentDraftOffsetSamples,70);
  assert.equal(reloaded,1); // validation failure does not refresh or auto-exit
  leaveAlignmentEditMode();assert.equal(calls.length,5);
  fail=false;state.project.repairs=[{repair_id:'repair_1'}];renderAlignment();
  assert.equal(grip.disabled,true);assert.match(grip.title,/修復箇所/);
  beginAlignmentDrag(event(100,8));assert.equal(state.alignmentEditMode,false);
  assert.ok(paints.some(([role,offset])=>role==='current_cover'&&offset===216));
})().catch(e=>{console.error(e);process.exitCode=1});
'''
        run_node(handlers + pointer + harness)

    @unittest.skipUnless(shutil.which("node"), "Node required for edge geometry tests")
    def test_display_gutters_boundaries_shared_mapping_and_zero_highlight(self) -> None:
        app = APP.read_text(encoding="utf-8")
        drawing = app[app.index("  function drawTimelineGutters("):
                      app.index("  function drawTrackGrid(")]
        geometry = app[app.index("  function spanPixelBounds("):
                       app.index("  async function decodeAudioPeaks(")]
        harness = r'''
const assert=require('node:assert/strict');
const state={project:{canonical_sample_rate:44100,timeline:{end_sample:132300}},
  view:{startSample:0,endSample:132300},alignmentDrag:null,alignmentEditMode:false,
  alignmentDraftOffsetSamples:null};
const visualAlignmentOffsetSamples=()=>state.alignmentDrag?.previewOffsetSamples??state.alignmentDraftOffsetSamples??0;
const timelineSampleCount=()=>132300;
const clamp=(n,lo,hi)=>Math.min(hi,Math.max(lo,n));
const formatClock=n=>n.toFixed(3);
const rects=[],lines=[],labels=[];
const ctx={fillRect(...args){rects.push(args)},beginPath(){},moveTo(x){this.x=x},lineTo(){},
  stroke(){lines.push([this.x,this.strokeStyle,this.lineWidth])},fillText(...args){labels.push(args)}};
const cover={getBoundingClientRect:()=>({left:0,width:1000})};
assert.deepEqual(timelineCanvasGeometry(1000),{before:36,after:36,audioWidth:928});
assert.equal(sampleToX(0,1000),36);
assert.equal(sampleToX(66150,1000),500);
assert.equal(sampleToX(132300,1000),964);
assert.equal(sampleFromPointer({clientX:36},cover),0);
assert.equal(sampleFromPointer({clientX:500},cover),66150);
assert.equal(sampleFromPointer({clientX:964},cover),132300);
const fractionalCover={getBoundingClientRect:()=>({left:0,width:1000.4})};
assert.equal(sampleFromPointer({clientX:964},fractionalCover),132300); // CSS/bitmap width agree
assert.equal(sampleFromPointer({clientX:-100},cover),0);
assert.equal(sampleFromPointer({clientX:1100},cover),132300);
assert.equal(pointerInProjectAudio({clientX:5},cover),false);
assert.equal(pointerInProjectAudio({clientX:995},cover),false);
assert.equal(pointerInProjectAudio({clientX:36},cover),true);
drawTimelineGutters(ctx,1000,120);
assert.deepEqual(rects.map(r=>[r[0],r[2]]),[[0,36],[964,36]]);
drawProjectBoundaries(ctx,1000,120,true);
assert.deepEqual(lines.map(l=>l[0]),[36.5,964.5]);
assert.deepEqual(labels.map(l=>l[0]),['0:00.000','END 3.000']);
const normalColor=lines[0][1];
state.alignmentEditMode=true;state.alignmentDraftOffsetSamples=1000;
drawProjectBoundaries(ctx,1000,120);
assert.equal(lines.at(-1)[1],normalColor); // 1000 samples is farther than 6px
state.alignmentDraftOffsetSamples=0;
drawProjectBoundaries(ctx,1000,120);
assert.notEqual(lines.at(-2)[1],normalColor); // exact zero start guide highlighted
assert.equal(lines.at(-1)[1],normalColor); // END does not snap/highlight
drawClipExtent(ctx,1000,120,-200,132100,'current_cover');
assert.ok(rects.at(-1)[0]<36); // shifted clip start visibly enters the pre-roll
state.alignmentEditMode=false;
state.view={startSample:0,endSample:33075}; // 4x at project start
assert.deepEqual(timelineCanvasGeometry(1000),{before:36,after:0,audioWidth:964});
assert.equal(sampleToX(0,1000),36);
assert.equal(sampleFromPointer({clientX:36},cover),0);
state.alignmentEditMode=true;state.alignmentDraftOffsetSamples=0;
drawProjectBoundaries(ctx,1000,120);
assert.equal(lines.at(-1)[0],36.5);assert.notEqual(lines.at(-1)[1],normalColor);
state.view={startSample:50000,endSample:83075}; // 4x in the middle: no wasted gutter
assert.deepEqual(timelineCanvasGeometry(1000),{before:0,after:0,audioWidth:1000});
assert.equal(sampleFromPointer({clientX:500},cover),66538);
const boundaryCount=lines.length;drawProjectBoundaries(ctx,1000,120);
assert.equal(lines.length,boundaryCount); // project zero guide stays offscreen when scrolled away
state.view={startSample:99225,endSample:132300}; // 4x at project end
assert.deepEqual(timelineCanvasGeometry(1000),{before:0,after:36,audioWidth:964});
assert.equal(sampleToX(132300,1000),964);
assert.equal(sampleFromPointer({clientX:964},cover),132300);
'''
        run_node(drawing + geometry + harness)

    @unittest.skipUnless(shutil.which("node"), "Node required for gutter selection tests")
    def test_gutter_only_pointer_cannot_create_repair_selection(self) -> None:
        app = APP.read_text(encoding="utf-8")
        selection = app[app.index("  function beginSelectionDrag("):
                        app.index("  function selectRepair(")]
        geometry = app[app.index("  function spanPixelBounds("):
                       app.index("  async function decodeAudioPeaks(")]
        harness = r'''
const assert=require('node:assert/strict');
const MIN_DRAG_PIXELS=3;
const state={project:{tracks:{current_cover:{}},timeline:{end_sample:132300}},
  view:{startSample:0,endSample:132300},drag:null,selection:null,
  selectionSourceRole:null,activeRepairId:null,activeCandidateId:null,spanOverride:null};
const elements={repairLabelInput:{value:''},targetTextInput:{value:''}};
const timelineSampleCount=()=>132300;
const clamp=(n,lo,hi)=>Math.min(hi,Math.max(lo,n));
const canvas={dataset:{role:'current_cover'},getBoundingClientRect:()=>({left:0,width:1000}),
  setPointerCapture(){},releasePointerCapture(){}};
const currentCoverSelectionBinding=()=>({artifactId:'cover'});
const orderedSpan=(a,b)=>({start_sample:Math.min(a,b),end_sample:Math.max(a,b)});
const renderProject=()=>{},updateTimeReadout=()=>{},drawPlayhead=()=>{};
const showToast=()=>{},formatSpan=()=>'',formatDurationSamples=()=>'',spanLength=()=>0;
beginSelectionDrag({currentTarget:canvas,clientX:5,pointerId:1});
assert.equal(state.drag,null);assert.equal(state.selection,null);
beginSelectionDrag({currentTarget:canvas,clientX:995,pointerId:2});
assert.equal(state.drag,null);assert.equal(state.selection,null);
beginSelectionDrag({currentTarget:canvas,clientX:36,pointerId:3});
updateSelectionDrag({clientX:sampleToX(44100,1000),pointerId:3});
finishSelectionDrag({pointerId:3});
assert.deepEqual(state.selection,{start_sample:0,end_sample:44100});
assert.equal(state.selectionSourceRole,'current_cover');
state.selection=null;
beginSelectionDrag({currentTarget:canvas,clientX:964,pointerId:4});
updateSelectionDrag({clientX:sampleToX(88200,1000),pointerId:4});
finishSelectionDrag({pointerId:4});
assert.deepEqual(state.selection,{start_sample:88200,end_sample:132300});
assert.ok(state.selection.start_sample>=0&&state.selection.end_sample<=132300);
'''
        run_node(selection + geometry + harness)

    def test_ruler_waveforms_and_playhead_share_edge_geometry(self) -> None:
        app = APP.read_text(encoding="utf-8")
        self.assertIn("const projectSample = projectSampleFromX(x, width)", app)
        self.assertIn("drawProjectBoundaries(context, width, height, true)", app)
        self.assertIn("const x = sampleToX(state.playheadSample, width)", app)
        self.assertIn("const x = sampleToX(sample, width)", app)
        self.assertIn("const sample = projectSample + guideOffset - coverShift", app)
        self.assertIn('role === "original_vocal" && !state.alignmentEditMode', app)
        self.assertIn('role === "current_cover" && state.alignmentEditMode', app)
        self.assertIn("if (!pointerInProjectAudio(event, canvas)) return", app)

    @unittest.skipUnless(shutil.which("node"), "Node required for drawing tests")
    def test_cover_stays_shifted_after_release_until_mode_exit(self) -> None:
        app = APP.read_text(encoding="utf-8")
        drawing = app[app.index("  function drawWaveform("):
                      app.index("  function drawTimelineGutters(")]
        harness = r'''
const assert=require('node:assert/strict');
const peaks=Array.from({length:100},(_,i)=>[0,i===50?1:0]);
const waveforms=new Map([['original_vocal',{peaks,sampleCount:100}],
  ['current_cover',{peaks,sampleCount:100}]]);
const state={project:{guide_alignment_offset_samples:5},alignmentEditMode:false,
  alignmentDraftOffsetSamples:null,alignmentDrag:null,view:{startSample:0,endSample:100},waveforms};
const elements={canvases:new Map([['original_vocal',{}],['current_cover',{}]])};
const TRACKS=[{role:'original_vocal',color:'green'},{role:'current_cover',color:'purple'}];
const marks=[];
const context={beginPath(){},moveTo(x,y){if(y===11)marks.push(x)},lineTo(){},stroke(){},fillRect(){}};
const prepareCanvas=()=>({context,width:100,height:100});
const drawTrackGrid=()=>{},drawTimelineGutters=()=>{},drawSpanOverlays=()=>{};
const drawRepairMarkers=()=>{},drawProjectBoundaries=()=>{},drawClipExtent=()=>{};
const projectSampleFromX=x=>x;
const sampleToX=x=>x;
const clamp=(n,lo,hi)=>Math.min(hi,Math.max(lo,n));
const committedAlignmentOffset=()=>state.project.guide_alignment_offset_samples;
const visualAlignmentOffsetSamples=()=>state.alignmentDrag?.previewOffsetSamples??state.alignmentDraftOffsetSamples??committedAlignmentOffset();
const peakAt=role=>{marks.length=0;drawWaveform(role);assert.equal(marks.length,1);return marks[0]};
assert.equal(peakAt('original_vocal'),45.5);assert.equal(peakAt('current_cover'),50.5);
state.alignmentEditMode=true;state.alignmentDraftOffsetSamples=7;
assert.equal(peakAt('original_vocal'),50.5);assert.equal(peakAt('current_cover'),57.5);
state.alignmentDrag=null; // pointerup: draft stays
assert.equal(peakAt('current_cover'),57.5);
state.project.guide_alignment_offset_samples=7; // compare the two drawing representations
assert.equal(peakAt('current_cover'),57.5);
state.alignmentEditMode=false;state.alignmentDraftOffsetSamples=null; // normal display after exit
assert.equal(peakAt('original_vocal'),43.5);assert.equal(peakAt('current_cover'),50.5);
'''
        run_node(drawing + harness)

    @unittest.skipUnless(shutil.which("node"), "Node required for playback tests")
    def test_guide_monitor_uses_inverse_project_coordinate_and_overlap_bounds(self) -> None:
        app = APP.read_text(encoding="utf-8")
        functions = app[app.index("  function playbackRange("):
                        app.index("  function currentPlaybackSample(")]
        harness = r'''
const assert=require('node:assert/strict');
const state={project:{canonical_sample_rate:48000,guide_alignment_offset_samples:200,
  timeline:{end_sample:10000},tracks:{original_vocal:{canonical_artifact_id:'guide'}},
  artifacts:{guide:{audio:{sample_count:10000}}}},selection:null,
  alignmentEditMode:false,alignmentDraftOffsetSamples:null,alignmentDrag:null};
const committedAlignmentOffset=()=>state.project.guide_alignment_offset_samples;
const visualAlignmentOffsetSamples=()=>state.alignmentDrag?.previewOffsetSamples??state.alignmentDraftOffsetSamples??committedAlignmentOffset();
const monitorAlignmentOffsetSamples=()=>state.alignmentEditMode?visualAlignmentOffsetSamples():committedAlignmentOffset();
const timelineSampleCount=()=>10000;
const guide={kind:'track',role:'original_vocal'},cover={kind:'track',role:'current_cover'};
const candidate={kind:'candidate',candidate:{render_span:{start_sample:1000,end_sample:2000}}};
const context={kind:'context',render:{start_sample:1000,end_sample:2000}};
assert.deepEqual(playbackRange(guide),{start_sample:0,end_sample:9800});
assert.equal(projectSampleToAudioSeconds(300,guide),500/48000);
assert.equal(audioSecondsToProjectSample(500/48000,guide),300);
assert.equal(projectSampleToAudioSeconds(300,cover),300/48000);
assert.equal(audioSecondsToProjectSample(300/48000,cover),300);
state.alignmentEditMode=true;state.alignmentDraftOffsetSamples=300;
assert.deepEqual(playbackRange(guide),{start_sample:0,end_sample:9700});
assert.equal(projectSampleToAudioSeconds(300,guide),600/48000);
assert.equal(audioSecondsToProjectSample(600/48000,guide),300);
assert.equal(projectSampleToAudioSeconds(300,cover),300/48000);
state.alignmentEditMode=false;
assert.equal(projectSampleToAudioSeconds(1000,candidate),0);
assert.deepEqual(playbackRange(context),context.render);
state.project.guide_alignment_offset_samples=-200;
assert.deepEqual(playbackRange(guide),{start_sample:200,end_sample:10000});
assert.equal(projectSampleToAudioSeconds(300,guide),100/48000);
assert.equal(audioSecondsToProjectSample(100/48000,guide),300);
'''
        run_node(functions + harness)

    def test_single_static_grip_binding_and_snapshot_refresh_paths(self) -> None:
        app = APP.read_text(encoding="utf-8")
        binding = app[app.index("  function bindEvents("):
                      app.index("  function installResizeObserver(")]
        self.assertEqual(binding.count('alignmentGrip.addEventListener("pointerdown"'), 1)
        self.assertIn('window.addEventListener("blur", cancelAlignmentDrag)', binding)
        self.assertIn('leaveAlignmentEditMode(false);', app[app.index("  async function loadProject("):
                                                     app.index("  function renderProject(")])
        self.assertIn('if (!options.preserveAlignmentEdit) leaveAlignmentEditMode(false);', app)
        self.assertIn('if (state.alignmentEditMode) setAlignmentDraft(0);', binding)
        self.assertIn('alignmentSamples.addEventListener("change", applyAlignmentSamples)', binding)
        self.assertIn('elements.alignmentConfirm.addEventListener("click", () => submitAlignment(', binding)
        self.assertIn('state.alignmentEditMode || (!hasTransientRepairSelection() && !history.can_undo)', app)
        self.assertIn('if (!state.project || state.alignmentEditMode) return;', app)
        self.assertIn("renderAlignment();", app[app.index("  function renderProject("):
                                                  app.index("  function renderTrackStates(")])

    @unittest.skipUnless(shutil.which("node"), "Node required for snapshot tests")
    def test_project_refresh_cover_replacement_and_undo_discard_draft(self) -> None:
        app = APP.read_text(encoding="utf-8")
        functions = app[app.index("  function applyProject("):
                        app.index("  async function loadTimebaseReadiness(")]
        harness = r'''
const assert=require('node:assert/strict');
const PROJECT_STORAGE_KEY='test-project';
const initial={project_id:'p',guide_alignment_offset_samples:0,document_revision:1,
  tracks:{current_cover:{canonical_artifact_id:'c1'}},artifacts:{c1:{blob_sha256:'a'}},
  repairs:[],candidates:[],timeline:{end_sample:1000},history_state:{head_revision_id:'h1'}};
const state={project:initial,contextAudio:null,alignmentEditMode:true,alignmentDraftOffsetSamples:100,
  alignmentConfirmed:false,alignmentDrag:null,waveforms:new Map(),candidateWaveforms:new Map(),
  waveformGeneration:0,readinessGeneration:0,selection:null,selectionBinding:null,
  activeRepairId:null,activeCandidateId:null,reviewSelectionId:null,reviewMode:false,
  spanOverride:null,playheadSample:0,timebaseReadiness:null};
const elements={projectSelect:{value:''}};
const localStorage={setItem(){}};
const clamp=(v,lo,hi)=>Math.min(hi,Math.max(lo,v));
const timelineSampleCount=()=>1000;
const cancelAlignmentDrag=()=>{state.alignmentDrag=null;};
const leaveAlignmentEditMode=()=>{state.alignmentEditMode=false;state.alignmentDraftOffsetSamples=null;};
const contextBindingMatchesProject=()=>true;
const selectionBindingMatchesProject=()=>true;
const updateViewBounds=()=>{},renderProject=()=>{},loadProjectWaveforms=()=>{};
const loadTimebaseReadiness=()=>{};
const next={...initial,guide_alignment_offset_samples:-25,document_revision:2,
  history_state:{head_revision_id:'h2'}};
applyProject(next); // Undo/Redo-style server snapshot
assert.equal(state.alignmentEditMode,false);assert.equal(state.alignmentDraftOffsetSamples,null);
assert.equal(state.project.guide_alignment_offset_samples,-25);
state.alignmentEditMode=true;state.alignmentDraftOffsetSamples=80;
const replaced={...next,tracks:{current_cover:{canonical_artifact_id:'c2'}},
  artifacts:{...next.artifacts,c2:{blob_sha256:'b'}}};
applyProject(replaced); // source replacement
assert.equal(state.alignmentEditMode,false);assert.equal(state.alignmentDraftOffsetSamples,null);
state.alignmentEditMode=true;state.alignmentDraftOffsetSamples=90;
applyProject({...initial,project_id:'other'}); // project switch
assert.equal(state.alignmentEditMode,false);assert.equal(state.alignmentDraftOffsetSamples,null);
assert.equal(state.project.project_id,'other');
'''
        run_node(functions + harness)


if __name__ == "__main__":
    unittest.main()
