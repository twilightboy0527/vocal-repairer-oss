"""Frontend-only precision zoom and shared sample-coordinate regressions."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import unittest


APP = Path("src/vocal_repairer/static/app.js")
HTML = Path("src/vocal_repairer/static/index.html")


def run_node(source: str) -> None:
    result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + source],
                            capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise AssertionError(result.stderr)


def view_and_geometry(app: str) -> str:
    return (app[app.index("  function timelineCanvasWidth("):app.index("  function revealSpan(")]
            + app[app.index("  function spanPixelBounds("):app.index("  async function decodeAudioPeaks(")])


class PrecisionZoomTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node required for selection tests")
    def test_deep_zoom_scroll_selection_keeps_project_samples_and_cover_binding(self) -> None:
        app = APP.read_text(encoding="utf-8")
        binding = app[app.index("  function selectionBindingMatchesProject("):
                      app.index("  function committedAlignmentOffset(")]
        selection = app[app.index("  function beginSelectionDrag("):
                        app.index("  function selectRepair(")]
        harness = r'''
const assert=require('node:assert/strict');
const total=1000000,width=1000,hash='a'.repeat(64),MIN_DRAG_PIXELS=3;
const artifact={artifact_id:'cover',blob_sha256:hash,audio:{sample_count:total}};
const project={project_id:'project',document_revision:5,history_state:{head_revision_id:'head'},
  tracks:{current_cover:{canonical_artifact_id:'cover'}},artifacts:{cover:artifact},
  timeline:{end_sample:total}};
const canvas={dataset:{role:'current_cover'},getBoundingClientRect:()=>({left:0,width}),
  setPointerCapture(){},releasePointerCapture(){}};
const original={...canvas,dataset:{role:'original_vocal'}};
const state={project,waveforms:new Map([['current_cover',
  {artifactId:'cover',blobSha256:hash,sampleCount:total}]]),
  view:{zoom:1,startSample:0,endSample:total},selection:null,alignmentEditMode:false,
  playheadSample:0};
const elements={canvases:new Map([['current_cover',canvas],['original_vocal',original]]),
  zoomRange:{value:'1'},zoomOutput:{},zoomInButton:{},zoomOutButton:{},timelineScroll:{value:'0'},
  viewStartLabel:{},viewEndLabel:{},repairLabelInput:{},targetTextInput:{}};
const timelineSampleCount=()=>total,clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const formatShortTime=n=>String(n),formatSpan=s=>JSON.stringify(s),
  formatDurationSamples=n=>String(n),spanLength=s=>s.end_sample-s.start_sample;
const orderedSpan=(a,b)=>({start_sample:Math.min(a,b),end_sample:Math.max(a,b)});
const drawAll=()=>{},renderProject=()=>{},loadProjectWaveforms=()=>{},showToast=()=>{};
const setTimeout=()=>1,clearTimeout=()=>{};
updateViewBounds();
for(const zoom of [1,4,1000]){
  if(zoom!==1) zoomAround(zoom,420150,sampleToX(420150,width),width);
  const start=state.view.startSample+Math.floor((state.view.endSample-state.view.startSample)*0.4);
  const end=start+Math.max(80,Math.floor((state.view.endSample-state.view.startSample)*0.08));
  const a=sampleToX(start,width),b=sampleToX(end,width);
  beginSelectionDrag({currentTarget:canvas,clientX:a,pointerId:zoom});
  updateSelectionDrag({clientX:b,pointerId:zoom});finishSelectionDrag({pointerId:zoom});
  assert.deepEqual(state.selection,{start_sample:start,end_sample:end});
  assert.equal(state.selectionSourceRole,'current_cover');
  assert.equal(state.selectionBinding.artifactId,'cover');
  assert.equal(sampleFromPointer({clientX:a},original),start); // shared project window
}
const saved={...state.selection};
zoomByStep(1/1.5);assert.deepEqual(state.selection,saved);
zoomAround(1000,420150,sampleToX(420150,width),width);
elements.timelineScroll.value='700';changeTimelineScroll();
const p=state.view.startSample+400,q=p+80;
beginSelectionDrag({currentTarget:canvas,clientX:sampleToX(p,width),pointerId:2000});
updateSelectionDrag({clientX:sampleToX(q,width),pointerId:2000});finishSelectionDrag({pointerId:2000});
assert.deepEqual(state.selection,{start_sample:p,end_sample:q});
assert.equal(sampleFromPointer({clientX:sampleToX(p,width)},original),p);
'''
        run_node(view_and_geometry(app) + binding + selection + harness)

    @unittest.skipUnless(shutil.which("node"), "Node required for alignment tests")
    def test_alignment_draft_drag_and_zero_snap_after_zoom(self) -> None:
        app = APP.read_text(encoding="utf-8")
        alignment_drag = app[app.index("  function beginAlignmentDrag("):
                             app.index("  async function submitAlignment(")]
        harness = r'''
const assert=require('node:assert/strict');
const total=1000000,width=1000,MIN_DRAG_PIXELS=3;
const canvas={getBoundingClientRect:()=>({left:0,width})};
const grip={classList:{add(){},remove(){}},setPointerCapture(){},releasePointerCapture(){}};
const state={project:{timeline:{end_sample:total}},view:{zoom:1,startSample:0,endSample:total},
  alignmentEditMode:true,alignmentDraftOffsetSamples:400,alignmentConfirmed:false};
const elements={canvases:new Map([['current_cover',canvas]]),alignmentGrip:grip,
  zoomRange:{value:'1'},zoomOutput:{},zoomInButton:{},zoomOutButton:{},timelineScroll:{value:'0'},
  viewStartLabel:{},viewEndLabel:{}};
const timelineSampleCount=()=>total,clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const formatShortTime=n=>String(n),setTimeout=()=>1,clearTimeout=()=>{};
const drawAll=()=>{},drawRuler=()=>{},drawWaveform=()=>{},renderAlignment=()=>{},
  loadProjectWaveforms=()=>{},stopPlayback=()=>{};
const cancelAlignmentDrag=()=>{state.alignmentDrag=null;};
const alignmentAvailability=()=>({enabled:true,coverCount:total,originalCount:total});
updateViewBounds();
zoomAround(1000,500000,sampleToX(500000,width),width);
assert.equal(state.alignmentEditMode,true);
assert.equal(state.alignmentDraftOffsetSamples,400);
const event={button:0,pointerId:1,clientX:600,preventDefault(){},stopPropagation(){}};
beginAlignmentDrag(event);
assert.equal(state.alignmentDrag.viewLength,1000);
assert.equal(state.alignmentDrag.canvasWidth,1000);
updateAlignmentDrag({...event,clientX:210});
assert.equal(state.alignmentDrag.previewOffsetSamples,10);
updateAlignmentDrag({...event,clientX:202});
assert.equal(state.alignmentDrag.previewOffsetSamples,0);
finishAlignmentDrag({...event,clientX:202});
assert.equal(state.alignmentDraftOffsetSamples,0);
assert.equal(state.alignmentEditMode,true);
zoomByStep(1/1.5);
assert.equal(state.alignmentDraftOffsetSamples,0);
'''
        run_node(view_and_geometry(app) + alignment_drag + harness)

    @unittest.skipUnless(shutil.which("node"), "Node required for view math")
    def test_fit_buttons_wheel_anchor_limits_and_shared_view(self) -> None:
        app = APP.read_text(encoding="utf-8")
        harness = r'''
const assert=require('node:assert/strict');
const total=132300,width=1000.4;
const canvas={getBoundingClientRect:()=>({left:200,width})};
const state={project:{timeline:{end_sample:total}},view:{zoom:1,startSample:0,endSample:total},
  playheadSample:50000,selection:{start_sample:70000,end_sample:70100},
  alignmentEditMode:true,alignmentDraftOffsetSamples:321,alignmentConfirmed:false};
const elements={canvases:new Map([['current_cover',canvas]]),zoomRange:{value:'1'},zoomOutput:{textContent:''},
  zoomInButton:{disabled:false},zoomOutButton:{disabled:true},
  timelineScroll:{value:'0',disabled:true},viewStartLabel:{textContent:''},viewEndLabel:{textContent:''}};
const timelineSampleCount=()=>total;
const clamp=(n,lo,hi)=>Math.min(hi,Math.max(lo,n));
const formatShortTime=n=>String(n);
let draws=0,refreshes=0;
const drawAll=()=>{draws++},loadProjectWaveforms=()=>{refreshes++};
const setTimeout=()=>1,clearTimeout=()=>{};
updateViewBounds();
assert.deepEqual([state.view.startSample,state.view.endSample],[0,total]);
assert.deepEqual(timelineCanvasGeometry(width),{before:36,after:36,audioWidth:928});
assert.equal(elements.timelineScroll.disabled,true);
assert.equal(elements.zoomOutButton.disabled,true);
const preserved={playhead:state.playheadSample,selection:{...state.selection},draft:state.alignmentDraftOffsetSamples};
const x=543.4;
const p=Math.round(projectSampleFromX(x,width));
let prevented=0;
const wheel={ctrlKey:true,deltaY:-100,deltaMode:0,clientX:200+x,currentTarget:canvas,
  preventDefault(){prevented++}};
zoomFromWheel(wheel);
assert.equal(prevented,1);
assert.ok(state.view.endSample-state.view.startSample<total);
assert.ok(Math.abs(projectSampleFromX(x,width)-p)<=1);
assert.equal(elements.timelineScroll.disabled,false);
assert.equal(state.alignmentDraftOffsetSamples,preserved.draft);
assert.deepEqual(state.selection,preserved.selection);
assert.equal(state.playheadSample,preserved.playhead);
const before=state.view.endSample-state.view.startSample;
zoomByStep(1.5);
assert.ok(state.view.endSample-state.view.startSample<before);
const afterIn=state.view.endSample-state.view.startSample;
zoomByStep(1/1.5);
assert.ok(state.view.endSample-state.view.startSample>afterIn);
zoomAround(1000,50000,sampleToX(50000,width),width);
assert.equal(state.view.zoom,maximumTimelineZoom());
assert.ok(state.view.endSample-state.view.startSample>=Math.ceil(width)-1);
assert.equal(elements.zoomInButton.disabled,true);
const deep=state.view.endSample-state.view.startSample;
elements.timelineScroll.value='700';changeTimelineScroll();
assert.equal(state.view.endSample-state.view.startSample,deep);
assert.ok(state.view.startSample>0);
assert.equal(projectSampleFromX(sampleToX(state.view.startSample+300,width),width),state.view.startSample+300);
assert.equal(state.alignmentDraftOffsetSamples,preserved.draft);
fitTimeline();
assert.deepEqual([state.view.startSample,state.view.endSample],[0,total]);
assert.deepEqual(timelineCanvasGeometry(width),{before:36,after:36,audioWidth:928});
assert.equal(elements.timelineScroll.disabled,true);
assert.equal(elements.zoomOutButton.disabled,true);
assert.deepEqual(state.selection,preserved.selection);
assert.equal(state.playheadSample,preserved.playhead);
assert.equal(state.alignmentDraftOffsetSamples,preserved.draft);
assert.equal(refreshes,0); // redraw is immediate; waveform fetch is debounced
assert.ok(draws>=5);
const noCtrl={...wheel,ctrlKey:false,preventDefault(){throw Error('ordinary wheel intercepted')}};
zoomFromWheel(noCtrl);
'''
        run_node(view_and_geometry(app) + harness)

    @unittest.skipUnless(shutil.which("node"), "Node required for anchor tests")
    def test_pointer_anchor_with_fractional_canvas_and_project_edges(self) -> None:
        app = APP.read_text(encoding="utf-8")
        harness = r'''
const assert=require('node:assert/strict');
const total=8820000,width=1366.4;
const canvas={getBoundingClientRect:()=>({left:0,width})};
const state={project:{timeline:{end_sample:total}},view:{zoom:1,startSample:0,endSample:total}};
const elements={canvases:new Map([['current_cover',canvas]]),zoomRange:{value:'1'},zoomOutput:{textContent:''},
  zoomInButton:{},zoomOutButton:{},timelineScroll:{},viewStartLabel:{},viewEndLabel:{}};
const timelineSampleCount=()=>total;
const clamp=(n,lo,hi)=>Math.min(hi,Math.max(lo,n));
const formatShortTime=n=>String(n);
const drawAll=()=>{},loadProjectWaveforms=()=>{};
const setTimeout=()=>1,clearTimeout=()=>{};
updateViewBounds();
elements.zoomRange.value='0.25';changeZoom();
assert.ok(Math.abs(state.view.zoom-Math.pow(maximumTimelineZoom(),0.25))<1e-9);
assert.ok(state.view.zoom>1 && state.view.zoom<maximumTimelineZoom());
for(const x of [36,180.5,542.25,1000.3,Math.round(width)-36]){
  fitTimeline();
  const p=Math.round(projectSampleFromX(x,width));
  zoomAround(1.5,p,x,width);
  assert.ok(Math.abs(projectSampleFromX(x,width)-p)<=1,
    `anchor drift at x=${x}: ${projectSampleFromX(x,width)-p}`);
}
fitTimeline();
for(let step=0;step<20;step++){
  const x=542.25,p=Math.round(projectSampleFromX(x,width));
  zoomFromWheel({ctrlKey:true,deltaY:-100,deltaMode:0,clientX:x,
    currentTarget:canvas,preventDefault(){}});
  assert.ok(Math.abs(projectSampleFromX(x,width)-p)<=1,
    `wheel anchor drift at step=${step}`);
}
fitTimeline();
zoomAround(2000,4410000,650,width); // deep interior
const x=371.2,p=Math.round(projectSampleFromX(x,width));
zoomAround(state.view.zoom*1.5,p,x,width);
assert.ok(Math.abs(projectSampleFromX(x,width)-p)<=1);
// Boundary gutters remain display-only and match both inverse mappings.
fitTimeline();zoomAround(4,0,36,width);
assert.equal(state.view.startSample,0);
assert.equal(sampleToX(0,width),36);
assert.equal(sampleFromPointer({clientX:36},canvas),0);
fitTimeline();zoomAround(4,total,Math.round(width)-36,width);
assert.equal(state.view.endSample,total);
assert.equal(sampleToX(total,width),Math.round(width)-36);
assert.equal(sampleFromPointer({clientX:Math.round(width)-36},canvas),total);
assert.equal(pointerInProjectAudio({clientX:0},canvas),true); // end view has no pre-roll
assert.equal(sampleFromPointer({clientX:width+100},canvas),total);
'''
        run_node(view_and_geometry(app) + harness)

    @unittest.skipUnless(shutil.which("node"), "Node required for timeline tests")
    def test_zoom_selection_and_tick_precision(self) -> None:
        app = APP.read_text(encoding="utf-8")
        ticks = app[app.index("  function timelineTicks("):app.index("  function drawRuler(")]
        labels = app[app.index("  function formatClock("):app.index("  function safeDownloadName(")]
        run_node(view_and_geometry(app) + ticks + labels + r'''
const assert=require("node:assert/strict"), total=48000*120, width=1000;
const state={project:{canonical_sample_rate:48000},view:{zoom:1,startSample:0,endSample:total},
  selection:null,playheadSample:35};
const elements={zoomRange:{},zoomOutput:{},timelineScroll:{},viewStartLabel:{},viewEndLabel:{}};
const timelineSampleCount=()=>total, clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const drawAll=()=>{},setTimeout=()=>1,clearTimeout=()=>{};
fitSelection();
assert.equal(state.view.zoom,1);
for (const start of [0,48000*60-20,total-40]) {
  state.selection=Object.freeze({start_sample:start,end_sample:start+40});
  fitSelection();
  assert.equal(state.view.endSample-state.view.startSample,width);
  assert.ok(state.view.startSample<=start && state.view.endSample>=start+40);
  assert.equal(state.playheadSample,35);
  const ticks=timelineTicks(width);
  const labels=ticks.map(t=>formatRulerTime(t.seconds,t.step));
  assert.ok(ticks.length>3);
  assert.equal(new Set(labels).size,labels.length);
  assert.ok(labels.every(label=>!label.includes(':60')));
}
assert.equal(formatClock(59.99999),'01:00.000');
state.selection={start_sample:300000,end_sample:400000};
fitSelection();
assert.equal(state.view.startSample,275000);
assert.equal(state.view.endSample,425000);
''')

    @unittest.skipUnless(shutil.which("node"), "Node required for waveform tests")
    def test_waveform_cache_reuses_detail_and_ignores_stale_errors(self) -> None:
        app = APP.read_text(encoding="utf-8")
        load = app[app.index("  async function loadWaveform("):app.index("  function selectionBindingMatchesProject(")]
        run_node(load + r'''
const assert=require("node:assert/strict"),MAX_WAVEFORM_POINTS=10000,API='/api';
const elements={canvases:new Map()},role='current_cover';
const artifact={blob_sha256:'a',audio:{sample_count:12000}};
const state={waveformGeneration:1,view:{zoom:20},waveforms:new Map(),
  project:{project_id:'p',tracks:{[role]:{canonical_artifact_id:'c'}},artifacts:{c:artifact}}};
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v)),normalizePeaks=p=>p;
const drawAll=()=>{},updateViewBounds=()=>{},trackLabel=r=>r;
let calls=0,errors=0,fail;
const handleError=()=>errors++;
const request=async()=>{
  calls++;
  if(calls===3) return new Promise((_,reject)=>{fail=reject;});
  return {artifact_id:'c',blob_sha256:artifact.blob_sha256,sample_count:12000,peaks:Array(10000)};
};
(async()=>{
  await loadWaveform(role);
  state.view.zoom=1;
  await loadWaveform(role);
  assert.equal(calls,1);
  artifact.blob_sha256='b';
  await loadWaveform(role);
  assert.equal(calls,2);
  assert.equal(state.waveforms.get(role).blobSha256,'b');
  state.waveforms.clear();
  const old=loadWaveform(role);
  await loadWaveform(role,++state.waveformGeneration);
  fail(new Error("stale"));
  await old;
  assert.equal(errors,0);
  assert.equal(state.waveforms.get(role).blobSha256,'b');
})().catch(e=>{console.error(e);process.exitCode=1;});
''')

    def test_controls_event_scope_and_no_audio_mutation(self) -> None:
        app = APP.read_text(encoding="utf-8")
        html = HTML.read_text(encoding="utf-8")
        ids = re.findall(r'\bid="([^"]+)"', html)
        self.assertEqual(len(ids), len(set(ids)))
        for name in ("zoomInButton", "zoomOutButton", "fitSelectionButton", "fitButton", "zoomRange"):
            self.assertIn(name, ids)
        binding = app[app.index("  function bindEvents("):app.index("  function installResizeObserver(")]
        self.assertEqual(binding.count('zoomInButton.addEventListener("click"'), 1)
        self.assertEqual(binding.count('zoomOutButton.addEventListener("click"'), 1)
        self.assertEqual(binding.count('canvas.addEventListener("wheel", zoomFromWheel'), 1)
        self.assertIn("[elements.rulerCanvas, ...elements.canvases.values()]", binding)
        zoom = app[app.index("  function timelineCanvasWidth("):app.index("  function revealSpan(")]
        for forbidden in ("stopPlayback(", "playFrom(", "switchAudition(", "activateContext("):
            self.assertNotIn(forbidden, zoom)


if __name__ == "__main__":
    unittest.main()
