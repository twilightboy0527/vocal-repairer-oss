"""Waveform clicks must seek the media, not only move the drawn playhead."""
from pathlib import Path
import shutil
import subprocess
import unittest


@unittest.skipUnless(shutil.which("node"), "Node required for playback UI tests")
class WaveformSeekTests(unittest.TestCase):
    def run_flow(self, flow: str) -> None:
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        blocks = (
            app[app.index("  function beginSelectionDrag("):app.index("  function selectRepair(")]
            + app[app.index("  function clearSelection("):app.index("  function applySelectionInputs(")]
            + app[app.index("  function clearContextAudio("):app.index("  async function activateContext(")]
            + app[app.index("  async function playFrom("):app.index("  function waitForAudioMetadata(")]
            + app[app.index("  function waitForAudioMetadata("):app.index("  function timelineCanvasWidth(")]
            + app[app.index("  function timelineCanvasWidth("):app.index("  function revealSpan(")]
            + app[app.index("  function drawRepairMarkers("):app.index("  function drawRuler(")]
            + app[app.index("  function spanPixelBounds("):app.index("  async function decodeAudioPeaks(")]
        )
        harness = r'''
const assert=require('node:assert/strict');
const API='/api',MIN_DRAG_PIXELS=3,total=480000,rate=48000,width=1000;
const candidate={candidate_id:'candidate',render_span:{start_sample:100000,end_sample:200000}};
const project={project_id:'project',document_revision:8,
  history_state:{head_revision_id:'head8'},canonical_sample_rate:rate,
  guide_alignment_offset_samples:4800,repairs:[],candidates:[candidate],adoptions:[],
  tracks:{current_cover:{canonical_artifact_id:'cover'},original_vocal:{canonical_artifact_id:'guide'}},
  artifacts:{guide:{audio:{sample_count:total}}}};
const state={project,view:{zoom:1,startSample:0,endSample:total},
  activeRepairId:null,activeCandidateId:null,selection:null,selectionSourceRole:null,
  selectionBinding:null,spanOverride:null,alignmentEditMode:false,drag:null,
  auditionMode:'A',monitorRole:'current_cover',contextAudio:null,playheadSample:0,playbackStartSample:0,
  audio:null,playing:false,playbackGeneration:0,playbackAbort:null,animationFrame:0};
const elements={repairLabelInput:{value:''},targetTextInput:{value:''},
  zoomRange:{value:'0'},zoomOutput:{textContent:''},zoomInButton:{},zoomOutButton:{},
  timelineScroll:{value:'0',disabled:true},viewStartLabel:{},viewEndLabel:{}};
const canvas={dataset:{role:'current_cover'},getBoundingClientRect:()=>({left:40,width}),
  setPointerCapture(){},releasePointerCapture(){}};
elements.canvases=new Map([['current_cover',canvas]]);
const timelineSampleCount=()=>total,monitorAlignmentOffsetSamples=()=>4800;
const clamp=(value,lo,hi)=>Math.max(lo,Math.min(hi,value));
const orderedSpan=(a,b)=>({start_sample:Math.min(a,b),end_sample:Math.max(a,b)});
const currentCoverSelectionBinding=()=>({artifactId:'cover'});
const contextBindingMatchesProject=()=>true;
const activeCandidate=()=>state.activeCandidateId?candidate:null;
const updateControls=()=>{},updateTimeReadout=()=>{},drawPlayhead=()=>{},renderProject=()=>{};
const drawnViews=[];
const drawAll=()=>drawnViews.push({...state.view}),loadProjectWaveforms=()=>{};
const formatShortTime=sample=>String(sample),setTimeout=()=>1,clearTimeout=()=>{};
const showToast=()=>{},formatSpan=()=>'',formatDurationSamples=()=>'';
const revoked=[];const URL={revokeObjectURL(url){revoked.push(url)}};
const spanLength=span=>span.end_sample-span.start_sample;
const activeRepairNumbers=()=>new Map(project.repairs.map((repair,i)=>[repair.repair_id,i+1]));
const requestAnimationFrame=()=>1,cancelAnimationFrame=()=>{},$=()=>({pause(){}});
const setStatus=()=>{},auditionLabel=()=>state.auditionMode,errors=[];
const handleError=error=>errors.push(error);
const media=[];
class FakeAudio {
  constructor(url){this.url=url;this.readyState=0;this.seeking=false;this.handlers=new Map();
    this.playCalls=0;this.removed=false;this.paused=true;this.ended=false;media.push(this);}
  addEventListener(name,fn){const set=this.handlers.get(name)||new Set();set.add(fn);this.handlers.set(name,set);}
  removeEventListener(name,fn){this.handlers.get(name)?.delete(fn);}
  emit(name){for(const fn of [...(this.handlers.get(name)||[])])fn();}
  load(){if(!this.removed)queueMicrotask(()=>{this.readyState=1;this.emit('loadedmetadata');});}
  removeAttribute(){this.removed=true;}
  pause(){this.paused=true;}
  set currentTime(value){this.time=value;this.seeking=true;
    queueMicrotask(()=>{this.seeking=false;this.emit('seeked');});}
  get currentTime(){return this.time||0;}
  async play(){assert.equal(this.seeking,false);this.paused=false;++this.playCalls;}
}
const Audio=FakeAudio;
const pointer=(sample,id)=>({currentTarget:canvas,clientX:40+sampleToX(sample,width),pointerId:id});
function click(sample,id=1){beginSelectionDrag(pointer(sample,id));finishSelectionDrag({pointerId:id});}
const flush=async()=>{for(let i=0;i<12;i++)await Promise.resolve();};
const original=JSON.stringify(project);
'''
        script = blocks + harness + "\n(async()=>{\n" + flow + r'''
assert.equal(JSON.stringify(project),original);
assert.deepEqual(errors,[]);
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run([shutil.which("node"), "-e", "const t = text => text;\n" + script],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_stopped_click_clears_old_range_and_play_starts_at_clicked_sample(self):
        self.run_flow(r'''
state.selection={start_sample:100000,end_sample:110000};
state.activeRepairId='saved';state.activeCandidateId='candidate';
state.spanOverride={semantic_span:state.selection};
click(48000);
assert.equal(state.playheadSample,48000);
assert.equal(state.selection,null);assert.equal(state.spanOverride,null);
assert.equal(state.activeRepairId,null);assert.equal(state.activeCandidateId,null);
assert.equal(media.length,0);assert.equal(state.playing,false);
await playFrom(state.playheadSample);
assert.equal(state.audio.currentTime,1);
assert.equal(state.playheadSample,48000);assert.equal(state.playing,true);
assert.equal(state.playbackEndSample,total);
''')

    def test_playing_click_seeks_existing_media_and_replaces_pending_old_start(self):
        self.run_flow(r'''
await playFrom(200000);
const active=state.audio;
click(24000);
assert.equal(state.audio,active);assert.equal(media.length,1);
assert.equal(active.currentTime,0.5);assert.equal(active.playCalls,1);
assert.equal(active.paused,false);assert.equal(state.playing,true);
updatePlaybackFrame();assert.equal(state.playheadSample,24000);
stopPlayback(false);
const pending=playFrom(300000);
const abandoned=state.audio;
click(96000);
await pending;await flush();
assert.notEqual(state.audio,abandoned);assert.equal(abandoned.playCalls,0);
assert.equal(state.audio.playCalls,1);assert.equal(state.audio.currentTime,2);
assert.equal(state.playheadSample,96000);assert.equal(state.playing,true);
''')

    def test_stop_and_replay_return_to_clicked_start_not_playback_progress(self):
        self.run_flow(r'''
click(48000);await playFrom(state.playheadSample);
state.audio.currentTime=2.5;await flush();updatePlaybackFrame();
assert.equal(state.playheadSample,120000);assert.equal(state.playbackStartSample,48000);
stopPlayback(true);assert.equal(state.playheadSample,48000);assert.equal(state.playing,false);
await playFrom(state.playheadSample);assert.equal(state.audio.currentTime,1);
click(96000);assert.equal(state.playbackStartSample,96000);
state.audio.currentTime=3;await flush();updatePlaybackFrame();
stopPlayback(true);assert.equal(state.playheadSample,96000);
await playFrom(state.playheadSample);assert.equal(state.audio.currentTime,2);
''')

    def test_click_outside_clip_or_context_exits_window_while_stopped(self):
        self.run_flow(r'''
for (const mode of ['B','contextA','contextB']) {
  state.activeCandidateId='candidate';state.activeRepairId='repair';
  state.selection={start_sample:110000,end_sample:130000};
  state.spanOverride={semantic_span:{...state.selection}};
  state.contextAudio=mode==='B'?null:{candidateId:'candidate',
    render:{...candidate.render_span},aUrl:'a',bUrl:'b'};
  state.auditionMode=mode;
  click(336000);
  assert.equal(state.auditionMode,'A');assert.equal(state.playheadSample,336000);
  assert.equal(state.playbackStartSample,336000);assert.equal(state.selection,null);
  assert.equal(state.activeRepairId,null);assert.equal(state.activeCandidateId,null);
  assert.equal(state.spanOverride,null);assert.equal(state.contextAudio,null);
  assert.equal(state.playing,false);assert.equal(state.audio,null);
  await playFrom(state.playheadSample);
  assert.equal(state.audio.url,'/api/projects/project/audio/current_cover');
  assert.equal(state.audio.currentTime,7);assert.equal(state.playbackEndSample,total);
  stopPlayback(true);assert.equal(state.playheadSample,336000);
}
assert.deepEqual(revoked,['a','b','a','b']);
''')

    def test_click_outside_clip_or_context_switches_media_and_keeps_playing(self):
        self.run_flow(r'''
for (const mode of ['B','contextA','contextB']) {
  state.activeCandidateId='candidate';state.activeRepairId='repair';
  state.selection={start_sample:110000,end_sample:130000};
  state.contextAudio=mode==='B'?null:{candidateId:'candidate',
    render:{...candidate.render_span},aUrl:'a',bUrl:'b'};
  state.auditionMode=mode;
  await playFrom(120000);const old=state.audio;
  click(336000);await flush();
  assert.equal(state.auditionMode,'A');assert.notEqual(state.audio,old);
  assert.equal(old.paused,true);assert.equal(old.removed,true);
  assert.equal(state.audio.url,'/api/projects/project/audio/current_cover');
  assert.equal(state.audio.currentTime,7);assert.equal(state.audio.playCalls,1);
  assert.equal(state.playing,true);assert.equal(state.playbackEndSample,total);
  state.audio.currentTime=8;await flush();updatePlaybackFrame();
  assert.equal(state.playheadSample,384000);assert.equal(state.playing,true);
  stopPlayback(true);assert.equal(state.playheadSample,336000);
}
// A pending contextual load is aborted too, rather than winning after the click.
state.activeCandidateId='candidate';state.auditionMode='contextA';
state.contextAudio={candidateId:'candidate',render:{...candidate.render_span},aUrl:'a',bUrl:'b'};
const pending=playFrom(120000),abandoned=state.audio;
click(336000);await pending;await flush();
assert.equal(abandoned.playCalls,0);assert.equal(state.auditionMode,'A');
assert.equal(state.audio.currentTime,7);assert.equal(state.audio.playCalls,1);
''')

    def test_repeat_anchor_keeps_candidate_context_selection_and_guide_windows(self):
        self.run_flow(r'''
state.selection={start_sample:60000,end_sample:90000};
await playFrom(65000);state.audio.currentTime=80000/rate;await flush();updatePlaybackFrame();
stopPlayback(true);assert.equal(state.playheadSample,65000);
assert.deepEqual(state.selection,{start_sample:60000,end_sample:90000});
state.selection=null;state.activeCandidateId='candidate';state.auditionMode='B';
await playFrom(120000);state.audio.currentTime=90000/rate;await flush();updatePlaybackFrame();
stopPlayback(true);assert.equal(state.playheadSample,120000);
await playFrom(state.playheadSample);assert.equal(state.audio.currentTime,20000/rate);
state.audio.currentTime=100000/rate;await flush();updatePlaybackFrame();
assert.equal(state.playing,false);assert.equal(state.playheadSample,120000);
state.contextAudio={candidateId:'candidate',render:{...candidate.render_span},aUrl:'a',bUrl:'b'};
state.auditionMode='contextA';await playFrom(130000);
state.audio.currentTime=190000/rate;await flush();updatePlaybackFrame();
stopPlayback(true);assert.equal(state.playheadSample,130000);
state.auditionMode='track';state.monitorRole='original_vocal';
await playFrom(72000);state.audio.currentTime=(96000+4800)/rate;await flush();updatePlaybackFrame();
stopPlayback(true);assert.equal(state.playheadSample,72000);
await playFrom(state.playheadSample);assert.equal(state.audio.currentTime,(72000+4800)/rate);
''')

    def test_user_transport_stop_resets_but_internal_stop_preserves_position(self):
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        click_handler = app[app.index('    elements.playButton.addEventListener("click", () => {'):
                            app.index('    elements.auditionAButton.addEventListener')]
        space_handler = app[app.index('    if (event.code === "Space"'):
                            app.index('    if ((event.ctrlKey || event.metaKey)',
                                      app.index('    if (event.code === "Space"'))]
        for handler in (click_handler, space_handler):
            self.assertIn("if (state.playing) stopPlayback(true)", handler)
            self.assertIn("else playFrom(state.playheadSample)", handler)
        self.run_flow(r'''
await playFrom(48000);state.audio.currentTime=2;await flush();updatePlaybackFrame();
stopPlayback(false);assert.equal(state.playheadSample,96000);
assert.equal(state.playbackStartSample,48000);
''')

    def test_zoomed_playback_pages_at_right_edge_without_seeking_or_changing_zoom(self):
        self.run_flow(r'''
for (const zoom of [2,4,8,16,128]) {
  state.view={zoom,startSample:0,endSample:Math.ceil(total/zoom)};
  updateViewBounds();drawnViews.length=0;
  const length=state.view.endSample;
  await playFrom(1000);const audio=state.audio;
  audio.currentTime=(length-1)/rate;await flush();updatePlaybackFrame();
  assert.equal(state.view.startSample,0);assert.equal(drawnViews.length,0);
  audio.currentTime=length/rate;await flush();updatePlaybackFrame();
  assert.deepEqual(state.view,{zoom,startSample:length,endSample:Math.min(total,2*length)});
  assert.equal(drawnViews.length,1);assert.deepEqual(drawnViews[0],state.view);
  assert.equal(elements.timelineScroll.disabled,false);
  assert.equal(elements.viewStartLabel.textContent,String(length));
  assert.equal(elements.viewEndLabel.textContent,String(state.view.endSample));
  assert.equal(elements.timelineScroll.value,String(Math.round(length/(total-length)*1000)));
  assert.equal(state.audio,audio);assert.equal(audio.playCalls,1);
  assert.equal(audio.currentTime,length/rate);assert.equal(state.playbackStartSample,1000);
  updatePlaybackFrame();assert.equal(drawnViews.length,1);
  stopPlayback(false);
}
''')

    def test_follow_keeps_project_coordinates_selection_and_all_audition_windows(self):
        self.run_flow(r'''
for (const mode of ['A','B','contextA','contextB','track']) {
  state.view={zoom:16,startSample:0,endSample:30000};
  state.activeRepairId='repair';state.activeCandidateId='candidate';
  state.selection={start_sample:110000,end_sample:190000};
  state.selectionSourceRole='current_cover';state.selectionBinding={artifactId:'cover'};
  state.spanOverride={semantic_span:{...state.selection}};
  state.contextAudio={candidateId:'candidate',render:{...candidate.render_span},aUrl:'a',bUrl:'b'};
  state.auditionMode=mode;state.monitorRole='original_vocal';
  const preserved=JSON.stringify({selection:state.selection,source:state.selectionSourceRole,
    binding:state.selectionBinding,spans:state.spanOverride,repair:state.activeRepairId,
    candidate:state.activeCandidateId,context:state.contextAudio});
  await playFrom(120000);const audio=state.audio,source=playableSource();
  assert.deepEqual(state.view,{zoom:16,startSample:120000,endSample:150000});
  assert.equal(state.playheadSample,120000);
  audio.currentTime=projectSampleToAudioSeconds(181234,source);await flush();updatePlaybackFrame();
  assert.deepEqual(state.view,{zoom:16,startSample:180000,endSample:210000});
  assert.equal(state.playheadSample,181234);assert.equal(state.auditionMode,mode);
  assert.equal(state.audio,audio);assert.equal(audio.playCalls,1);
  assert.equal(state.playbackStartSample,120000);
  assert.equal(JSON.stringify({selection:state.selection,source:state.selectionSourceRole,
    binding:state.selectionBinding,spans:state.spanOverride,repair:state.activeRepairId,
    candidate:state.activeCandidateId,context:state.contextAudio}),preserved);
  const x=sampleToX(185000,width);
  assert.equal(sampleFromPointer({clientX:40+x},canvas),185000);
  // Both tracks use the same project-to-X mapping; Guide audio alone has its offset.
  assert.deepEqual(spanPixelBounds(state.selection,width),{start:0,end:width/3});
  const savedRepairs=project.repairs;
  project.repairs=[{repair_id:'marker',spans:{blend_span:{start_sample:181000,end_sample:182000}}}];
  const markers=[];
  drawRepairMarkers({fillRect(...args){markers.push(args)},fillText(...args){markers.push(args)}},width);
  assert.equal(markers[0][0],sampleToX(181000,width));
  assert.equal(markers[0][2],sampleToX(182000,width)-sampleToX(181000,width));
  assert.equal(markers[1][0],'#1');assert.equal(markers[1][1],sampleToX(181000,width)+2);
  project.repairs=savedRepairs;
  audio.currentTime=projectSampleToAudioSeconds(125000,source);await flush();updatePlaybackFrame();
  assert.deepEqual(state.view,{zoom:16,startSample:125000,endSample:155000});
  assert.equal(state.playheadSample,125000);assert.equal(state.playbackStartSample,120000);
  stopPlayback(false);
}
''')

    def test_follow_clamps_last_page_and_preserves_stopped_full_view_and_drag_coordinates(self):
        self.run_flow(r'''
// Full-track view never needs paging.
await playFrom(1000);state.audio.currentTime=9;await flush();updatePlaybackFrame();
assert.deepEqual(state.view,{zoom:1,startSample:0,endSample:total});
assert.equal(drawnViews.length,0);stopPlayback(false);
state.view={zoom:4,startSample:0,endSample:120000};
const stoppedView={...state.view};state.playheadSample=180000;
updatePlaybackFrame();assert.deepEqual(state.view,stoppedView);
await playFrom(1000);const audio=state.audio;
state.drag={pointerId:1,canvas,startSample:10000};
audio.currentTime=130000/rate;await flush();updatePlaybackFrame();
assert.deepEqual(state.view,stoppedView);assert.equal(drawnViews.length,0);
state.drag=null;state.alignmentDrag={pointerId:2};
updatePlaybackFrame();assert.deepEqual(state.view,stoppedView);
state.alignmentDrag=null;updatePlaybackFrame();
assert.deepEqual(state.view,{zoom:4,startSample:120000,endSample:240000});
audio.currentTime=(total-1)/rate;await flush();updatePlaybackFrame();
assert.deepEqual(state.view,{zoom:4,startSample:360000,endSample:total});
assert.equal(elements.timelineScroll.value,'1000');assert.equal(state.playing,true);
audio.currentTime=total/rate;await flush();updatePlaybackFrame();
assert.equal(state.playing,false);assert.equal(state.playheadSample,1000);
assert.deepEqual(state.view,{zoom:4,startSample:1000,endSample:121000});
assert.ok(drawnViews.every(view=>view.endSample<=total && view.startSample<view.endSample));
// Stop/end and restart keep the original audition anchor visible.
await playFrom(state.playheadSample);
assert.deepEqual(state.view,{zoom:4,startSample:1000,endSample:121000});
assert.equal(state.playheadSample,1000);assert.equal(state.playbackStartSample,1000);
state.audio.currentTime=9;await flush();updatePlaybackFrame();
assert.equal(state.view.startSample,360000);
stopPlayback(true);
assert.equal(state.playheadSample,1000);
assert.deepEqual(state.view,{zoom:4,startSample:1000,endSample:121000});
''')

    def test_zoomed_click_drag_and_candidate_context_guide_coordinates(self):
        self.run_flow(r'''
state.view={zoom:77,startSample:30000,endSample:36234};
const view={...state.view};
click(32100);assert.equal(state.playheadSample,32100);assert.deepEqual(state.view,view);
beginSelectionDrag(pointer(33000,2));updateSelectionDrag(pointer(34000,2));
finishSelectionDrag({pointerId:2});
assert.deepEqual(state.selection,{start_sample:33000,end_sample:34000});
assert.equal(state.selectionSourceRole,'current_cover');
assert.deepEqual(state.selectionBinding,{artifactId:'cover'});assert.equal(media.length,0);
state.view={zoom:1,startSample:0,endSample:total};
state.activeCandidateId='candidate';state.activeRepairId='repair';state.auditionMode='B';
const selection={...state.selection};
await playFrom(120000);const clip=state.audio;
click(180000);
assert.equal(state.audio,clip);assert.equal(clip.currentTime,80000/rate);
assert.equal(state.playheadSample,180000);assert.equal(state.activeCandidateId,'candidate');
assert.deepEqual(state.selection,selection);assert.equal(state.playbackEndSample,200000);
click(350000);await flush();assert.equal(state.playheadSample,350000);
assert.equal(state.auditionMode,'A');assert.equal(state.playbackEndSample,total);
assert.equal(state.audio.url,'/api/projects/project/audio/current_cover');
stopPlayback(false);
state.activeCandidateId='candidate';state.activeRepairId='repair';
state.contextAudio={candidateId:'candidate',render:{...candidate.render_span},aUrl:'a',bUrl:'b'};
state.auditionMode='contextB';await playFrom(120000);click(180000);
assert.equal(state.audio.currentTime,180000/rate);assert.equal(state.playbackEndSample,200000);
stopPlayback(false);
state.selection=null;state.auditionMode='track';state.monitorRole='original_vocal';
await playFrom(24000);click(72000);
assert.equal(state.audio.currentTime,(72000+4800)/rate);
assert.equal(state.playheadSample,72000);assert.equal(state.playbackEndSample,total-4800);
''')


if __name__ == "__main__":
    unittest.main()
