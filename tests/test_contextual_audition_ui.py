"""Small UI contract checks without decoding sound in a browser."""
from pathlib import Path
import shutil
import subprocess
import unittest


class ContextualAuditionUiTests(unittest.TestCase):
    def test_context_controls_are_distinct_from_candidate_clip(self):
        root = Path('src/vocal_repairer/static')
        html = (root / 'index.html').read_text(encoding='utf-8')
        js = (root / 'app.js').read_text(encoding='utf-8')
        for control in ('auditionAButton', 'auditionBButton', 'contextAButton', 'contextBButton'):
            self.assertIn(f'id="{control}"', html)
        self.assertIn('Context Bは試聴専用です。Candidateは採用されません。', html)
        self.assertIn('kind: "candidate"', js)
        self.assertIn('kind: "context"', js)

    @unittest.skipUnless(shutil.which('node'), 'Node required for Contextual Audition UI flow')
    def test_pair_binding_render_window_and_sample_synchronized_switch(self):
        app = Path('src/vocal_repairer/static/app.js').read_text(encoding='utf-8')
        context = app[app.index('  function contextBindingMatchesProject('):app.index('  async function playFrom(')]
        playback = app[app.index('  function playableSource('):app.index('  function currentPlaybackSample(')]
        conflict = app[app.index('  function candidateAdoptionConflictReason('):app.index('  function renderCandidates(')]
        harness = r'''
const assert = require('node:assert/strict');
const API='/api';
const render={start_sample:24000,end_sample:361920};
const semantic={start_sample:48000,end_sample:336000};
const candidate={candidate_id:'candidate_test',repair_id:'repair_test',render_span:render};
const project={project_id:'project_test',document_revision:7,history_state:{head_revision_id:'revision_test'},
  candidates:[candidate],repairs:[{repair_id:'repair_test',spans:{render_span:render,semantic_span:semantic}}],
  canonical_sample_rate:48000,timeline:{end_sample:388509},tracks:{current_cover:{}}};
const state={project,activeCandidateId:candidate.candidate_id,contextAudio:null,contextBusy:false,
  auditionMode:'A',monitorRole:'current_cover',playing:false,playbackGeneration:0,playheadSample:48000,
  selection:{...semantic}};
const URL={createObjectURL(blob){return 'blob:'+blob.side;},revokeObjectURL(url){revoked.push(url);}};
class ApiError extends Error {}
const revoked=[], calls=[], played=[], errors=[];
let stale=false, holdRequest=false, releaseRequest;
const activeCandidate=()=>candidate;
const isCandidateRejected=()=>false,isCandidateAdopted=()=>false;
const activeCandidateQualitySummaries=()=>[];
const currentPlaybackSample=()=>state.playheadSample;
const stopPlayback=()=>{state.playing=false;++state.playbackGeneration;};
const updateControls=()=>{};
const renderProject=()=>{};
let refreshed=0;
const renderCandidates=()=>{++refreshed;};
const handleError=e=>errors.push(e);
const timelineSampleCount=()=>388509;
async function playFrom(sample){played.push({sample,source:playableSource(),range:playbackRange(playableSource())});
  state.playheadSample=sample;state.playing=true;}
async function request(url,options){calls.push({url,options});
  if(holdRequest && url==='/api/projects/project_test')await new Promise(resolve=>{releaseRequest=resolve;});
  if(url==='/api/projects/project_test') return stale?{...project,document_revision:8}:project;
  return {side:url.includes('/a.wav?')?'a':'b'};}
(async()=>{
  await activateContext('a');
  assert.equal(refreshed,1); // Row buttons recover after the Context request finishes.
  assert.equal(calls.length,3);
  assert.match(calls[1].url,/document_revision=7&head_revision_id=revision_test/);
  assert.match(calls[1].url,/\/a.wav\?/);
  assert.equal(calls[1].options.responseType,'blob');
  assert.ok(!calls.some(c=>c.url.includes('/b.wav?')));
  assert.deepEqual(played[0],{sample:24000,source:{kind:'context',url:'blob:a',render},range:render});
  assert.equal(projectSampleToAudioSeconds(24000,played[0].source),24000/48000);
  assert.equal(audioSecondsToProjectSample(24000/48000,played[0].source),24000);
  state.playheadSample=150000;
  await activateContext('b');
  assert.equal(calls.length,6); // Recheck current HEAD, fetch B only when requested.
  assert.match(calls[4].url,/\/b.wav\?/);
  assert.deepEqual(played[1].range,played[0].range);
  assert.equal(played[1].sample,150000);
  assert.equal(played[1].source.url,'blob:b');
  state.playheadSample=200000;
  await activateContext('a');
  assert.equal(calls.length,7); // Reuse the bound A audio.
  assert.equal(played[2].sample,200000);
  assert.deepEqual(played[2].range,render);
  assert.deepEqual(state.selection,semantic);
  state.auditionMode='B';
  assert.equal(playableSource().kind,'candidate');
  assert.deepEqual(playbackRange(playableSource()),render);
  assert.equal(projectSampleToAudioSeconds(24000,playableSource()),0);
  assert.equal(audioSecondsToProjectSample(337919/48000,playableSource()),361919);
  state.auditionMode='A';
  assert.deepEqual(playbackRange(playableSource()),semantic);
  clearContextAudio();
  assert.deepEqual(revoked,['blob:a','blob:b']);
  stale=true;
  await activateContext('a');
  assert.equal(errors.length,1);
  assert.equal(state.contextAudio,null);
  assert.equal(state.contextBusy,false);
  assert.ok(calls.every(c=>!c.url.includes('/adoptions/')&&!c.url.includes('/vevo2')));
  stale=false;holdRequest=true;
  const playedBefore=played.length,errorsBefore=errors.length;
  const pending=activateContext('a');
  state.auditionMode='B';++state.playbackGeneration; // Candidate clip chosen while Context GET is pending.
  releaseRequest();
  await pending;
  assert.equal(played.length,playedBefore);
  assert.equal(errors.length,errorsBefore);
  assert.equal(state.auditionMode,'B');
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
        result = subprocess.run([shutil.which('node'), '-e', "const t = text => text;\n" + conflict + context + playback + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which('node'), 'Node required for playback UI contract')
    def test_candidate_clip_render_precedes_semantic_selection_and_track_does_not_change(self):
        app = Path('src/vocal_repairer/static/app.js').read_text(encoding='utf-8')
        selected = app[app.index('  async function selectCandidate('):app.index('  async function loadCandidateWaveform(')]
        switched = app[app.index('  function switchAudition('):app.index('  function contextBindingMatchesProject(')]
        stopped = app[app.index('  function stopPlayback('):app.index('  function updatePlaybackFrame(')]
        playback = app[app.index('  function playableSource('):app.index('  function currentPlaybackSample(')]
        harness = r'''
const assert=require('node:assert/strict');
const API='/api', render={start_sample:24000,end_sample:361920};
const semantic={start_sample:48000,end_sample:336000};
const repair={repair_id:'repair_1',spans:{semantic_span:semantic,render_span:render}};
const candidate={candidate_id:'candidate_1',repair_id:repair.repair_id,render_span:render};
const state={project:{project_id:'project_1',candidates:[candidate],repairs:[repair],
  tracks:{current_cover:{}},canonical_sample_rate:48000},activeRepairId:repair.repair_id,
  activeCandidateId:null,auditionMode:'A',monitorRole:'current_cover',selection:{...semantic},
  playheadSample:semantic.start_sample,playbackGeneration:0,animationFrame:0,audio:null,playing:false};
const played=[];
const activeCandidate=()=>candidate;
const activeRepair=()=>repair;
const clearContextAudio=()=>{};
const copySpans=spans=>structuredClone(spans);
const renderProject=()=>{};
const loadCandidateWaveform=async()=>{};
const currentPlaybackSample=()=>state.playheadSample;
const playFrom=async sample=>{played.push(sample);state.playing=true;};
const updateControls=()=>{},updateTimeReadout=()=>{},drawPlayhead=()=>{},setStatus=()=>{};
const followPlaybackInView=()=>{}; // View paging is covered by test_waveform_seek.
const timelineSampleCount=()=>388509;
(async()=>{
  assert.deepEqual(playbackRange(playableSource()),semantic);
  await selectCandidate(candidate.candidate_id);
  assert.deepEqual(state.selection,semantic);
  assert.equal(state.playheadSample,render.start_sample);
  assert.deepEqual(playbackRange(playableSource()),render);
  assert.equal(projectSampleToAudioSeconds(render.start_sample,playableSource()),0);
  assert.equal(audioSecondsToProjectSample((render.end_sample-render.start_sample-1)/48000,
    playableSource()),render.end_sample-1);
  state.playheadSample=render.end_sample-1;
  stopPlayback(true);
  assert.equal(state.playheadSample,render.start_sample);
  switchAudition('A');
  assert.deepEqual(playbackRange(playableSource()),semantic);
  state.playheadSample=semantic.start_sample;
  switchAudition('B');
  assert.equal(state.playheadSample,render.start_sample);
  state.playing=true;state.playheadSample=150000;
  switchAudition('A');
  assert.equal(played.at(-1),150000);
  assert.deepEqual(playbackRange(playableSource()),semantic);
  state.playing=true;state.playheadSample=200000;
  switchAudition('B');
  assert.equal(played.at(-1),200000);
  assert.deepEqual(state.selection,semantic);
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
        result = subprocess.run([shutil.which('node'), '-e', "const t = text => text;\n" + selected + switched + stopped + playback + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which('node'), 'Node required for audio source race contract')
    def test_pending_old_audio_cannot_override_new_source_and_seek_precedes_play(self):
        app = Path('src/vocal_repairer/static/app.js').read_text(encoding='utf-8')
        player = app[app.index('  async function playFrom('):app.index('  function updatePlaybackFrame(')]
        waiting = app[app.index('  function waitForAudioMetadata('):app.index('  function changeZoom(')]
        harness = r'''
const assert=require('node:assert/strict');
const render={start_sample:24000,end_sample:361920};
const state={project:{},auditionMode:'old',audio:null,playing:false,animationFrame:0,
  playbackGeneration:0,playheadSample:0,selection:{start_sample:48000,end_sample:336000}};
const events=[], errors=[];
const playableSource=()=>({url:state.auditionMode,render});
const playbackRange=source=>source.render;
const projectSampleToAudioSeconds=sample=>sample/48000;
const clamp=(value,min,max)=>Math.max(min,Math.min(max,value));
const $=()=>({pause(){}});
const updateControls=()=>{},updateTimeReadout=()=>{},drawPlayhead=()=>{},updatePlaybackFrame=()=>{};
const setStatus=text=>events.push(text),handleError=error=>errors.push(error);
const auditionLabel=()=>state.auditionMode;
class FakeAudio {
  constructor(url){this.url=url;this.readyState=0;this.seeking=false;this.handlers=new Map();
    this.removed=false;this.playCalls=0;}
  addEventListener(name,fn){const set=this.handlers.get(name)||new Set();set.add(fn);this.handlers.set(name,set);}
  removeEventListener(name,fn){this.handlers.get(name)?.delete(fn);}
  emit(name){for(const fn of [...(this.handlers.get(name)||[])])fn();}
  load(){if(this.removed){this.emit('emptied');return;}
    if(this.url==='new')queueMicrotask(()=>{this.readyState=1;this.emit('loadedmetadata');});}
  removeAttribute(){this.removed=true;}
  pause(){this.paused=true;}
  set currentTime(value){this.time=value;this.seeking=true;
    queueMicrotask(()=>{this.seeking=false;this.emit('seeked');});}
  get currentTime(){return this.time||0;}
  async play(){assert.equal(this.seeking,false);++this.playCalls;events.push('played:'+this.url);}
}
const Audio=FakeAudio;
(async()=>{
  const old=playFrom(24000);
  assert.equal(state.audio?.url,'old',JSON.stringify({events,errors}));
  state.auditionMode='new';
  const fresh=playFrom(100000);
  await Promise.all([old,fresh]);
  assert.equal(state.audio?.url,'new',JSON.stringify({events,errors}));
  assert.equal(state.audio.playCalls,1);
  assert.equal(state.playheadSample,100000);
  assert.equal(state.playbackEndSample,361920);
  assert.equal(state.playing,true);
  assert.deepEqual(errors,[]);
  assert.ok(!events.includes('played:old'));
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
        result = subprocess.run([shutil.which('node'), '-e', "const t = text => text;\n" + player + waiting + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
