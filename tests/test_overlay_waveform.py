"""Display-coordinate tests using tiny PCM buffers, without browser audio decoding."""
import shutil
import subprocess
import unittest
from pathlib import Path


class OverlayWaveformTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'Node required for UI coordinate tests')
    def test_coordinates_selection_and_raw_pcm_display(self):
        app = Path('src/vocal_repairer/static/app.js').read_text(encoding='utf-8')
        helpers = app[app.index('  function overlayWaveData('):app.index('  function bindOverlayWaveforms(')]
        checks = r'''
const assert = require('node:assert/strict');
assert.equal(overlaySampleAt(10, 10, 100, 1000), 0);
assert.equal(overlaySampleAt(60, 10, 100, 1000), 500);
assert.equal(overlaySampleAt(110, 10, 100, 1000), 1000);
assert.equal(overlaySampleAt(-20, 10, 100, 1000), 0);
assert.equal(overlaySampleAt(200, 10, 100, 1000), 1000);
assert.deepEqual(overlaySelection('source', 800, 200), {overlayStart:200, overlayEnd:800});
assert.deepEqual(overlaySelection('placement', 200, 800), {overlayPlacement:800});
assert.deepEqual(overlaySelection('attenuation', 800, 200), {overlayAttStart:200, overlayAttEnd:800});
// A click/zero-width span stays invalid: never silently extend it.
assert.deepEqual(overlaySelection('source', 200, 200), {overlayStart:200, overlayEnd:200});
const b = Buffer.alloc(52);
b.write('RIFF'); b.writeUInt32LE(44,4); b.write('WAVEfmt ',8); b.writeUInt32LE(16,16);
b.writeUInt16LE(1,20); b.writeUInt16LE(2,22); b.writeUInt32LE(44100,24);
b.writeUInt32LE(176400,28); b.writeUInt16LE(4,32); b.writeUInt16LE(16,34);
b.write('data',36); b.writeUInt32LE(8,40);
[-32768,32767,-100,100].forEach((v,i)=>b.writeInt16LE(v,44+2*i));
const buffer=b.buffer.slice(b.byteOffset,b.byteOffset+b.length), before=Buffer.from(buffer);
const wave=overlayWaveData(buffer);
assert.equal(wave.count,2); assert.equal(wave.rate,44100); assert.equal(wave.channels,2);
assert.deepEqual(wave.peaks,[[-1,32767/32768],[-100/32768,100/32768]]);
assert.deepEqual(Buffer.from(buffer),before);
new DataView(buffer).setUint16(34,24,true);
assert.throws(()=>overlayWaveData(buffer));
assert.throws(()=>overlayWaveData(new ArrayBuffer(3)));
'''
        result = subprocess.run([shutil.which('node'), '-e', "const t = text => text;\n" + helpers + checks], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_waveform_writes_existing_fields_only(self):
        app = Path('src/vocal_repairer/static/app.js').read_text(encoding='utf-8')
        block = app.split('function bindOverlayWaveforms()', 1)[1].split('function collectElements()', 1)[0]
        self.assertIn('pointerdown', block)
        self.assertIn('pointerup', block)
        self.assertIn('$(id).value = value', block)
        self.assertNotIn('request(', block)
        self.assertNotIn('AudioContext', block)
        self.assertNotIn('overlay_audio', block)

    @unittest.skipUnless(shutil.which('node'), 'Node required for UI request sequencing')
    def test_preview_submit_prepares_project_and_passes_frozen_revision(self):
        app = Path('src/vocal_repairer/static/app.js').read_text(encoding='utf-8')
        handler = app[app.index('  function bindOverlayPreview()'):app.index('  // Display-only PCM16 reader')]
        harness = r'''
const assert = require('node:assert/strict');
const API='/api';
let state, nodes, calls, mode;
const $ = id => nodes[id] ||= {value:'0',files:[{size:1}],hidden:true,disabled:false,
  handlers:{}, addEventListener(k, fn){this.handlers[k]=fn;},
  pause(){},load(){},removeAttribute(k){delete this[k];}};
const bindOverlayWaveforms=()=>()=>{};
const stopPlayback=()=>{};
const applyProject=p=>{state.project=p;};
class FileReader {readAsDataURL(){this.result='data:audio/wav;base64,AAAA'; this.onload();}}
async function request(url, options) {
  calls.push({url, options});
  if(url.endsWith('/prepare-overlay')) {
    if(mode==='prepare-fail') throw Error('preparation refused');
    if(mode==='switch') state.project={project_id:'other'};
    return {project_id:'project_test',repair_id:'repair_test',created:mode!=='reuse',
      document_revision:mode==='reuse'?3:4,head_revision_id:'head_prepared'};
  }
  if(url==='/api/projects/project_test') return {project_id:'project_test',
    document_revision:mode==='stale'?5:mode==='reuse'?3:4,history_state:{head_revision_id:'head_prepared'}};
  assert.equal(url,'/api/overlay-previews');
  if(mode==='preview-fail') throw Error('preview refused');
  return {provenance_recorded:mode!=='unbound',audio_url:'/audio.wav',path:'preview.wav',
    sample_rate:44100,channels:1,samples:30011};
}
(async()=>{
  for(mode of ['create','reuse','no-project','prepare-fail','preview-fail','switch','stale','unbound','invalid']) {
    nodes={};calls=[]; state={project:mode==='no-project'?null:{project_id:'project_test'}};
    $('overlayForm').elements=[$('overlayGenerate')];
    for(const [id,value] of Object.entries({overlayStart:15096,overlayEnd:31132,overlayPlacement:13975,
      overlayAttStart:22707,overlayAttEnd:30011,overlaySourceGain:1,overlayTargetGain:-50})) $(id).value=String(value);
    $('overlayAttenuate').checked=true;
    if(mode==='invalid') $('overlayEnd').value='15096';
    bindOverlayPreview();
    await $('overlayForm').handlers.submit({preventDefault(){}});
    const previewCall=calls.find(c=>c.url==='/api/overlay-previews');
    if(['create','reuse','preview-fail','unbound'].includes(mode)) {
      assert.deepEqual(calls.map(c=>c.url),['/api/projects/project_test/repairs/prepare-overlay',
        '/api/projects/project_test','/api/overlay-previews']);
      assert.deepEqual(calls[0].options.json,{source_start_sample:15096,source_end_sample:31132,
        placement_sample:13975,attenuation_span:{start_sample:22707,end_sample:30011}});
      assert.deepEqual(previewCall.options.json,{source_start_sample:15096,source_end_sample:31132,
        placement_sample:13975,source_gain_db:1,target_gain_db:-50,
        attenuation_span:{start_sample:22707,end_sample:30011},source_wav:'AAAA',target_wav:'AAAA',
        project_id:'project_test',document_revision:mode==='reuse'?3:4,head_revision_id:'head_prepared',
        repair_id:'repair_test'});
    } else assert.equal(previewCall,undefined);
    if(['no-project','invalid'].includes(mode)) assert.equal(calls.length,0);
    assert.equal($('overlayAudio').hidden,!['create','reuse'].includes(mode));
    if(!['create','reuse'].includes(mode)) assert.match($('overlayStatus').textContent,/Preview未生成/);
    assert.equal($('overlayGenerate').disabled,false);
    assert.ok(calls.every(c=>!c.url.includes('/candidates')&&!c.url.includes('/adoptions')));
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
        result = subprocess.run([shutil.which('node'), '-e', "const t = text => text;\n" + handler + harness], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
