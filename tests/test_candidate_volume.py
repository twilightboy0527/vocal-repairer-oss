"""Explicit model-free volume matching keeps raw evidence and adoption separate."""
from array import array
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import threading
import unittest
from unittest.mock import patch

from tests import test_server
from vocal_repairer.artifacts import ArtifactStore
from vocal_repairer.audio import PCM16Audio, decode_pcm16_wav, encode_pcm16_wav
from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.errors import ConflictError, NotFoundError, ValidationError
from vocal_repairer.project_store import ProjectStore


class CandidateVolumeTests(unittest.TestCase):
    setUp = test_server.LocalServerTests.setUp
    tearDown = test_server.LocalServerTests.tearDown
    _request = test_server.LocalServerTests._request

    def fixture(self, *, reference=1000, level=250, context_level=500):
        store = self.server.project_store
        project = store.create_project('volume', 48_000)
        project_id = project['project_id']
        cover = PCM16Audio(48_000, 1, array('h', [reference, -reference] * 50))
        guide = PCM16Audio(48_000, 1, array('h', [4000, -4000] * 50))
        store.set_track(project_id, 'original_vocal', encode_pcm16_wav(guide), 'guide.wav')
        project = store.set_track(project_id, 'current_cover', encode_pcm16_wav(cover), 'cover.wav')
        spans = RepairSpans(SampleSpan(30, 70), SampleSpan(10, 90), SampleSpan(20, 80))
        project = store.create_repair(project_id, {'spans': spans.to_dict()})
        repair_id = project['repairs'][-1]['repair_id']
        values = [(-1 if index % 2 else 1) *
                  (level if 20 <= index < 60 else context_level) for index in range(80)]
        raw = encode_pcm16_wav(PCM16Audio(48_000, 1, array('h', values)))
        project = store.import_candidate(project_id, repair_id, raw, 'raw.wav')
        candidate = project['candidates'][-1]
        return project, candidate, cover, raw, spans

    @staticmethod
    def snapshot(project):
        return {'document_revision': project['document_revision'],
                'head_revision_id': project['history_state']['head_revision_id']}

    def match(self, project, candidate, snapshot=None):
        return self.server.project_store.match_candidate_volume(
            project['project_id'], candidate['candidate_id'], snapshot or self.snapshot(project))

    def files(self, project):
        root = self.server.project_store.projects_root / project['project_id']
        return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob('*')
                if path.is_file() and path.name != '.write.lock'}

    def test_semantic_rms_match_preserves_raw_base_and_requires_explicit_adoption(self):
        project, source, cover, raw, spans = self.fixture()
        store, project_id = self.server.project_store, project['project_id']
        export_before = store.export_full_wav(project_id)
        updated = self.match(project, source)
        matched = updated['candidates'][-1]
        self.assertEqual(len(updated['candidates']), 2)
        self.assertEqual(updated['candidates'][0], source)
        self.assertEqual(updated['adoptions'], [])
        self.assertEqual(updated['repairs'], project['repairs'])
        self.assertEqual(updated['tracks'], project['tracks'])
        for artifact_id, artifact in project['artifacts'].items():
            self.assertEqual(updated['artifacts'][artifact_id], artifact)
        self.assertEqual(store.export_full_wav(project_id), export_before)
        self.assertEqual(store.candidate_wav_bytes(project_id, source['candidate_id']), raw)
        self.assertEqual(store.track_audio(project_id, 'current_cover').samples, cover.samples)
        self.assertEqual(matched['render_span'], spans.render_span.to_dict())
        self.assertEqual(matched['composition_time_map'], source['composition_time_map'])
        gain = matched['producer']['volume_match']
        self.assertEqual(gain['gain_linear'], 4)
        self.assertEqual(gain['measurement_span'], spans.semantic_span.to_dict())
        self.assertAlmostEqual(gain['gain_db'], 12.041199826559248)
        corrected = store.candidate_audio(project_id, matched['candidate_id'])
        original = decode_pcm16_wav(raw)
        self.assertEqual(corrected.samples, array('h', [value * 4 for value in original.samples]))
        self.assertEqual((corrected.sample_rate, corrected.channels, corrected.frame_count), (48_000, 1, 80))
        artifact = updated['artifacts'][matched['artifact_id']]
        self.assertEqual(artifact['derivation']['operation'], 'candidate_gain')
        self.assertEqual(artifact['derivation']['source_blob_sha256'],
                         project['artifacts'][source['artifact_id']]['blob_sha256'])
        self.assertEqual(updated['document_revision'], project['document_revision'] + 1)
        self.assertNotEqual(updated['history_state']['head_revision_id'], project['history_state']['head_revision_id'])
        history = json.loads((store.projects_root / project_id / 'history' / 'index.json').read_text())
        self.assertEqual(history['entries'][updated['history_state']['head_revision_id']]['action'], 'candidate_imported')

    def test_http_clip_context_b_adoption_export_exact_and_outside_blend_unchanged(self):
        project, source, cover, _, spans = self.fixture()
        route = f"/api/projects/{project['project_id']}/candidates/{source['candidate_id']}/match-volume"
        status, _, response = self._request('POST', route, json.dumps(self.snapshot(project)).encode(),
            {'X-VR-Token': self.token, 'Content-Type': 'application/json'})
        self.assertEqual(status, 201, response)
        updated = json.loads(response)
        store, project_id = self.server.project_store, project['project_id']
        matched = updated['candidates'][-1]
        status, _, clip = self._request('GET',
            f"/api/projects/{project_id}/candidates/{matched['candidate_id']}/audio",
            headers={'Cookie': self.cookie})
        self.assertEqual(status, 200, clip)
        artifact = updated['artifacts'][matched['artifact_id']]
        self.assertEqual(clip, ArtifactStore(store.projects_root / project_id).read_bytes(artifact))
        before_audition = self.files(updated)
        context_a, _ = store.contextual_candidate_wav(project_id, matched['candidate_id'], 'a',
            expected_document_revision=updated['document_revision'],
            expected_head_revision_id=updated['history_state']['head_revision_id'])
        context_b, _ = store.contextual_candidate_wav(project_id, matched['candidate_id'], 'b',
            expected_document_revision=updated['document_revision'],
            expected_head_revision_id=updated['history_state']['head_revision_id'])
        self.assertEqual(context_a, encode_pcm16_wav(cover))
        self.assertEqual(self.files(updated), before_audition)
        b = decode_pcm16_wav(context_b)
        self.assertEqual(b.samples[:20], cover.samples[:20])
        self.assertEqual(b.samples[80:], cover.samples[80:])
        self.assertEqual(b.samples[30:70], cover.samples[30:70])
        self.assertNotEqual(b.samples[21:30], cover.samples[21:30])
        adopted = store.adopt_candidate(project_id, matched['candidate_id'])
        exported = store.export_full_wav(project_id)
        self.assertEqual(exported, context_b)
        self.assertEqual(sha256(exported).digest(), sha256(context_b).digest())
        self.assertEqual(store.candidate_wav_bytes(project_id, source['candidate_id']),
                         store.candidate_wav_bytes(project_id, adopted['candidates'][0]['candidate_id']))
        restored = store.undo(project_id)
        self.assertEqual(restored['adoptions'], [])
        self.assertEqual(store.export_full_wav(project_id), encode_pcm16_wav(cover))
        store.undo(project_id)
        self.assertEqual(store.get_project(project_id)['candidates'], [source])
        store.redo(project_id)
        self.assertEqual(store.candidate_wav_bytes(project_id, matched['candidate_id']), clip)

    def test_downward_gain_and_rounding(self):
        project, source, _, raw, _ = self.fixture(reference=250, level=1000, context_level=1001)
        updated = self.match(project, source)
        matched = updated['candidates'][-1]
        self.assertEqual(matched['producer']['volume_match']['gain_linear'], .25)
        self.assertEqual(self.server.project_store.candidate_audio(project['project_id'], matched['candidate_id']).samples,
                         array('h', [round(value * .25) for value in decode_pcm16_wav(raw).samples]))

    def test_silent_reference_or_candidate_clipping_and_identity_reject_before_writes(self):
        for settings in ({'reference': 0}, {'level': 0}, {'context_level': 9000},
                         {'level': 1000, 'context_level': 1000}):
            with self.subTest(settings=settings):
                project, source, _, _, _ = self.fixture(**settings)
                before = self.files(project)
                with self.assertRaises(ValidationError):
                    self.match(project, source)
                self.assertEqual(self.files(project), before)

    def test_invalid_and_stale_snapshot_rejected_before_writes(self):
        project, source, _, _, _ = self.fixture()
        store = self.server.project_store
        before = self.files(project)
        for payload in ({}, {'document_revision': True, 'head_revision_id': 'head'},
                        {**self.snapshot(project), 'gain_db': True},
                        {**self.snapshot(project), 'gain_db': None},
                        {**self.snapshot(project), 'gain_db': '12'},
                        {**self.snapshot(project), 'gain_db': 24.1},
                        {**self.snapshot(project), 'gain_db': -24.1},
                        {**self.snapshot(project), 'gain_db': float('nan')},
                        {**self.snapshot(project), 'gain_db': float('inf')},
                        {**self.snapshot(project), 'gain_db': 10 ** 1000},
                        {**self.snapshot(project), 'head_revision_id': 1}):
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                store.match_candidate_volume(project['project_id'], source['candidate_id'], payload)
        for payload in ({**self.snapshot(project), 'document_revision': project['document_revision'] - 1},
                        {**self.snapshot(project), 'head_revision_id': 'other'}):
            with self.subTest(payload=payload), self.assertRaises(ConflictError):
                store.match_candidate_volume(project['project_id'], source['candidate_id'], payload)
        self.assertEqual(self.files(project), before)

    def test_replaced_cover_removed_repair_rejected_and_adopted_sources_blocked(self):
        for action in ('cover', 'cancel', 'reject', 'adopt'):
            with self.subTest(action=action):
                project, source, _, _, _ = self.fixture()
                store, project_id = self.server.project_store, project['project_id']
                if action == 'cover':
                    project = store.set_track(project_id, 'current_cover', encode_pcm16_wav(
                        PCM16Audio(48_000, 1, array('h', [2000, -2000] * 50))), 'replacement.wav')
                elif action == 'cancel':
                    # History navigation removes the Candidate and its Repair.
                    store.undo(project_id)
                    project = store.undo(project_id)
                elif action == 'reject':
                    project = store.reject_candidate(project_id, source['candidate_id'], self.snapshot(project))
                else:
                    project = store.adopt_candidate(project_id, source['candidate_id'])
                before = self.files(project)
                with self.assertRaises((ConflictError, NotFoundError)):
                    self.match(project, source)
                self.assertEqual(self.files(project), before)

    def test_quality_review_and_no_op_not_bypassed(self):
        project, source, _, _, _ = self.fixture()
        store = self.server.project_store
        before = self.files(project)
        with patch.object(store, '_adoption_eligible_candidate', side_effect=ConflictError('quality review required')):
            with self.assertRaises(ConflictError):
                self.match(project, source)
        with patch.object(store, '_adoption_eligible_candidate', return_value=(
                {**source, 'producer': {'kind': 'no_op'}}, project['repairs'][0])):
            with self.assertRaises(ConflictError):
                self.match(project, source)
        self.assertEqual(self.files(project), before)

    def test_corrupt_source_blob_rejected_without_project_mutation(self):
        project, source, _, _, _ = self.fixture()
        store = self.server.project_store
        blob = ArtifactStore(store.projects_root / project['project_id']).resolve_path(
            project['artifacts'][source['artifact_id']])
        blob.write_bytes(b'corrupt test fixture')
        before = self.files(project)
        with self.assertRaises(ValidationError):
            self.match(project, source)
        self.assertEqual(self.files(project), before)

    def test_concurrent_same_snapshot_publishes_once_across_store_instances(self):
        project, source, _, _, _ = self.fixture()
        second = ProjectStore(self.server.project_store.data_root)
        barrier = threading.Barrier(2)
        def attempt(store):
            barrier.wait(timeout=5)
            try:
                store.match_candidate_volume(project['project_id'], source['candidate_id'], self.snapshot(project))
                return 'success'
            except ConflictError:
                return 'conflict'
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(attempt, store) for store in (self.server.project_store, second)]
            self.assertEqual(sorted(f.result(timeout=10) for f in futures), ['conflict', 'success'])
        after = second.get_project(project['project_id'])
        self.assertEqual(len(after['candidates']), 2)
        self.assertEqual(after['document_revision'], project['document_revision'] + 1)
        self.assertEqual(after['adoptions'], [])

    def test_http_requires_session_token(self):
        project, source, _, _, _ = self.fixture()
        before = self.files(project)
        status, _, _ = self._request('POST',
            f"/api/projects/{project['project_id']}/candidates/{source['candidate_id']}/match-volume",
            json.dumps(self.snapshot(project)).encode(), {'Content-Type': 'application/json'})
        self.assertEqual(status, 403)
        self.assertEqual(self.files(project), before)

    def test_manual_preview_is_read_only_and_saved_candidate_export_equals_audition(self):
        project, source, cover, raw, spans = self.fixture()
        store, pid = self.server.project_store, project['project_id']
        before = self.files(project)
        for db in (0, 3.5, -4.5, 12):
            preview, returned_db = store.preview_candidate_volume(pid, source['candidate_id'],
                {**self.snapshot(project), 'gain_db': db})
            self.assertEqual(returned_db, db)
            pcm = decode_pcm16_wav(preview)
            self.assertEqual(pcm.frame_count, cover.frame_count)
            self.assertEqual(pcm.samples[:20], cover.samples[:20])
            self.assertEqual(pcm.samples[80:], cover.samples[80:])
            self.assertEqual(self.files(project), before)
        updated = store.match_candidate_volume(pid, source['candidate_id'],
            {**self.snapshot(project), 'gain_db': db})
        saved = updated['candidates'][-1]
        self.assertEqual(saved['producer']['volume_match']['gain_mode'], 'manual_db')
        expected = array('h', [round(value * 10 ** (db / 20)) for value in decode_pcm16_wav(raw).samples])
        self.assertEqual(store.candidate_audio(pid, saved['candidate_id']).samples, expected)
        context, _ = store.contextual_candidate_wav(pid, saved['candidate_id'], 'b',
            expected_document_revision=updated['document_revision'],
            expected_head_revision_id=updated['history_state']['head_revision_id'])
        self.assertEqual(context, preview)
        self.assertEqual(updated['adoptions'], [])
        store.adopt_candidate(pid, saved['candidate_id'])
        self.assertEqual(store.export_full_wav(pid), preview)
        self.assertEqual(sha256(store.export_full_wav(pid)).digest(), sha256(preview).digest())
        self.assertEqual(store.candidate_wav_bytes(pid, source['candidate_id']), raw)

    def test_auto_suggestion_http_is_read_only_and_roundtrips_explicit_db_exactly(self):
        project, source, _, _, _ = self.fixture()
        store, pid = self.server.project_store, project['project_id']
        before = self.files(project)
        prefix = f'/api/projects/{pid}/candidates/{source["candidate_id"]}'
        status, headers, preview = self._request('POST', prefix + '/volume-preview',
            json.dumps(self.snapshot(project)).encode(),
            {'X-VR-Token': self.token, 'Content-Type': 'application/json'})
        self.assertEqual(status, 200, preview)
        self.assertEqual(headers['Content-Type'], 'audio/wav')
        self.assertEqual(float(headers['X-VR-Gain-Db']), 12.0)
        self.assertEqual(self.files(project), before)
        status, _, response = self._request('POST', prefix + '/match-volume',
            json.dumps({**self.snapshot(project), 'gain_db': float(headers['X-VR-Gain-Db'])}).encode(),
            {'X-VR-Token': self.token, 'Content-Type': 'application/json'})
        self.assertEqual(status, 201, response)
        updated = json.loads(response)
        store.adopt_candidate(pid, updated['candidates'][-1]['candidate_id'])
        self.assertEqual(store.export_full_wav(pid), preview)

    def test_preview_clipping_invalid_and_stale_input_fail_without_publication(self):
        project, source, _, _, _ = self.fixture(context_level=9000)
        store, pid = self.server.project_store, project['project_id']
        before = self.files(project)
        for payload in ({**self.snapshot(project), 'gain_db': 24},
                        {**self.snapshot(project), 'gain_db': 'bad'},
                        {**self.snapshot(project), 'gain_db': None}):
            with self.assertRaises(ValidationError):
                store.preview_candidate_volume(pid, source['candidate_id'], payload)
        with self.assertRaises(ConflictError):
            store.preview_candidate_volume(pid, source['candidate_id'],
                {**self.snapshot(project), 'head_revision_id': 'stale'})
        status, _, _ = self._request('POST', f'/api/projects/{pid}/candidates/{source["candidate_id"]}/volume-preview',
            json.dumps(self.snapshot(project)).encode(), {'Content-Type': 'application/json'})
        self.assertEqual(status, 403)
        self.assertEqual(self.files(project), before)

    def test_zero_db_preview_allowed_but_no_op_save_does_not_add_candidate(self):
        project, source, _, _, _ = self.fixture()
        store, pid = self.server.project_store, project['project_id']
        payload = {**self.snapshot(project), 'gain_db': 0}
        before = self.files(project)
        preview, gain = store.preview_candidate_volume(pid, source['candidate_id'], payload)
        raw_context, _ = store.contextual_candidate_wav(pid, source['candidate_id'], 'b',
            expected_document_revision=project['document_revision'],
            expected_head_revision_id=project['history_state']['head_revision_id'])
        self.assertEqual(preview, raw_context)
        self.assertEqual(gain, 0)
        with self.assertRaises(ValidationError):
            store.match_candidate_volume(pid, source['candidate_id'], payload)
        self.assertEqual(self.files(project), before)

    def test_preview_preserves_other_adoptions_and_rejects_composite_conflict(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                project, source, _, _, _ = self.fixture()
                store, pid = self.server.project_store, project['project_id']
                other_span = SampleSpan(25, 35) if overlap else SampleSpan(0, 10)
                project = store.create_repair(pid, {'spans': RepairSpans(
                    other_span, other_span, other_span).to_dict()})
                other = project['repairs'][-1]
                wav = encode_pcm16_wav(PCM16Audio(48000, 1, array('h', [6000, -6000] * 5)))
                project = store.import_candidate(pid, other['repair_id'], wav, 'other.wav')
                project = store.adopt_candidate(pid, project['candidates'][-1]['candidate_id'])
                before = self.files(project)
                payload = {**self.snapshot(project), 'gain_db': 3}
                if overlap:
                    with self.assertRaises(ConflictError):
                        store.preview_candidate_volume(pid, source['candidate_id'], payload)
                    with self.assertRaises(ConflictError):
                        store.match_candidate_volume(pid, source['candidate_id'], payload)
                else:
                    preview, _ = store.preview_candidate_volume(pid, source['candidate_id'], payload)
                    self.assertEqual(decode_pcm16_wav(preview).samples[:10], decode_pcm16_wav(wav).samples)
                    self.assertEqual(self.files(project), before)
                    updated = store.match_candidate_volume(pid, source['candidate_id'], payload)
                    store.adopt_candidate(pid, updated['candidates'][-1]['candidate_id'])
                    self.assertEqual(store.export_full_wav(pid), preview)
                    continue
                self.assertEqual(self.files(project), before)

    def test_manual_preview_replacement_and_rejection_do_not_reuse_old_snapshot(self):
        for action in ('cover', 'reject', 'adopt'):
            with self.subTest(action=action):
                project, source, cover, _, _ = self.fixture()
                store, pid = self.server.project_store, project['project_id']
                payload = {**self.snapshot(project), 'gain_db': 3}
                store.preview_candidate_volume(pid, source['candidate_id'], payload)
                if action == 'cover':
                    updated = store.set_track(pid, 'current_cover', encode_pcm16_wav(PCM16Audio(
                        cover.sample_rate, 1, array('h', [2000, -2000] * 50))), 'replacement.wav')
                elif action == 'reject':
                    updated = store.reject_candidate(pid, source['candidate_id'], self.snapshot(project))
                else:
                    updated = store.adopt_candidate(pid, source['candidate_id'])
                before = self.files(updated)
                with self.assertRaises(ConflictError):
                    store.match_candidate_volume(pid, source['candidate_id'], payload)
                with self.assertRaises(ConflictError):
                    store.preview_candidate_volume(pid, source['candidate_id'],
                        {**self.snapshot(updated), 'gain_db': 3})
                self.assertEqual(self.files(updated), before)


class CandidateVolumeUiTests(unittest.TestCase):
    def run_candidate_list_scenario(self, scenario):
        app = Path('src/vocal_repairer/static/app.js').read_text(encoding='utf-8')
        listing = app[app.index('  function renderCandidates() {'):app.index('  function renderQualityState() {')]
        display = app[app.index('  function candidateDisplayInfo('):app.index('  function makeQualityBadge(')]
        conflict = app[app.index('  function candidateAdoptionConflictReason('):app.index('  function renderCandidates(')]
        harness = r'''
const assert=require('node:assert/strict');
const raw={candidate_id:'raw',repair_id:'repair_one',artifact_id:'raw_artifact',
  producer:{kind:'adapter_generated'},render_span:{start_sample:10,end_sample:90}};
const adjusted=(id,source,gain=3)=>({...raw,candidate_id:id,artifact_id:id+'_artifact',
  producer:{kind:'manual_import',volume_match:{source_candidate_id:source,gain_db:gain}}});
const state={project:{candidates:[],adoptions:[],candidate_rejections:[],artifacts:{}},
  activeRepairId:'repair_one',activeCandidateId:null,contextBusy:false,busyCount:0,reviewMode:false};
const node=tag=>({tagName:tag,items:[],handlers:{},disabled:false,open:false,
  append(...items){this.items.push(...items)},replaceChildren(...items){this.items=items},
  classList:{add(){}},setAttribute(){},addEventListener(kind,fn){this.handlers[kind]=fn}});
const document={createElement:node,createDocumentFragment:()=>node('fragment')};
const elements={candidateCountBadge:node(),candidateList:node(),activeCandidateName:node(),candidateStatusLabel:node()};
const activeRepairCandidates=()=>state.project.candidates.filter(c=>c.repair_id===state.activeRepairId);
const activeCandidate=()=>state.project.candidates.find(c=>c.candidate_id===state.activeCandidateId);
const isCandidateAdopted=id=>state.project.adoptions.some(a=>a.candidate_id===id);
const isCandidateRejected=id=>state.project.candidate_rejections.some(r=>r.candidate_id===id);
const activeCandidateQualitySummaries=()=>[],candidateQualitySummary=()=>null,latestDecision=()=>null;
const candidateSelectionEligible=id=>!isCandidateRejected(id);
const makeQualityBadge=(label,tone)=>({label,tone}),drawCandidatePreview=()=>{};
const calls=[];
const selectCandidate=async id=>{calls.push(['select',id]);state.activeCandidateId=id;renderCandidates()};
const playFrom=async sample=>calls.push(['clip',sample]),activateContext=async side=>calls.push(['context',side]);
const adoptCandidate=async()=>calls.push(['adopt',state.activeCandidateId]),rejectCandidate=id=>calls.push(['reject',id]);
const visible=()=>elements.candidateList.items[0].items;
const actions=row=>row.items[1].items;
const versionIds=group=>[group.current.candidate.candidate_id,...group.history.map(v=>v.candidate.candidate_id)];
'''
        result = subprocess.run([shutil.which('node'), '-e', "const t = text => text;\n" + conflict + listing + display + harness
                                + '(async()=>{\n' + scenario
                                + '\n})().catch(e=>{console.error(e);process.exitCode=1});'],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which('node'), 'Node required for Candidate volume UI flow')
    def test_saved_volume_folds_original_and_leaves_independent_retry_visible(self):
        self.run_candidate_list_scenario(r'''
state.project.candidates=[raw,adjusted('matched','raw'),{...raw,candidate_id:'retry',artifact_id:'retry_artifact'}];
state.activeCandidateId='matched';
const snapshot=JSON.stringify(state.project);
renderCandidates();
assert.equal(elements.candidateCountBadge.textContent,'2');
assert.deepEqual(candidateVolumeGroups(activeRepairCandidates()).map(versionIds),[['matched','raw'],['retry']]);
assert.equal(visible().length,3); // Two main rows and one collapsible history.
const history=visible()[1];
assert.equal(history.tagName,'details');assert.equal(history.open,false);
assert.equal(history.items[0].textContent,'調整前・別の音量 (1)');
assert.equal(visible()[0].items[0].items[1].items[2].textContent,'音量調整済み · +3.0 dB');
assert.equal(state.activeCandidateId,'matched');
assert.equal(JSON.stringify(state.project),snapshot);assert.deepEqual(calls,[]);
''')

    @unittest.skipUnless(shutil.which('node'), 'Node required for Candidate volume UI flow')
    def test_previous_version_remains_selectable_and_auditionable_without_adoption(self):
        self.run_candidate_list_scenario(r'''
state.project.candidates=[raw,adjusted('matched','raw')];state.activeCandidateId='matched';
const snapshot=JSON.stringify(state.project);renderCandidates();
const originalRow=visible()[1].items[2];
await actions(originalRow)[0].handlers.click();
assert.deepEqual(calls,[['select','raw'],['clip',10]]);
assert.equal(state.activeCandidateId,'raw');assert.equal(visible()[1].open,true);
assert.equal(JSON.stringify(state.project),snapshot);assert.deepEqual(state.project.adoptions,[]);
await visible()[0].items[0].handlers.click();
assert.equal(state.activeCandidateId,'matched');assert.equal(visible()[1].open,false);
assert.equal(JSON.stringify(state.project),snapshot);
''')

    @unittest.skipUnless(shutil.which('node'), 'Node required for Candidate volume UI flow')
    def test_volume_chains_branches_and_reload_keep_one_main_row(self):
        self.run_candidate_list_scenario(r'''
state.project.candidates=[raw,adjusted('gain1','raw'),adjusted('gain2','gain1'),adjusted('gain3','raw')];
assert.deepEqual(candidateVolumeGroups(activeRepairCandidates()).map(versionIds),[['gain3','raw','gain1','gain2']]);
renderCandidates();assert.equal(elements.candidateCountBadge.textContent,'1');
assert.equal(visible()[1].open,false);
state.project=JSON.parse(JSON.stringify(state.project)); // No session-only hiding flag.
renderCandidates();assert.equal(elements.candidateCountBadge.textContent,'1');
assert.equal(visible()[1].items[0].textContent,'調整前・別の音量 (3)');
assert.deepEqual(calls,[]);
''')

    @unittest.skipUnless(shutil.which('node'), 'Node required for Candidate volume UI flow')
    def test_adopted_version_is_never_folded_and_rejected_adjustment_does_not_hide_raw(self):
        self.run_candidate_list_scenario(r'''
state.project.candidates=[raw,adjusted('gain1','raw'),adjusted('gain2','gain1')];
state.project.adoptions=[{candidate_id:'gain1',repair_id:'repair_one'}];
renderCandidates();
assert.equal(candidateVolumeGroups(activeRepairCandidates())[0].current.candidate.candidate_id,'gain1');
assert.ok(visible()[0].items[0].className.includes('is-adopted'));
assert.equal(actions(visible()[0]).find(a=>a.textContent==='Adopt').disabled,true);
state.project.adoptions=[];
state.project.candidate_rejections=[{candidate_id:'gain1'},{candidate_id:'gain2'}];
renderCandidates();
assert.equal(candidateVolumeGroups(activeRepairCandidates())[0].current.candidate.candidate_id,'raw');
assert.equal(actions(visible()[0]).find(a=>a.textContent==='Adopt').disabled,false);
state.project.candidate_rejections.push({candidate_id:'raw'});
renderCandidates();
assert.equal(candidateVolumeGroups(activeRepairCandidates())[0].current.candidate.candidate_id,'gain2');
assert.equal(actions(visible()[0]).find(a=>a.textContent==='Adopt').disabled,true);
assert.deepEqual(calls,[]);
''')

    @unittest.skipUnless(shutil.which('node'), 'Node required for Candidate volume UI flow')
    def test_undo_missing_cross_repair_or_future_source_never_hides_unrelated_candidates(self):
        self.run_candidate_list_scenario(r'''
state.project.candidates=[raw];renderCandidates();
assert.equal(elements.candidateCountBadge.textContent,'1');assert.equal(visible().length,1);
state.project.candidates=[raw,adjusted('orphan','missing')];
assert.equal(candidateVolumeGroups(state.project.candidates).length,2);
state.project.candidates=[raw,{...adjusted('other','raw'),repair_id:'repair_other'}];
assert.equal(candidateVolumeGroups(state.project.candidates).length,2);
state.project.candidates=[adjusted('future','raw'),raw];
assert.equal(candidateVolumeGroups(state.project.candidates).length,2);
state.project.candidates=[raw,adjusted('self','self')];
assert.equal(candidateVolumeGroups(state.project.candidates).length,2);
state.project.candidates=[raw,adjusted('gain','raw')];state.reviewMode=true;
renderCandidates();assert.equal(elements.candidateCountBadge.textContent,'2');
assert.ok(visible().every(row=>row.tagName==='div')); // Blind review keeps its existing candidate set.
assert.deepEqual(calls,[]);
''')

    @unittest.skipUnless(shutil.which('node'), 'Node required for Candidate volume UI flow')
    def test_slider_and_auto_are_read_only_latest_response_wins_and_position_is_preserved(self):
        app = Path('src/vocal_repairer/static/app.js').read_text(encoding='utf-8')
        block = app[app.index('  function resetCandidateVolume('):app.index('  async function matchCandidateVolume(')]
        conflict = app[app.index('  function candidateAdoptionConflictReason('):app.index('  function renderCandidates(')]
        harness = r'''
const assert=require('node:assert/strict'), API='/api';
const candidate={candidate_id:'candidate_raw',repair_id:'repair_1',producer:{kind:'manual_import'},render_span:{start_sample:10,end_sample:90}};
const project={project_id:'project_1',document_revision:7,history_state:{head_revision_id:'head_1'},candidates:[candidate],adoptions:[]};
const state={project,activeCandidateId:candidate.candidate_id,volumeDraft:null,volumeBusy:false,volumeGeneration:0,
  busyCount:0,contextBusy:false,contextAudio:null,playing:true,auditionMode:'contextB',playbackGeneration:0};
const keys=['candidateVolumePanel','candidateVolumeDb','candidateVolumeRange','candidateVolumeDown','candidateVolumeUp',
  'candidateVolumeAuto','candidateVolumeReset','candidateVolumePlay','candidateVolumeSave','candidateVolumeStatus'];
const elements=Object.fromEntries(keys.map(key=>[key,{value:'',disabled:false,hidden:false,textContent:''}]));
const activeCandidate=()=>project.candidates.find(c=>c.candidate_id===state.activeCandidateId);
const isCandidateRejected=()=>false,isCandidateAdopted=()=>false,activeCandidateQualitySummaries=()=>[];
const contextBindingMatchesProject=(d,p)=>d.projectId===p.project_id&&d.revision===p.document_revision&&d.head===p.history_state.head_revision_id;
const calls=[],played=[],errors=[],revoked=[];let timer,hold=false,resolveFirst;
const setTimeout=fn=>{timer=fn;return 1},clearTimeout=()=>{timer=null};
const URL={createObjectURL:b=>'blob:'+b,revokeObjectURL:u=>revoked.push(u)};
const currentPlaybackSample=()=>42;
const stopPlayback=()=>{state.playing=false;++state.playbackGeneration};
const clearContextAudio=()=>{if(state.contextAudio)revoked.push(state.contextAudio.bUrl);state.contextAudio=null;};
const renderProject=()=>renderCandidateVolume(),updateControls=()=>{};
let rowRefreshes=0,rowAdoptDisabled=false;
const renderCandidates=()=>{++rowRefreshes;rowAdoptDisabled=state.volumeBusy||state.volumeDraft.gainDb!==0;renderCandidateVolume()};
const playFrom=async s=>{played.push(s);state.playing=true};
const handleError=e=>errors.push(e);
async function request(url,options){calls.push({url,options});
  if(!options)return project;
  if(hold){hold=false;await new Promise(resolve=>resolveFirst=resolve)}
  const gainDb=options.json.gain_db??12;
  if(gainDb===24)throw new Error('clipping');
  return {blob:String(gainDb),gainDb};}
(async()=>{
  renderCandidateVolume();assert.equal(elements.candidateVolumeSave.disabled,true);
  changeCandidateVolume(3.5);assert.equal(state.volumeDraft.gainDb,3.5);
  assert.equal(calls.length,0);assert.equal(elements.candidateVolumeSave.disabled,true);
  hold=true;const old=previewCandidateVolume(3.5,false);
  changeCandidateVolume(4);await previewCandidateVolume(4,false);
  resolveFirst();await old;
  assert.equal(state.volumeDraft.previewGainDb,4);assert.equal(state.contextAudio.bUrl,'blob:4');
  assert.deepEqual(played,[42]); // No return to render start and stale response never plays.
  assert.equal(elements.candidateVolumeSave.disabled,false);
  await previewCandidateVolume(null,false);
  assert.equal(state.volumeDraft.gainDb,12);assert.equal(state.volumeDraft.previewGainDb,12);
  assert.ok(!Object.hasOwn(calls.find(c=>c.options&&!Object.hasOwn(c.options.json,'gain_db')).options.json,'gain_db'));
  changeCandidateVolume(24);await previewCandidateVolume(24,true);
  assert.equal(elements.candidateVolumeSave.disabled,true);assert.equal(errors.length,1);
  assert.equal(state.volumeDraft.previewGainDb,null);
  const beforeZero=rowRefreshes;
  changeCandidateVolume(0);await previewCandidateVolume(0,false);
  assert.equal(state.volumeBusy,false);assert.equal(state.volumeDraft.previewGainDb,0);
  assert.ok(rowRefreshes>beforeZero);assert.equal(rowAdoptDisabled,false);
  assert.equal(project.candidates.length,1);assert.deepEqual(project.adoptions,[]);
  assert.ok(calls.filter(c=>c.options).every(c=>c.url.endsWith('/volume-preview')));
  resetCandidateVolume();assert.equal(state.volumeDraft,null);
})().catch(e=>{console.error(e);process.exitCode=1});
'''
        result = subprocess.run([shutil.which('node'), '-e', "const t = text => text;\n" + conflict + block + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which('node'), 'Node required for Candidate volume UI flow')
    def test_explicit_button_snapshot_request_selects_derived_candidate_without_adoption_or_inference(self):
        app = Path('src/vocal_repairer/static/app.js').read_text(encoding='utf-8')
        self.assertIn('addAction(t("音量を調整"), contextBBlocked || state.busyCount > 0', app)
        method = app[app.index('  async function matchCandidateVolume('):app.index('  async function rejectCandidate(')]
        harness = r'''
const assert=require('node:assert/strict'), API='/api';
const project={project_id:'project_1',document_revision:7,history_state:{head_revision_id:'head_1'},
  candidates:[{candidate_id:'candidate_raw'}],adoptions:[]};
const draft={projectId:'project_1',candidateId:'candidate_raw',revision:7,head:'head_1',gainDb:5.5,previewGainDb:5.5};
const state={project,busyCount:0,volumeDraft:draft,volumeBusy:false}, calls=[],selected=[],errors=[],statuses=[];
const contextBindingMatchesProject=(d,p)=>d.projectId===p.project_id&&d.revision===p.document_revision&&d.head===p.history_state.head_revision_id;
let failure=false,hold=false,release;
const stopPlayback=()=>{},renderCandidates=()=>{},showToast=()=>{};
const setBusy=b=>state.busyCount+=b?1:-1;
const setStatus=(...s)=>statuses.push(s),handleError=e=>errors.push(e);
const applyProject=p=>state.project=p;
const selectCandidate=async id=>selected.push(id);
async function request(url,options){calls.push({url,options});
  if(hold)await new Promise(r=>release=r);
  if(failure)throw new Error('clipping');
  return {...project,document_revision:8,candidates:[...project.candidates,{candidate_id:'candidate_matched'}]};}
(async()=>{
  hold=true;
  const pending=matchCandidateVolume('candidate_raw');
  await matchCandidateVolume('candidate_raw');
  assert.equal(calls.length,1); // No double click publication.
  release();await pending;
  assert.equal(calls[0].url,'/api/projects/project_1/candidates/candidate_raw/match-volume');
  assert.deepEqual(calls[0].options,{method:'POST',json:{document_revision:7,head_revision_id:'head_1',gain_db:5.5}});
  assert.deepEqual(selected,['candidate_matched']);
  assert.deepEqual(state.project.adoptions,[]);
  assert.equal(state.busyCount,0);
  failure=true;hold=false;
  state.project=project;
  draft.previewGainDb=null;
  await matchCandidateVolume('candidate_raw');
  assert.equal(calls.length,1); // Saving is disabled until this exact gain was previewed.
  draft.previewGainDb=5.5;
  state.volumeBusy=true;
  await matchCandidateVolume('candidate_raw');
  assert.equal(calls.length,1);
  state.volumeBusy=false;
  await matchCandidateVolume('candidate_raw');
  assert.equal(errors.length,1);
  assert.equal(state.busyCount,0);
  assert.deepEqual(selected,['candidate_matched']);
  assert.ok(calls.every(c=>!c.url.includes('vevo2')&&!c.url.includes('adoptions')));
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
        result = subprocess.run([shutil.which('node'), '-e', "const t = text => text;\n" + method + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
