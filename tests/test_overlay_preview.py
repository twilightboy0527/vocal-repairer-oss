from array import array
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from hashlib import sha256
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from vocal_repairer.audio import (PCM16Audio, AdoptedCandidate, compose_candidates,
                                  encode_pcm16_wav, decode_pcm16_wav, slice_audio, overlay_audio)
from tests import test_server
from vocal_repairer.quality import pcm_sha256
from vocal_repairer.errors import ConflictError, VocalRepairerError
from vocal_repairer.artifacts import _write_immutable
from vocal_repairer.artifacts import ArtifactStore
from vocal_repairer.domain import RepairSpans, SampleSpan, repair_revision_sha256, validate_project_document
from vocal_repairer.project_store import ProjectStore


class OverlayPreviewTests(unittest.TestCase):
    setUp = test_server.LocalServerTests.setUp
    tearDown = test_server.LocalServerTests.tearDown
    _request = test_server.LocalServerTests._request
    _json_request = test_server.LocalServerTests._json_request

    def body(self):
        def wav(samples):
            return base64.b64encode(encode_pcm16_wav(PCM16Audio(44100, 1, array('h', samples)))).decode()
        return dict(source_wav=wav([99, 10, 20, 30, 99]), target_wav=wav([100] * 8),
                    source_start_sample=1, source_end_sample=4, placement_sample=2,
                    attenuation_span=dict(start_sample=3, end_sample=6),
                    source_gain_db=20, target_gain_db=-20)

    def bound_body(self):
        store = self.server.project_store
        project = store.create_project('preview provenance', 44100)
        body = self.body()
        project = store.set_track(project['project_id'], 'current_cover',
                                  base64.b64decode(body['target_wav']), 'target.wav')
        return body | dict(project_id=project['project_id'], document_revision=project['document_revision'],
                           head_revision_id=project['history_state']['head_revision_id'])

    def assert_no_preview(self):
        directory = self.server.project_store.data_root / 'overlay-previews'
        self.assertEqual(list(directory.glob('*.wav')), [])
        self.assertEqual(list(directory.glob('*.json')), [])

    def test_bound_preview_records_identity_hashes_and_preserves_history(self):
        body = self.bound_body()
        store = self.server.project_store
        before = store.get_project(body['project_id'])
        history_dir = store.projects_root / body['project_id'] / 'history'
        history = {p: p.read_bytes() for p in history_dir.rglob('*.json')}
        with patch.object(store, 'import_candidate', side_effect=AssertionError('no Candidate')), \
             patch.object(store, 'adopt_candidate', side_effect=AssertionError('no adoption')):
            status, result = self._json_request('POST', '/api/overlay-previews', body, token=True)
        self.assertEqual(status, 201, result)
        self.assertTrue(result['provenance_recorded'])
        path = Path(result['path'])
        self.assertRegex(path.stem, r'^[0-9a-f]{32}$')
        record = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        artifact = before['artifacts'][before['tracks']['current_cover']['canonical_artifact_id']]
        self.assertEqual(record['record_version'], 1)
        self.assertTrue(record['created_at'])
        self.assertEqual(record['preview_id'], path.stem)
        self.assertEqual(result['audio_url'], f'/api/overlay-previews/{path.name}')
        self.assertEqual(record['project'], {k: body[k] for k in ('project_id', 'document_revision', 'head_revision_id')})
        self.assertEqual(record['target'], dict(artifact_id=artifact['artifact_id'], blob_sha256=artifact['blob_sha256'],
                         pcm_sha256=pcm_sha256(decode_pcm16_wav(base64.b64decode(body['target_wav'])))))
        self.assertEqual(record['preview'], dict(wav_sha256=sha256(path.read_bytes()).hexdigest().upper(),
                          pcm_sha256=pcm_sha256(decode_pcm16_wav(path.read_bytes()))))
        self.assertEqual(record['audio'], dict(sample_rate=44100, channels=1, sample_width_bytes=2, sample_count=8))
        self.assertEqual(before, store.get_project(body['project_id']))
        self.assertEqual(history, {p: p.read_bytes() for p in history_dir.rglob('*.json')})

    def test_bound_target_format_length_and_pcm_mismatch_fail_before_generation(self):
        body = self.bound_body()
        for rate, channels, samples in ((48000, 1, [100]*8), (44100, 2, [100]*16),
                                       (44100, 1, [100]*9), (44100, 1, [101]*8)):
            with self.subTest(rate=rate, channels=channels, samples=samples):
                target = encode_pcm16_wav(PCM16Audio(rate, channels, array('h', samples)))
                with patch('vocal_repairer.server.overlay_audio', side_effect=AssertionError('must not generate')):
                    status, _ = self._json_request('POST', '/api/overlay-previews',
                        body | dict(target_wav=base64.b64encode(target).decode()), token=True)
                self.assertEqual(status, 400)
        self.assert_no_preview()

    def test_bound_revision_mismatch(self):
        body = self.bound_body()
        status, _ = self._json_request('POST', '/api/overlay-previews', body | dict(document_revision=0), token=True)
        self.assertEqual(status, 409)
        self.assert_no_preview()

    def test_non_pcm16_target_rejected_before_generation(self):
        import io
        import wave
        body = self.bound_body()
        stream = io.BytesIO()
        with wave.open(stream, 'wb') as writer:
            writer.setnchannels(1)
            writer.setsampwidth(3)
            writer.setframerate(44100)
            writer.writeframes(b'\x00' * 24)
        with patch('vocal_repairer.server.overlay_audio', side_effect=AssertionError('must not generate')):
            status, _ = self._json_request('POST', '/api/overlay-previews',
                body | dict(target_wav=base64.b64encode(stream.getvalue()).decode()), token=True)
        self.assertGreaterEqual(status, 400)
        self.assertLess(status, 500)
        self.assert_no_preview()

    def test_bound_head_mismatch(self):
        body = self.bound_body()
        status, _ = self._json_request('POST', '/api/overlay-previews', body | dict(head_revision_id='revision_old'), token=True)
        self.assertEqual(status, 409)
        self.assert_no_preview()

    def test_partial_binding_never_falls_back_to_unbound(self):
        for extra in (dict(project_id=None), dict(document_revision=1), dict(project_id='wrong')):
            status, _ = self._json_request('POST', '/api/overlay-previews', self.body() | extra, token=True)
            self.assertEqual(status, 400)
        self.assert_no_preview()

    def test_project_change_during_generation_rejected_before_publication(self):
        body = self.bound_body()
        def changing_overlay(*args, **kwargs):
            result = overlay_audio(*args, **kwargs)
            self.server.project_store.set_track(body['project_id'], 'current_cover',
                                               base64.b64decode(body['target_wav']), 'new-identity.wav')
            return result
        with patch('vocal_repairer.server.overlay_audio', side_effect=changing_overlay):
            status, _ = self._json_request('POST', '/api/overlay-previews', body, token=True)
        self.assertEqual(status, 409)
        self.assert_no_preview()

    def test_current_cover_blob_tampering_during_generation_rejected(self):
        body = self.bound_body()
        store = self.server.project_store
        project = store.get_project(body['project_id'])
        artifact = project['artifacts'][project['tracks']['current_cover']['canonical_artifact_id']]
        def changing_overlay(*args, **kwargs):
            result = overlay_audio(*args, **kwargs)
            path = store.projects_root / body['project_id'] / artifact['relative_path']
            path.write_bytes(encode_pcm16_wav(PCM16Audio(44100, 1, array('h', [101]*8))))
            return result
        with patch('vocal_repairer.server.overlay_audio', side_effect=changing_overlay):
            status, _ = self._json_request('POST', '/api/overlay-previews', body, token=True)
        self.assertEqual(status, 400)
        self.assert_no_preview()

    def test_legacy_preview_remains_unchanged_without_backfill(self):
        result = self.server.create_overlay_preview(self.body())
        path = Path(result['path'])
        payload = path.read_bytes()
        self.assertFalse(result['provenance_recorded'])
        self.server.create_overlay_preview(self.bound_body())
        self.assertEqual(path.read_bytes(), payload)
        self.assertFalse(path.with_suffix('.json').exists())
        status, _, played = self._request('GET', result['audio_url'], headers={'Cookie': self.cookie})
        self.assertEqual(status, 200)
        self.assertEqual(played, payload)

    def test_duplicate_preview_id_refused_even_for_identical_bytes(self):
        body = self.bound_body()
        with patch('vocal_repairer.server.secrets.token_hex', return_value='a'*32):
            result = self.server.create_overlay_preview(body)
            path = Path(result['path'])
            saved = (path.read_bytes(), path.with_suffix('.json').read_bytes())
            with self.assertRaises(ConflictError):
                self.server.create_overlay_preview(body)
            self.assertEqual(saved, (path.read_bytes(), path.with_suffix('.json').read_bytes()))

    def test_json_publication_failure_removes_new_wav(self):
        body = self.bound_body()
        def fail_json(path, payload):
            if path.suffix == '.json':
                raise OSError('simulated publication failure')
            _write_immutable(path, payload)
        with patch('vocal_repairer.project_store._write_immutable', side_effect=fail_json):
            with self.assertRaises(OSError):
                self.server.create_overlay_preview(body)
        self.assert_no_preview()

    def test_existing_json_alone_also_reserves_preview_id(self):
        body = self.bound_body()
        directory = self.server.project_store.data_root / 'overlay-previews'
        directory.mkdir()
        metadata = directory / ('b'*32 + '.json')
        metadata.write_bytes(b'old incomplete record')
        with patch('vocal_repairer.server.secrets.token_hex', return_value='b'*32):
            with self.assertRaises(ConflictError):
                self.server.create_overlay_preview(body)
        self.assertEqual(metadata.read_bytes(), b'old incomplete record')
        self.assertFalse(metadata.with_suffix('.wav').exists())

    def promotion_fixture(self):
        body = self.bound_body()
        store = self.server.project_store
        full = SampleSpan(0, 8)
        project = store.create_repair(body['project_id'], {'spans': RepairSpans(full, full, full).to_dict()})
        body.update(document_revision=project['document_revision'],
                    head_revision_id=project['history_state']['head_revision_id'])
        result = self.server.create_overlay_preview(body)
        path = Path(result['path'])
        self.assertRegex(path.stem, r'^[0-9a-f]{32}$')
        return project, path

    def ui_prepare_and_preview(self, project_id, body):
        route = f'/api/projects/{project_id}'
        geometry = {key: body[key] for key in ('source_start_sample', 'source_end_sample',
                                               'placement_sample', 'attenuation_span')}
        status, prepared = self._json_request('POST', route + '/repairs/prepare-overlay', geometry, token=True)
        self.assertEqual(status, 200, prepared)
        status, current = self._json_request('GET', route, token=True)
        self.assertEqual(status, 200)
        self.assertEqual(current['document_revision'], prepared['document_revision'])
        self.assertEqual(current['history_state']['head_revision_id'], prepared['head_revision_id'])
        saved = self.promotion_state(project_id)
        payload = body | {k: prepared[k] for k in ('project_id', 'repair_id',
                                                   'document_revision', 'head_revision_id')}
        with patch.object(self.server.project_store, 'import_candidate', side_effect=AssertionError('no import')):
            status, result = self._json_request('POST', '/api/overlay-previews', payload, token=True)
        self.assertEqual(status, 201, result)
        self.assertTrue(result['provenance_recorded'])
        self.assertEqual(saved, self.promotion_state(project_id))
        path = Path(result['path'])
        self.assertRegex(path.stem, r'^v2_[0-9a-f]{32}$')
        self.assertEqual(result['audio_url'], f'/api/overlay-previews/{path.name}')
        record = json.loads(path.with_suffix('.json').read_bytes())
        self.assertEqual(record['preview_id'], path.stem)
        self.assertEqual(record['project'], {k: prepared[k] for k in ('project_id', 'document_revision', 'head_revision_id')})
        self.assertEqual(record['record_version'], 2)
        self.assertEqual(record['repair']['repair_id'], prepared['repair_id'])
        status, _, wav = self._request('GET', result['audio_url'], headers={'Cookie': self.cookie})
        self.assertEqual(status, 200)
        return prepared, wav

    def test_ui_sequence_records_post_prepare_revision_for_create_and_reuse(self):
        body = self.bound_body()
        created, first = self.ui_prepare_and_preview(body['project_id'], self.body())
        reused, second = self.ui_prepare_and_preview(body['project_id'], self.body())
        self.assertTrue(created['created'])
        self.assertEqual(reused, created | {'created': False})
        self.assertEqual(first, second)

    @unittest.skipUnless(Path('work/chao-chao-dolce-case04-canonical-overlap-01/manifest.json').is_file(),
                         'Optional local Case 04 assets unavailable')
    def test_case04_prepare_preview_flow_matches_saved_success_pcm_and_wav(self):
        manifest = json.loads(Path('work/chao-chao-dolce-case04-canonical-overlap-01/manifest.json').read_text(encoding='utf-8'))
        paths = [Path(manifest[k]) for k in ('source_path', 'target_path', 'preview_path')]
        if not all(p.is_file() for p in paths):
            self.skipTest('Optional local Case 04 WAV files unavailable')
        source, target, expected = [p.read_bytes() for p in paths]
        hashes = [sha256(p.read_bytes()).hexdigest() for p in paths]
        known = '42042A68CFEE52C77DA9659278B95CCEDFF0C76161BC5FC1A00BDF442C3190F3'
        self.assertEqual(sha256(expected).hexdigest().upper(), known)
        store = self.server.project_store
        project = store.create_project('temporary Case04 regression', 44100)
        project_id = project['project_id']
        store.set_track(project_id, 'current_cover', target, 'target.wav')
        _, actual = self.ui_prepare_and_preview(project_id, {
            'source_wav': base64.b64encode(source).decode(), 'target_wav': base64.b64encode(target).decode(),
            'source_start_sample': 15096, 'source_end_sample': 31132, 'placement_sample': 13975,
            'attenuation_span': {'start_sample': 22707, 'end_sample': 30011},
            'source_gain_db': 1, 'target_gain_db': -50})
        self.assertEqual(decode_pcm16_wav(actual).frame_count, 30011)
        self.assertEqual(decode_pcm16_wav(actual).samples, decode_pcm16_wav(expected).samples)
        self.assertEqual(actual, expected)
        self.assertEqual(sha256(actual).hexdigest().upper(), known)
        self.assertEqual(hashes, [sha256(p.read_bytes()).hexdigest() for p in paths])
        self.assertEqual(store.get_project(project_id)['candidates'], [])

    def test_prepare_overlay_creates_once_then_reuses_without_history_change(self):
        body = self.bound_body()
        store = self.server.project_store
        project_id = body['project_id']
        route = f'/api/projects/{project_id}/repairs/prepare-overlay'
        before = store.get_project(project_id)
        with patch.object(store, 'create_repair', wraps=store.create_repair) as create, \
             patch.object(store, 'import_candidate', side_effect=AssertionError('no Candidate')), \
             patch('vocal_repairer.server.overlay_audio', side_effect=AssertionError('no audio generation')):
            status, result = self._json_request('POST', route, {}, token=True)
            self.assertEqual(status, 200, result)
            self.assertTrue(result['created'])
            self.assertEqual(result['project_id'], project_id)
            self.assertEqual(result['document_revision'], before['document_revision'] + 1)
            self.assertNotEqual(result['head_revision_id'], before['history_state']['head_revision_id'])
            current = store.get_project(project_id)
            self.assertEqual(current['repairs'][0]['repair_id'], result['repair_id'])
            full = SampleSpan(0, 8)
            self.assertEqual(current['repairs'][0]['spans'], RepairSpans(full, full, full).to_dict())
            _, history = store._read_head(project_id)
            self.assertEqual(history['entries'][result['head_revision_id']]['action'], 'repair_created')
            self.assertEqual(len(history['active_revision_ids']), before['history_state']['length'] + 1)
            saved = self.promotion_state(project_id)
            status, reused = self._json_request('POST', route, {}, token=True)
            self.assertEqual(status, 200)
            self.assertEqual(reused, result | {'created': False})
            self.assertEqual(saved, self.promotion_state(project_id))
            self.assertEqual(create.call_count, 1)

    def test_prepare_overlay_duplicate_repair_refused_without_mutation(self):
        body = self.bound_body()
        store = self.server.project_store
        full = SampleSpan(0, 8)
        for _ in range(2):
            store.create_repair(body['project_id'], {'spans': RepairSpans(full, full, full).to_dict()})
        before = self.promotion_state(body['project_id'])
        status, _ = self._json_request('POST', f"/api/projects/{body['project_id']}/repairs/prepare-overlay", {}, token=True)
        self.assertEqual(status, 409)
        self.assertEqual(before, self.promotion_state(body['project_id']))

    def test_prepare_overlay_distinguishes_each_span(self):
        full, short = SampleSpan(0, 8), SampleSpan(0, 7)
        # Nested-span validity means narrowing blend/render also narrows the inner spans.
        for spans in (RepairSpans(short, full, full), RepairSpans(short, full, short),
                      RepairSpans(short, short, short)):
            with self.subTest(spans=spans):
                body = self.bound_body()
                store = self.server.project_store
                previous = store.create_repair(body['project_id'], {'spans': spans.to_dict()})
                result = store.prepare_overlay_repair(body['project_id'])
                self.assertTrue(result['created'])
                current = store.get_project(body['project_id'])
                self.assertEqual(current['repairs'][0], previous['repairs'][0])
                self.assertEqual(len(current['repairs']), 2)
                self.assertEqual(current['repairs'][1]['spans'], RepairSpans(full, full, full).to_dict())

    def test_prepare_overlay_missing_or_corrupt_cover_refused_without_history_change(self):
        store = self.server.project_store
        empty = store.create_project('no cover', 44100)
        before = self.promotion_state(empty['project_id'])
        with self.assertRaises(VocalRepairerError):
            store.prepare_overlay_repair(empty['project_id'])
        self.assertEqual(before, self.promotion_state(empty['project_id']))
        body = self.bound_body()
        project = store.get_project(body['project_id'])
        artifact = project['artifacts'][project['tracks']['current_cover']['canonical_artifact_id']]
        path = store.projects_root / body['project_id'] / artifact['relative_path']
        path.write_bytes(encode_pcm16_wav(PCM16Audio(44100, 1, array('h', [101]*8))))
        before = self.promotion_state(body['project_id'])
        with self.assertRaises(VocalRepairerError):
            store.prepare_overlay_repair(body['project_id'])
        self.assertEqual(before, self.promotion_state(body['project_id']))

    def test_prepare_overlay_does_not_reuse_old_cover_repair(self):
        body = self.bound_body()
        store = self.server.project_store
        old = store.prepare_overlay_repair(body['project_id'])
        store.set_track(body['project_id'], 'current_cover',
                        encode_pcm16_wav(PCM16Audio(44100, 1, array('h', [102]*8))), 'new.wav')
        result = store.prepare_overlay_repair(body['project_id'])
        self.assertTrue(result['created'])
        self.assertNotEqual(result['repair_id'], old['repair_id'])
        project = store.get_project(body['project_id'])
        self.assertEqual(project['repairs'][0]['status'], 'stale_base')
        self.assertEqual(project['repairs'][1]['base_current_cover_artifact_id'],
                         project['tracks']['current_cover']['canonical_artifact_id'])

    def test_prepare_overlay_parallel_requests_create_only_one_repair(self):
        from concurrent.futures import ThreadPoolExecutor
        body = self.bound_body()
        store = self.server.project_store
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: store.prepare_overlay_repair(body['project_id']), range(2)))
        self.assertEqual(sorted(r['created'] for r in results), [False, True])
        self.assertEqual(results[0]['repair_id'], results[1]['repair_id'])
        self.assertEqual(results[0]['document_revision'], results[1]['document_revision'])

    def test_prepare_overlay_requires_authenticated_explicit_post(self):
        body = self.bound_body()
        before = self.promotion_state(body['project_id'])
        status, _ = self._json_request('POST', f"/api/projects/{body['project_id']}/repairs/prepare-overlay", {})
        self.assertEqual(status, 403)
        self.assertEqual(before, self.promotion_state(body['project_id']))

    def promotion_state(self, project_id):
        root = self.server.project_store.projects_root / project_id
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*')
                if p.is_file() and p.name != '.write.lock'}

    def local_promotion_fixture(self):
        body = self.bound_body()
        store = self.server.project_store
        project_id = body['project_id']
        # A second Repair makes wrong-ID/fallback checks meaningful.
        other = SampleSpan(0, 1)
        store.create_repair(project_id, {'spans': RepairSpans(other, other, other).to_dict()})
        geometry = {key: body[key] for key in ('source_start_sample', 'source_end_sample',
                                               'placement_sample', 'attenuation_span')}
        prepared = store.prepare_overlay_repair(project_id, geometry)
        body.update(repair_id=prepared['repair_id'], document_revision=prepared['document_revision'],
                    head_revision_id=prepared['head_revision_id'])
        result = self.server.create_overlay_preview(body)
        return body, Path(result['path'])

    def test_v2_provenance_fails_closed_before_candidate_mutation(self):
        body, path = self.local_promotion_fixture()
        store = self.server.project_store
        project_id = body['project_id']
        metadata = path.with_suffix('.json')
        original = metadata.read_bytes()
        current = store.get_project(project_id)
        other_id = next(r['repair_id'] for r in current['repairs'] if r['repair_id'] != body['repair_id'])
        mutations = [
            ('wrong repair_id', 'repair', 'repair_id', other_id),
            ('missing repair', 'repair', 'repair_id', 'repair_' + 'a'*32),
            ('repair revision', 'repair', 'repair_revision_sha256', '0'*64),
            ('semantic span', 'spans', 'semantic_span', SampleSpan(3, 5).to_dict()),
            ('blend span', 'spans', 'blend_span', SampleSpan(1, 6).to_dict()),
            ('render span', 'spans', 'render_span', SampleSpan(0, 7).to_dict()),
            ('project revision', 'project', 'document_revision', -1),
            ('history head', 'project', 'head_revision_id', 'revision_' + 'a'*32),
            ('Current Cover', 'target', 'artifact_id', 'artifact_' + 'a'*32),
            ('Preview hash', 'preview', 'wav_sha256', '0'*64),
            ('unknown version', None, 'record_version', 3),
        ]
        for name, section, key, value in mutations:
            with self.subTest(name=name):
                record = json.loads(original)
                if section == 'spans':
                    record['repair']['spans'][key] = value
                else:
                    (record if section is None else record[section])[key] = value
                metadata.write_text(json.dumps(record), encoding='utf-8')
                before = self.promotion_state(project_id)
                with self.assertRaises(VocalRepairerError):
                    store.promote_overlay_preview(project_id, path.stem)
                self.assertEqual(before, self.promotion_state(project_id))
        for invalid in (b'{', b'{}'):
            with self.subTest(malformed=invalid):
                metadata.write_bytes(invalid)
                before = self.promotion_state(project_id)
                with self.assertRaises(VocalRepairerError):
                    store.promote_overlay_preview(project_id, path.stem)
                self.assertEqual(before, self.promotion_state(project_id))
        record = json.loads(original)
        record.pop('repair')
        metadata.write_text(json.dumps(record), encoding='utf-8')
        before = self.promotion_state(project_id)
        with self.assertRaises(VocalRepairerError):
            store.promote_overlay_preview(project_id, path.stem)
        self.assertEqual(before, self.promotion_state(project_id))

    def test_v2_stale_repair_and_generation_mismatch_are_rejected(self):
        body, path = self.local_promotion_fixture()
        store = self.server.project_store
        project_id = body['project_id']
        before = self.promotion_state(project_id)
        for mismatch in (dict(repair_id='repair_' + 'a'*32),
                         dict(placement_sample=1),
                         dict(source_end_sample=6),
                         dict(head_revision_id='revision_' + 'a'*32)):
            with self.subTest(mismatch=mismatch):
                with self.assertRaises(VocalRepairerError):
                    self.server.create_overlay_preview(body | mismatch)
                self.assertEqual(before, self.promotion_state(project_id))
        changed = store.set_track(project_id, 'current_cover',
                                  encode_pcm16_wav(PCM16Audio(44100, 1, array('h', [101]*8))), 'next.wav')
        current_artifact = changed['artifacts'][changed['tracks']['current_cover']['canonical_artifact_id']]
        record = json.loads(path.with_suffix('.json').read_bytes())
        record['project'] = {'project_id': project_id,
                             'document_revision': changed['document_revision'],
                             'head_revision_id': changed['history_state']['head_revision_id']}
        record['target'] = {'artifact_id': current_artifact['artifact_id'],
                            'blob_sha256': current_artifact['blob_sha256'],
                            'pcm_sha256': pcm_sha256(store.track_audio(project_id, 'current_cover'))}
        path.with_suffix('.json').write_text(json.dumps(record), encoding='utf-8')
        before = self.promotion_state(project_id)
        with self.assertRaises(VocalRepairerError):
            store.promote_overlay_preview(project_id, path.stem)
        self.assertEqual(before, self.promotion_state(project_id))

    def test_local_overlay_prepare_rejects_invalid_geometry_without_history_change(self):
        body = self.bound_body()
        store = self.server.project_store
        route = f"/api/projects/{body['project_id']}/repairs/prepare-overlay"
        geometry = {key: body[key] for key in ('source_start_sample', 'source_end_sample',
                                               'placement_sample', 'attenuation_span')}
        before = self.promotion_state(body['project_id'])
        invalid = (dict(source_start_sample=-1), dict(source_end_sample=1),
                   dict(source_end_sample=True), dict(placement_sample=-1),
                   dict(placement_sample=6), dict(attenuation_span={'start_sample': 1, 'end_sample': 9}),
                   dict(attenuation_span={'start_sample': 2, 'end_sample': 2}),
                   dict(attenuation_span='bad'))
        for changes in invalid:
            with self.subTest(changes=changes):
                status, _ = self._json_request('POST', route, geometry | changes, token=True)
                self.assertEqual(status, 400)
                self.assertEqual(before, self.promotion_state(body['project_id']))

    def test_local_overlay_prepare_uses_conservative_hull_or_placed_span(self):
        store = self.server.project_store
        for placement, attenuation, expected in (
                (0, {'start_sample': 5, 'end_sample': 7}, SampleSpan(0, 7)),
                (4, None, SampleSpan(4, 6))):
            with self.subTest(placement=placement):
                body = self.bound_body()
                result = store.prepare_overlay_repair(body['project_id'], {
                    'source_start_sample': 1, 'source_end_sample': 3,
                    'placement_sample': placement, 'attenuation_span': attenuation})
                repair = next(r for r in store.get_project(body['project_id'])['repairs']
                              if r['repair_id'] == result['repair_id'])
                self.assertEqual(repair['spans'], RepairSpans(expected, SampleSpan(0, 8), expected).to_dict())

    def test_local_overlay_prepare_reuses_one_ordinary_repair_and_refuses_ambiguity(self):
        body = self.bound_body()
        store = self.server.project_store
        project_id = body['project_id']
        geometry = {key: body[key] for key in ('source_start_sample', 'source_end_sample',
                                               'placement_sample', 'attenuation_span')}
        affected, full = SampleSpan(2, 6), SampleSpan(0, 8)
        spans = RepairSpans(affected, full, affected).to_dict()
        project = store.create_repair(project_id, {'label': 'ordinary Repair', 'spans': spans})
        ordinary_id = project['repairs'][0]['repair_id']
        before = self.promotion_state(project_id)
        reused = store.prepare_overlay_repair(project_id, geometry)
        self.assertFalse(reused['created'])
        self.assertEqual(reused['repair_id'], ordinary_id)
        self.assertEqual(before, self.promotion_state(project_id))
        store.create_repair(project_id, {'label': 'another Repair', 'spans': spans})
        before = self.promotion_state(project_id)
        with self.assertRaises(ConflictError):
            store.prepare_overlay_repair(project_id, geometry)
        self.assertEqual(before, self.promotion_state(project_id))

    def test_v2_rejects_preview_changes_outside_bound_blend_before_import(self):
        body, path = self.local_promotion_fixture()
        store = self.server.project_store
        audio = decode_pcm16_wav(path.read_bytes())
        audio.samples[0] += 1  # outside the bound [2,6) region
        payload = encode_pcm16_wav(audio)
        path.write_bytes(payload)
        metadata = path.with_suffix('.json')
        record = json.loads(metadata.read_bytes())
        record['preview'] = {'wav_sha256': sha256(payload).hexdigest().upper(),
                             'pcm_sha256': pcm_sha256(audio)}
        metadata.write_text(json.dumps(record), encoding='utf-8')
        before = self.promotion_state(body['project_id'])
        with self.assertRaises(VocalRepairerError):
            store.promote_overlay_preview(body['project_id'], path.stem)
        self.assertEqual(before, self.promotion_state(body['project_id']))

    def test_v2_binding_does_not_fall_back_to_existing_full_span_repair(self):
        body = self.bound_body()
        store = self.server.project_store
        project_id = body['project_id']
        full = SampleSpan(0, 8)
        store.create_repair(project_id, {'spans': RepairSpans(full, full, full).to_dict()})
        geometry = {key: body[key] for key in ('source_start_sample', 'source_end_sample',
                                               'placement_sample', 'attenuation_span')}
        prepared = store.prepare_overlay_repair(project_id, geometry)
        body.update(repair_id=prepared['repair_id'], document_revision=prepared['document_revision'],
                    head_revision_id=prepared['head_revision_id'])
        path = Path(self.server.create_overlay_preview(body)['path'])
        metadata = path.with_suffix('.json')
        original = json.loads(metadata.read_bytes())
        self.assertRegex(path.stem, r'^v2_[0-9a-f]{32}$')
        for name, version, binding in (('missing-v2-repair', 2, None),
                                       ('v1-with-v2-repair', 1, original['repair']),
                                       ('downgraded-v2-without-repair', 1, None),
                                       ('future-version-without-repair', 3, None)):
            with self.subTest(name=name):
                record = dict(original)
                record['record_version'] = version
                if binding is None:
                    record.pop('repair')
                metadata.write_text(json.dumps(record), encoding='utf-8')
                before = self.promotion_state(project_id)
                with self.assertRaises(VocalRepairerError):
                    store.promote_overlay_preview(project_id, path.stem)
                self.assertEqual(before, self.promotion_state(project_id))

    def test_legacy_id_with_valid_v2_binding_is_rejected(self):
        project, path = self.promotion_fixture()
        store = self.server.project_store
        repair = project['repairs'][0]
        record = json.loads(path.with_suffix('.json').read_bytes())
        record['record_version'] = 2
        record['repair'] = {'repair_id': repair['repair_id'],
                            'repair_revision_sha256': repair_revision_sha256(repair),
                            'spans': repair['spans']}
        path.with_suffix('.json').write_text(json.dumps(record), encoding='utf-8')
        before = self.promotion_state(project['project_id'])
        with self.assertRaises(VocalRepairerError):
            store.promote_overlay_preview(project['project_id'], path.stem)
        self.assertEqual(before, self.promotion_state(project['project_id']))

    def test_preview_id_namespace_rejects_unsafe_paths(self):
        project, _ = self.promotion_fixture()
        store = self.server.project_store
        before = self.promotion_state(project['project_id'])
        for preview_id in ('..', '../outside', r'..\outside', 'v2_%2e%2e',
                           'v2_' + 'a'*31, 'V2_' + 'a'*32, 'a'*32 + '/outside'):
            with self.subTest(preview_id=preview_id):
                with self.assertRaises(VocalRepairerError):
                    store.promote_overlay_preview(project['project_id'], preview_id)
                self.assertEqual(before, self.promotion_state(project['project_id']))
        for path in ('v2_%2e%2e.wav', 'v2_' + 'a'*31 + '.wav', 'V2_' + 'a'*32 + '.wav'):
            with self.subTest(path=path):
                status, _, _ = self._request('GET', '/api/overlay-previews/' + path,
                                             headers={'Cookie': self.cookie})
                self.assertEqual(status, 404)
    def test_local_overlay_full_candidate_is_exact_and_keeps_regions_local(self):
        body = self.bound_body()
        store = self.server.project_store
        project_id = body['project_id']
        route = f'/api/projects/{project_id}'
        full = SampleSpan(0, 8)
        affected = SampleSpan(2, 6)
        expected_spans = RepairSpans(affected, full, affected)
        for span in (SampleSpan(0, 1), SampleSpan(6, 7)):
            store.create_repair(project_id, {'spans': RepairSpans(span, span, span).to_dict()})
        status, prepared = self._json_request('POST', route + '/repairs/prepare-overlay', {
            key: body[key] for key in ('source_start_sample', 'source_end_sample',
                                       'placement_sample', 'attenuation_span')}, token=True)
        self.assertEqual(status, 200, prepared)
        project = store.get_project(project_id)
        overlay_repair = next(r for r in project['repairs'] if r['repair_id'] == prepared['repair_id'])
        self.assertEqual(overlay_repair['spans'], expected_spans.to_dict())
        regions = project['composite_repair_regions']
        self.assertEqual(len(regions), 3)
        overlay_region = next(r for r in regions if prepared['repair_id'] in r['repair_ids'])
        self.assertEqual(overlay_region['repair_ids'], [prepared['repair_id']])
        self.assertEqual(overlay_region['blend_span'], affected.to_dict())
        self.assertEqual(overlay_region['render_span'], full.to_dict())

        body.update(project_id=project_id, repair_id=prepared['repair_id'],
                    document_revision=prepared['document_revision'],
                    head_revision_id=prepared['head_revision_id'])
        status, result = self._json_request('POST', '/api/overlay-previews', body, token=True)
        self.assertEqual(status, 201, result)
        path = Path(result['path'])
        record = json.loads(path.with_suffix('.json').read_bytes())
        self.assertEqual(record['record_version'], 2)
        self.assertEqual(record['repair'], {
            'repair_id': prepared['repair_id'],
            'repair_revision_sha256': repair_revision_sha256(overlay_repair),
            'spans': expected_spans.to_dict(),
        })
        expected = path.read_bytes()
        preview_pcm = decode_pcm16_wav(expected)
        cover = decode_pcm16_wav(base64.b64decode(body['target_wav']))
        self.assertEqual(preview_pcm.samples[:affected.start_sample], cover.samples[:affected.start_sample])
        self.assertEqual(preview_pcm.samples[affected.end_sample:], cover.samples[affected.end_sample:])
        self.assertEqual(compose_candidates(cover, [AdoptedCandidate('overlay', preview_pcm, expected_spans)]).samples,
                         preview_pcm.samples)
        status, _, audition_preview = self._request('GET', result['audio_url'], headers={'Cookie': self.cookie})
        self.assertEqual(status, 200)
        self.assertEqual(decode_pcm16_wav(audition_preview).samples, preview_pcm.samples)

        status, promoted = self._json_request('POST', route + '/candidates/overlay-preview',
                                              {'preview_id': path.stem}, token=True)
        self.assertEqual(status, 201, promoted)
        candidate = promoted['candidates'][0]
        self.assertEqual(candidate['render_span'], full.to_dict())
        artifact = promoted['artifacts'][candidate['artifact_id']]
        stored = ArtifactStore(store.projects_root / project_id).read_bytes(artifact)
        status, _, audition_b = self._request('GET', route + '/candidates/' + candidate['candidate_id'] + '/audio',
                                              headers={'Cookie': self.cookie})
        self.assertEqual(status, 200)
        for wav in (stored, audition_b):
            self.assertEqual(decode_pcm16_wav(wav).samples, preview_pcm.samples)
        self.assertEqual(promoted['adoptions'], [])
        self.assertEqual(store.get_project(project_id)['composite_repair_regions'], regions)
        status, _ = self._json_request('POST', route + '/adoptions/' + candidate['candidate_id'], {}, token=True)
        self.assertEqual(status, 200)
        status, _, exported = self._request('GET', route + '/export/full.wav', headers={'Cookie': self.cookie})
        self.assertEqual(status, 200)
        self.assertEqual(decode_pcm16_wav(exported).samples, preview_pcm.samples)
        status, _, region_wav = self._request('GET', route + '/export/region.wav?repair_id=' +
                                              prepared['repair_id'], headers={'Cookie': self.cookie})
        self.assertEqual(status, 200)
        self.assertEqual(decode_pcm16_wav(region_wav).samples,
                         preview_pcm.samples[affected.start_sample:affected.end_sample])

        other = next(r for r in promoted['repairs'] if r['spans']['blend_span'] == SampleSpan(0, 1).to_dict())
        imported = store.import_candidate(project_id, other['repair_id'],
                                          encode_pcm16_wav(PCM16Audio(44100, 1, array('h', [222]))), 'other.wav')
        other_candidate = next(c for c in imported['candidates'] if c['repair_id'] == other['repair_id'])
        adopted = store.adopt_candidate(project_id, other_candidate['candidate_id'])
        self.assertEqual({a['repair_id'] for a in adopted['adoptions']},
                         {prepared['repair_id'], other['repair_id']})

    def test_promotion_import_audition_adoption_export_exact_and_provenance_unchanged(self):
        project, path = self.promotion_fixture()
        store = self.server.project_store
        project_id = project['project_id']
        route = f'/api/projects/{project_id}'
        evidence = path.with_suffix('.json').read_bytes()
        expected = path.read_bytes()
        with patch.object(store, 'import_candidate', wraps=store.import_candidate) as importing, \
             patch('vocal_repairer.server.overlay_audio', side_effect=AssertionError('no generation')):
            status, updated = self._json_request('POST', route + '/candidates/overlay-preview',
                                                {'preview_id': path.stem}, token=True)
        self.assertEqual(status, 201, updated)
        self.assertEqual(importing.call_count, 1)
        self.assertEqual(updated['document_revision'], project['document_revision'] + 1)
        self.assertNotEqual(updated['history_state']['head_revision_id'], project['history_state']['head_revision_id'])
        _, history = store._read_head(project_id)
        self.assertEqual(history['entries'][updated['history_state']['head_revision_id']]['action'], 'candidate_imported')
        self.assertEqual(updated['adoptions'], [])
        self.assertEqual(len(updated['candidates']), 1)
        candidate = updated['candidates'][0]
        artifact = updated['artifacts'][candidate['artifact_id']]
        stored = ArtifactStore(store.projects_root / project_id).read_bytes(artifact)
        status, _, audition = self._request('GET', route + '/candidates/' + candidate['candidate_id'] + '/audio',
                                            headers={'Cookie': self.cookie})
        self.assertEqual(status, 200)
        before_retry = self.promotion_state(project_id)
        status, _ = self._json_request('POST', route + '/candidates/overlay-preview', {'preview_id': path.stem}, token=True)
        self.assertEqual(status, 409)
        self.assertEqual(before_retry, self.promotion_state(project_id))
        status, _ = self._json_request('POST', route + '/adoptions/' + candidate['candidate_id'], {}, token=True)
        self.assertEqual(status, 200)
        status, _, exported = self._request('GET', route + '/export/full.wav', headers={'Cookie': self.cookie})
        self.assertEqual(status, 200)
        for actual in (stored, audition, exported):
            self.assertEqual(decode_pcm16_wav(actual).samples, decode_pcm16_wav(expected).samples)
            self.assertEqual(actual, expected)
            self.assertEqual(sha256(actual).digest(), sha256(expected).digest())
        self.assertEqual(path.with_suffix('.json').read_bytes(), evidence)

    def test_promotion_provenance_mismatches_leave_project_and_artifacts_unchanged(self):
        project, path = self.promotion_fixture()
        metadata = path.with_suffix('.json')
        original = metadata.read_bytes()
        changes = [(None, 'record_version', 2), (None, 'preview_id', 'a'*32),
                   ('project', 'project_id', 'project_'+'a'*32), ('project', 'document_revision', -1),
                   ('project', 'head_revision_id', 'revision_'+'a'*32),
                   ('target', 'artifact_id', 'wrong'), ('target', 'blob_sha256', '0'*64),
                   ('target', 'pcm_sha256', '0'*64), ('preview', 'wav_sha256', '0'*64),
                   ('preview', 'pcm_sha256', '0'*64), ('audio', 'sample_rate', 48000),
                   ('audio', 'channels', 2), ('audio', 'sample_width_bytes', 3), ('audio', 'sample_count', 9)]
        before = self.promotion_state(project['project_id'])
        for section, key, value in changes:
            with self.subTest(section=section, key=key):
                record = json.loads(original)
                (record if section is None else record[section])[key] = value
                metadata.write_text(json.dumps(record), encoding='utf-8')
                evidence = metadata.read_bytes()
                status, _ = self._json_request('POST', f"/api/projects/{project['project_id']}/candidates/overlay-preview",
                                               {'preview_id': path.stem}, token=True)
                self.assertEqual(status, 409)
                self.assertEqual(before, self.promotion_state(project['project_id']))
                self.assertEqual(metadata.read_bytes(), evidence)

    def test_promotion_missing_or_broken_provenance_and_missing_wav(self):
        project, path = self.promotion_fixture()
        metadata = path.with_suffix('.json')
        original = metadata.read_bytes()
        before = self.promotion_state(project['project_id'])
        for invalid in (None, b'{', b'{}'):
            with self.subTest(invalid=invalid):
                if invalid is None:
                    metadata.unlink()
                else:
                    metadata.write_bytes(invalid)
                with self.assertRaises(VocalRepairerError):
                    self.server.project_store.promote_overlay_preview(project['project_id'], path.stem)
                self.assertEqual(before, self.promotion_state(project['project_id']))
        metadata.write_bytes(original)
        path.unlink()
        with self.assertRaises(VocalRepairerError):
            self.server.project_store.promote_overlay_preview(project['project_id'], path.stem)
        self.assertEqual(before, self.promotion_state(project['project_id']))

    def test_promotion_wrong_length_even_with_matching_preview_hashes(self):
        project, path = self.promotion_fixture()
        preview = PCM16Audio(44100, 1, array('h', [1]*7))
        payload = encode_pcm16_wav(preview)
        path.write_bytes(payload)
        metadata = path.with_suffix('.json')
        record = json.loads(metadata.read_bytes())
        record['preview'] = dict(wav_sha256=sha256(payload).hexdigest().upper(), pcm_sha256=pcm_sha256(preview))
        metadata.write_text(json.dumps(record), encoding='utf-8')
        before = self.promotion_state(project['project_id'])
        with self.assertRaises(VocalRepairerError):
            self.server.project_store.promote_overlay_preview(project['project_id'], path.stem)
        self.assertEqual(before, self.promotion_state(project['project_id']))

    def test_promotion_compose_mismatch_does_not_save_candidate(self):
        project, path = self.promotion_fixture()
        before = self.promotion_state(project['project_id'])
        wrong = PCM16Audio(44100, 1, array('h', [0]*8))
        with patch('vocal_repairer.project_store.compose_candidates', return_value=wrong):
            with self.assertRaises(VocalRepairerError):
                self.server.project_store.promote_overlay_preview(project['project_id'], path.stem)
        self.assertEqual(before, self.promotion_state(project['project_id']))

    def test_promotion_import_failure_preserves_project_and_orphan_blobs(self):
        project, path = self.promotion_fixture()
        store = self.server.project_store
        project_id = project['project_id']
        before = store.get_project(project_id)
        history_path = store._history_path(project_id)
        history_before = history_path.read_bytes()
        payload = path.read_bytes()
        digest = sha256(payload).hexdigest().upper()
        artifacts = ArtifactStore(store.projects_root / project_id)
        blobs = [artifacts.project_directory / artifacts._relative_blob_path(category, digest, '.wav')
                 for category in ('source', 'canonical', 'generated')]
        self.assertTrue(all(not blob.exists() for blob in blobs))
        with patch.object(store, '_mutate', side_effect=ConflictError('precommit failure')):
            with self.assertRaises(ConflictError):
                store.promote_overlay_preview(project_id, path.stem)
        self.assertEqual(before, store.get_project(project_id))
        self.assertEqual(history_before, history_path.read_bytes())
        self.assertEqual(before['candidates'], [])
        self.assertEqual(before['adoptions'], [])
        for blob in blobs:
            self.assertEqual(blob.read_bytes(), payload)

    def test_failed_promotion_does_not_delete_blob_used_by_concurrent_manual_import(self):
        project, path = self.promotion_fixture()
        store_a = self.server.project_store
        store_b = ProjectStore(store_a.data_root)
        project_id = project['project_id']
        repair_id = project['repairs'][0]['repair_id']
        payload = path.read_bytes()
        digest = sha256(payload).hexdigest().upper()
        artifacts = ArtifactStore(store_a.projects_root / project_id)
        blob = artifacts.project_directory / artifacts._relative_blob_path('generated', digest, '.wav')
        self.assertFalse(blob.exists())
        before = store_a.get_project(project_id)
        history_path = store_a._history_path(project_id)
        history_before = history_path.read_bytes()

        b_read_project = threading.Event()
        b_may_write_blobs = threading.Event()
        a_at_mutation = threading.Event()
        b_at_mutation = threading.Event()
        b_may_mutate = threading.Event()
        original_b_get_project = store_b.get_project
        original_b_mutate = store_b._mutate
        first_b_read = True

        def pause_after_b_read(*args, **kwargs):
            nonlocal first_b_read
            current = original_b_get_project(*args, **kwargs)
            if first_b_read:
                first_b_read = False
                b_read_project.set()
                if not b_may_write_blobs.wait(10):
                    raise AssertionError('manual import was not released after Project read')
            return current

        def fail_a_mutation(*args, **kwargs):
            a_at_mutation.set()
            b_may_write_blobs.set()
            if not b_at_mutation.wait(10):
                raise AssertionError('manual import did not publish the shared blob')
            raise ConflictError('simulated promotion precommit failure')

        def pause_before_b_mutation(*args, **kwargs):
            b_at_mutation.set()
            if not b_may_mutate.wait(10):
                raise AssertionError('manual import mutation was not released')
            return original_b_mutate(*args, **kwargs)

        with patch.object(store_b, 'get_project', side_effect=pause_after_b_read), \
             patch.object(store_b, '_mutate', side_effect=pause_before_b_mutation), \
             patch.object(store_a, '_mutate', side_effect=fail_a_mutation):
            with ThreadPoolExecutor(max_workers=2) as pool:
                manual = pool.submit(store_b.import_candidate, project_id, repair_id, payload, 'manual-same.wav')
                try:
                    self.assertTrue(b_read_project.wait(10))
                    promotion = pool.submit(store_a.promote_overlay_preview, project_id, path.stem)
                    self.assertTrue(a_at_mutation.wait(10))
                    self.assertTrue(blob.exists())
                    self.assertTrue(b_at_mutation.wait(10))
                    with self.assertRaises(ConflictError):
                        promotion.result(timeout=10)
                    self.assertEqual(before, store_a.get_project(project_id))
                    self.assertEqual(history_before, history_path.read_bytes())
                    self.assertTrue(blob.exists())
                finally:
                    b_may_write_blobs.set()
                    b_may_mutate.set()
                imported = manual.result(timeout=10)

        self.assertEqual(len(imported['candidates']), 1)
        self.assertEqual(imported['adoptions'], [])
        candidate = imported['candidates'][0]
        artifact = imported['artifacts'][candidate['artifact_id']]
        self.assertEqual(artifact['artifact_id'], candidate['artifact_id'])
        self.assertEqual(artifact['blob_sha256'], digest)
        self.assertEqual(artifacts.resolve_path(artifact), blob)
        self.assertEqual(artifacts.read_bytes(artifact), payload)
        self.assertEqual(store_b.candidate_audio(project_id, candidate['candidate_id']).samples,
                         decode_pcm16_wav(payload).samples)
        self.assertEqual(store_b.candidate_wav_bytes(project_id, candidate['candidate_id']), payload)
        validate_project_document(imported)
        self.assertEqual(imported['document_revision'], before['document_revision'] + 1)
        head = imported['history_state']['head_revision_id']
        self.assertEqual(store_b._read_head(project_id)[1]['entries'][head]['action'], 'candidate_imported')

    def test_promotion_requires_existing_full_span_repair(self):
        body = self.bound_body()
        result = self.server.create_overlay_preview(body)
        before = self.promotion_state(body['project_id'])
        with self.assertRaises(ConflictError):
            self.server.project_store.promote_overlay_preview(body['project_id'], Path(result['path']).stem)
        self.assertEqual(before, self.promotion_state(body['project_id']))

    def test_promotion_refuses_existing_adoption(self):
        project, path = self.promotion_fixture()
        store = self.server.project_store
        project_id = project['project_id']
        imported = store.import_candidate(project_id, project['repairs'][0]['repair_id'], path.read_bytes(), 'manual.wav')
        adopted = store.adopt_candidate(project_id, imported['candidates'][0]['candidate_id'])
        body = self.body() | dict(project_id=project_id, document_revision=adopted['document_revision'],
                                  head_revision_id=adopted['history_state']['head_revision_id'])
        fresh = self.server.create_overlay_preview(body)
        before = self.promotion_state(project_id)
        with self.assertRaises(ConflictError):
            store.promote_overlay_preview(project_id, Path(fresh['path']).stem)
        self.assertEqual(before, self.promotion_state(project_id))

    def test_promotion_serializes_validation_and_import_against_other_writer(self):
        import threading
        from vocal_repairer.project_store import _exclusive_project_write_lock
        project, path = self.promotion_fixture()
        store = self.server.project_store
        acquired = threading.Event()
        attempting = threading.Event()
        threads = []
        original = store.import_candidate
        def locked_import(*args, **kwargs):
            def writer():
                attempting.set()
                with _exclusive_project_write_lock(store.projects_root / project['project_id'] / 'history' / '.write.lock'):
                    acquired.set()
            thread = threading.Thread(target=writer)
            threads.append(thread)
            thread.start()
            self.assertTrue(attempting.wait(1))
            self.assertFalse(acquired.wait(0.1))
            return original(*args, **kwargs)
        with patch.object(store, 'import_candidate', side_effect=locked_import):
            store.promote_overlay_preview(project['project_id'], path.stem)
        threads[0].join(2)
        self.assertTrue(acquired.is_set())

    def test_routes_forward_arguments_save_playable_wav_without_project_mutation(self):
        store = self.server.project_store
        project = store.create_project('untouched', 44100)
        before = store.get_project(project['project_id'])
        with patch('vocal_repairer.server.slice_audio', wraps=slice_audio) as slicing, \
             patch('vocal_repairer.server.overlay_audio', wraps=overlay_audio) as overlay, \
             patch.object(store, 'import_candidate', side_effect=AssertionError('no candidate')), \
             patch.object(store, 'adopt_candidate', side_effect=AssertionError('no adoption')):
            status, result = self._json_request('POST', '/api/overlay-previews', self.body(), token=True)
        self.assertEqual(status, 201)
        self.assertEqual(slicing.call_args.args[1].to_dict(), dict(start_sample=1, end_sample=4))
        self.assertEqual(overlay.call_args.args[1].samples.tolist(), [10, 20, 30])
        self.assertEqual(overlay.call_args.kwargs['placement_sample'], 2)
        self.assertEqual(overlay.call_args.kwargs['attenuation_span'].to_dict(), dict(start_sample=3, end_sample=6))
        self.assertEqual(overlay.call_args.kwargs['source_gain_db'], 20)
        self.assertEqual(overlay.call_args.kwargs['target_gain_db'], -20)
        status, headers, wav = self._request('GET', result['audio_url'], headers={'Cookie': self.cookie})
        self.assertEqual(status, 200)
        self.assertEqual(headers['Content-Type'], 'audio/wav')
        self.assertEqual(Path(result['path']).read_bytes(), wav)
        decoded = decode_pcm16_wav(wav)
        self.assertEqual(decoded.samples.tolist(), [100, 100, 200, 210, 310, 10, 100, 100])
        self.assertFalse(result['candidate_registered'])
        self.assertEqual(before, store.get_project(project['project_id']))

    def test_invalid_requests_do_not_create_preview(self):
        invalid = [dict(source_start_sample=4), dict(source_start_sample=-1), dict(source_end_sample=6),
                   dict(placement_sample=6), dict(placement_sample=1.5), dict(placement_sample=-1),
                   dict(attenuation_span=dict(start_sample=3, end_sample=9)),
                   dict(attenuation_span=dict(start_sample=5, end_sample=5)),
                   dict(attenuation_span=dict(start_sample=-1, end_sample=2)),
                   dict(source_gain_db=float('nan')), dict(target_gain_db=float('inf')),
                   dict(source_gain_db='bad'), dict(source_gain_db=100),
                   dict(source_wav='not base64'), dict(target_wav=base64.b64encode(b'not wav').decode())]
        for changes in invalid:
            with self.subTest(changes=changes):
                status, result = self._json_request('POST', '/api/overlay-previews', self.body() | changes, token=True)
                self.assertGreaterEqual(status, 400)
                self.assertLess(status, 500)
                self.assertIn('error', result)
        self.assertFalse((self.server.project_store.data_root / 'overlay-previews').exists())

    def test_format_mismatch_rejected_without_conversion(self):
        for rate, channels in ((48000, 1), (44100, 2)):
            body = self.body()
            body['source_wav'] = base64.b64encode(encode_pcm16_wav(
                PCM16Audio(rate, channels, array('h', [1] * 10)))).decode()
            status, _ = self._json_request('POST', '/api/overlay-previews', body, token=True)
            self.assertEqual(status, 400)
        self.assertFalse((self.server.project_store.data_root / 'overlay-previews').exists())

    def test_none_attenuation_and_unique_outputs(self):
        body = self.body() | dict(attenuation_span=None, target_gain_db=-50, source_gain_db=0)
        _, first = self._json_request('POST', '/api/overlay-previews', body, token=True)
        _, second = self._json_request('POST', '/api/overlay-previews', body, token=True)
        self.assertNotEqual(first['path'], second['path'])
        self.assertEqual(Path(first['path']).read_bytes(), Path(second['path']).read_bytes())
        self.assertEqual(decode_pcm16_wav(Path(first['path']).read_bytes()).samples.tolist(),
                         [100, 100, 110, 120, 130, 100, 100, 100])

    def test_read_and_write_require_session(self):
        status, _ = self._json_request('POST', '/api/overlay-previews', self.body())
        self.assertEqual(status, 403)
        self.connection.close()
        status, _, _ = self._request('GET', '/api/overlay-previews/' + 'a' * 32 + '.wav')
        self.assertEqual(status, 403)

    def test_ui_has_explicit_inputs_safe_defaults_and_preview_only_route(self):
        status, _, html = self._request('GET', '/')
        self.assertEqual(status, 200)
        text = html.decode()
        for field in ('Source', 'Target', 'Start', 'End', 'Placement', 'AttStart', 'AttEnd', 'SourceGain', 'TargetGain'):
            self.assertIn(f'id="overlay{field}"', text)
        self.assertIn('id="overlayAttenuate" type="checkbox" />', text)
        _, _, js = self._request('GET', '/app.js')
        block = js.decode().split('function bindOverlayPreview()', 1)[1].split('function collectElements()', 1)[0]
        self.assertIn('/overlay-previews', block)
        self.assertNotIn('/candidates', block)
        self.assertNotIn('/adoptions', block)
        self.assertIn('15096', block)
        self.assertIn('Number.isSafeInteger', block)
        self.assertIn('Number.isFinite', block)


if __name__ == '__main__':
    unittest.main()
