"""Explicit margin resolution preserves prior adoptions and the auditioned PCM."""
from array import array
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import unittest

from tests import test_contextual_audition
from vocal_repairer.audio import AdoptedCandidate, PCM16Audio, compose_candidates, decode_pcm16_wav, encode_pcm16_wav
from vocal_repairer.domain import MARGIN_OVERLAP_POLICY, RepairSpans, SampleSpan, validate_project_document
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.project_store import ProjectStore


class MarginOverlapTests(unittest.TestCase):
    setUp = test_contextual_audition.ContextualAuditionTests.setUp
    tearDown = test_contextual_audition.ContextualAuditionTests.tearDown
    _request = test_contextual_audition.ContextualAuditionTests._request
    project = test_contextual_audition.ContextualAuditionTests.project
    context = test_contextual_audition.ContextualAuditionTests.context
    files = test_contextual_audition.ContextualAuditionTests.files

    def add(self, pid, semantic, blend, level):
        store = self.server.project_store
        spans = RepairSpans(SampleSpan(*semantic), SampleSpan(0, 100), SampleSpan(*blend))
        p = store.create_repair(pid, {'spans': spans.to_dict()})
        p = store.import_candidate(pid, p['repairs'][-1]['repair_id'],
            encode_pcm16_wav(PCM16Audio(44_100, 1, array('h', [level] * 100))), 'local.wav')
        return p, p['candidates'][-1]['candidate_id'], spans

    def fixture(self, *, semantic=(31, 45), blend=(25, 50)):
        p, base = self.project()
        pid = p['project_id']
        p, first, s1 = self.add(pid, (15, 30), (10, 35), 200)
        p, second, s2 = self.add(pid, semantic, blend, 300)
        p = self.server.project_store.adopt_candidate(pid, first)
        return p, first, second, s1, s2, base

    @staticmethod
    def consent(p, resolve=True):
        return {'document_revision': p['document_revision'],
                'head_revision_id': p['history_state']['head_revision_id'], 'resolve_margin_overlap': resolve}

    def test_read_only_b_gain_and_explicit_adoption_export_undo_redo_exact(self):
        p, first, second, s1, s2, base = self.fixture()
        store, pid = self.server.project_store, p['project_id']
        prior = store.export_full_wav(pid)
        raw = store.candidate_wav_bytes(pid, second)
        files = self.files(pid)
        status, _, b = self.context(p, second, 'b')
        self.assertEqual(status, 200, b)
        self.assertEqual(self.context(p, second, 'a')[2], prior)
        expected = compose_candidates(base, [
            AdoptedCandidate(cid, store.candidate_audio(pid, cid), spans)
            for cid, spans in ((first, s1), (second, s2))])
        self.assertEqual(b, encode_pcm16_wav(expected))
        a, mixed = decode_pcm16_wav(prior).samples, decode_pcm16_wav(b).samples
        self.assertEqual(a[:25], mixed[:25])
        self.assertEqual(a[50:], mixed[50:])
        snapshot = {k: v for k, v in self.consent(p).items() if k != 'resolve_margin_overlap'}
        preview, _ = store.preview_candidate_volume(pid, second, {**snapshot, 'gain_db': 2})
        self.assertEqual(self.files(pid), files)
        for value in (None, self.consent(p, False)):
            with self.assertRaises(ConflictError):
                store.adopt_candidate(pid, second, value)
        self.assertEqual(self.files(pid), files)
        p = store.match_candidate_volume(pid, second, {**snapshot, 'gain_db': 2})
        adjusted = p['candidates'][-1]['candidate_id']
        self.assertEqual(store.export_full_wav(pid), prior)
        self.assertEqual(store.candidate_wav_bytes(pid, second), raw)
        self.assertEqual(self.context(p, adjusted, 'b')[2], preview)
        old_adoptions = copy.deepcopy(p['adoptions'])
        before_adopt = copy.deepcopy(p)
        p = store.adopt_candidate(pid, adjusted, self.consent(p))
        self.assertEqual(len(p['adoptions']), 2)
        for old in old_adoptions:
            actual = next(a for a in p['adoptions'] if a['adoption_id'] == old['adoption_id'])
            self.assertEqual(actual, {**old, 'composition_policy': MARGIN_OVERLAP_POLICY})
        self.assertTrue(all(a['composition_policy'] == MARGIN_OVERLAP_POLICY for a in p['adoptions']))
        self.assertEqual(store.export_full_wav(pid), preview)
        self.assertEqual(store.track_audio(pid, 'current_cover').samples, base.samples)
        self.assertEqual(store.candidate_wav_bytes(pid, second), raw)
        undone = store.undo(pid)
        self.assertEqual(undone['adoptions'], before_adopt['adoptions'])
        self.assertEqual(store.export_full_wav(pid), prior)
        redone = store.redo(pid)
        self.assertEqual(redone['adoptions'], p['adoptions'])
        self.assertEqual(store.export_full_wav(pid), preview)

    def test_semantic_overlap_rejects_context_gain_and_even_explicit_adoption(self):
        p, _, second, _, _, _ = self.fixture(semantic=(29, 45))
        store, pid = self.server.project_store, p['project_id']
        files = self.files(pid)
        self.assertEqual(self.context(p, second, 'b')[0], 409)
        payload = {k: v for k, v in self.consent(p).items() if k != 'resolve_margin_overlap'}
        for operation in (store.preview_candidate_volume, store.match_candidate_volume):
            with self.assertRaises(ConflictError):
                operation(pid, second, {**payload, 'gain_db': 1})
        with self.assertRaises(ConflictError):
            store.adopt_candidate(pid, second, self.consent(p))
        self.assertEqual(self.files(pid), files)

    def test_touching_half_open_semantics_and_transitive_region_are_resolvable(self):
        p, _, second, _, _, _ = self.fixture(semantic=(30, 45))
        pid, store = p['project_id'], self.server.project_store
        # A draft bridge remains part of the existing Composite semantics.
        p = store.create_repair(pid, {'spans': RepairSpans(
            SampleSpan(60, 65), SampleSpan(0, 100), SampleSpan(45, 80)).to_dict()})
        p, third, _ = self.add(pid, (70, 75), (68, 85), 400)
        self.assertEqual(len(p['composite_repair_regions']), 1)
        p = store.adopt_candidate(pid, second, self.consent(p))
        b = self.context(p, third, 'b')[2]
        p = store.adopt_candidate(pid, third, self.consent(p))
        self.assertEqual(len(p['adoptions']), 3)
        self.assertEqual(store.export_full_wav(pid), b)

    def test_http_consent_strict_validation_and_stale_snapshot_do_not_mutate(self):
        p, _, second, _, _, _ = self.fixture()
        pid = p['project_id']
        route = f'/api/projects/{pid}/adoptions/{second}'
        files = self.files(pid)
        valid = self.consent(p)
        cases = [b'', b'{', b'null', b'[]', b'{}']
        values = [{**valid, 'document_revision': True}, {**valid, 'document_revision': 1.5},
                  {**valid, 'resolve_margin_overlap': 1}, {**valid, 'extra': 1},
                  {**valid, 'head_revision_id': ''}, {**valid, 'resolve_margin_overlap': False},
                  {**valid, 'document_revision': p['document_revision'] - 1},
                  {**valid, 'head_revision_id': 'revision_' + '0' * 32}]
        cases.extend(json.dumps(v).encode() for v in values)
        for body in cases:
            status, _, response = self._request('POST', route, body,
                {'X-VR-Token': self.token, 'Content-Type': 'application/json'})
            self.assertIn(status, (400, 409), response)
            self.assertEqual(self.files(pid), files)
        status, _, response = self._request('POST', route, json.dumps(valid).encode(),
            {'X-VR-Token': self.token, 'Content-Type': 'application/json'})
        self.assertEqual(status, 200, response)
        self.assertEqual(len(json.loads(response)['adoptions']), 2)

    def test_persisted_resolution_requires_known_policy_and_disjoint_targets(self):
        p, _, second, _, _, _ = self.fixture()
        p = self.server.project_store.adopt_candidate(p['project_id'], second, self.consent(p))
        validate_project_document(p)
        for policy in ('single_candidate_blend_phase_1', 'unknown', None):
            invalid = copy.deepcopy(p)
            invalid['adoptions'][0]['composition_policy'] = policy
            with self.assertRaises(ValidationError):
                validate_project_document(invalid)
        # Domain validation is independent of the HTTP/store consent path.
        from vocal_repairer.domain import build_composite_regions, repair_revision_sha256
        invalid = copy.deepcopy(p)
        r = invalid['repairs'][1]
        r['spans']['semantic_span']['start_sample'] = 29
        invalid['candidates'][1]['repair_revision_sha256'] = repair_revision_sha256(r)
        invalid['composite_repair_regions'] = build_composite_regions(invalid['repairs'])
        with self.assertRaisesRegex(ValidationError, 'semantic targets'):
            validate_project_document(invalid)

    def test_competing_explicit_adoptions_from_one_snapshot_cannot_both_succeed(self):
        p, first, second, _, _, _ = self.fixture()
        pid, store = p['project_id'], self.server.project_store
        p, third, _ = self.add(pid, (51, 60), (48, 65), 400)
        other = ProjectStore(store.projects_root.parent)
        gate = threading.Barrier(2)

        def adopt(which, cid):
            gate.wait(timeout=5)
            try:
                which.adopt_candidate(pid, cid, self.consent(p))
                return 'success'
            except ConflictError:
                return 'conflict'

        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(adopt, s, c) for s, c in ((store, second), (other, third))]
            self.assertCountEqual([j.result(timeout=10) for j in jobs], ['success', 'conflict'])
        after = store.get_project(pid)
        self.assertEqual(len(after['adoptions']), 2)
        self.assertIn(first, [a['candidate_id'] for a in after['adoptions']])
        self.assertEqual(after['document_revision'], p['document_revision'] + 1)

    def test_existing_resolution_does_not_allow_same_repair_context_replacement(self):
        p, _, second, _, _, _ = self.fixture()
        pid, store = p['project_id'], self.server.project_store
        p = store.adopt_candidate(pid, second, self.consent(p))
        cid = p['candidates'][1]['repair_id']
        p = store.import_candidate(pid, cid, encode_pcm16_wav(
            PCM16Audio(44_100, 1, array('h', [500] * 100))), 'alternative.wav')
        alternative = p['candidates'][-1]['candidate_id']
        files = self.files(pid)
        self.assertEqual(self.context(p, alternative, 'b')[0], 409)
        with self.assertRaises(ConflictError):
            store.adopt_candidate(pid, alternative, self.consent(p))
        self.assertEqual(self.files(pid), files)
