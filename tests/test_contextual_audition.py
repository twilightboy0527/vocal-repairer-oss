"""Contextual A/B reads one Project snapshot without registering or adopting audio."""
from array import array
from hashlib import sha256
from unittest.mock import patch
from urllib.parse import urlencode
import unittest

from tests import test_server
from vocal_repairer.audio import (AdoptedCandidate, PCM16Audio, compose_candidates,
                                  decode_pcm16_wav, encode_pcm16_wav)
from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.errors import ConflictError


class ContextualAuditionTests(unittest.TestCase):
    setUp = test_server.LocalServerTests.setUp
    tearDown = test_server.LocalServerTests.tearDown
    _request = test_server.LocalServerTests._request

    def project(self, count=100):
        store = self.server.project_store
        project = store.create_project('context', 44_100)
        project_id = project['project_id']
        cover = PCM16Audio(44_100, 1, array('h', [100] * count))
        project = store.set_track(project_id, 'current_cover', encode_pcm16_wav(cover), 'cover.wav')
        return project, cover

    def candidate(self, project_id, render, blend, values):
        store = self.server.project_store
        spans = RepairSpans(blend, render, blend)
        project = store.create_repair(project_id, {'spans': spans.to_dict()})
        repair_id = project['repairs'][-1]['repair_id']
        before = {item['candidate_id'] for item in project['candidates']}
        wav = encode_pcm16_wav(PCM16Audio(44_100, 1, array('h', values)))
        project = store.import_candidate(project_id, repair_id, wav, 'candidate.wav')
        candidate_id = next(item['candidate_id'] for item in project['candidates']
                            if item['candidate_id'] not in before)
        return project, candidate_id, spans

    def context(self, project, candidate_id, side, *, revision=None, head=None):
        project_id = project['project_id']
        query = urlencode({'document_revision': project['document_revision'] if revision is None else revision,
                           'head_revision_id': project['history_state']['head_revision_id'] if head is None else head})
        route = f'/api/projects/{project_id}/candidates/{candidate_id}/context/{side}.wav?{query}'
        status, headers, payload = self._request('GET', route, headers={'Cookie': self.cookie})
        return status, headers, payload

    def files(self, project_id):
        root = self.server.project_store.projects_root / project_id
        return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob('*')
                if path.is_file() and path.name != '.write.lock'}

    def test_no_adoption_full_length_exact_and_read_only(self):
        project, cover = self.project()
        project_id = project['project_id']
        project, candidate_id, spans = self.candidate(project_id, SampleSpan(10, 30),
                                                      SampleSpan(15, 25), [400] * 20)
        store = self.server.project_store
        before = self.files(project_id)
        export_before = store.export_full_wav(project_id)
        status_a, headers_a, wav_a = self.context(project, candidate_id, 'a')
        status_b, headers_b, wav_b = self.context(project, candidate_id, 'b')
        self.assertEqual((status_a, status_b), (200, 200))
        self.assertEqual((headers_a['Content-Type'], headers_b['Content-Type']), ('audio/wav', 'audio/wav'))
        a, b = decode_pcm16_wav(wav_a), decode_pcm16_wav(wav_b)
        self.assertEqual((a.sample_rate, a.channels, a.frame_count), (44_100, 1, 100))
        self.assertEqual((b.sample_rate, b.channels, b.frame_count), (44_100, 1, 100))
        self.assertEqual(wav_a, export_before)
        self.assertEqual(sha256(wav_a).digest(), sha256(export_before).digest())
        self.assertEqual(a.samples, cover.samples)
        expected_b = compose_candidates(cover, [AdoptedCandidate(candidate_id,
            store.candidate_audio(project_id, candidate_id), spans)])
        self.assertEqual(b.samples, expected_b.samples)
        self.assertEqual(sha256(wav_b).digest(), sha256(encode_pcm16_wav(expected_b)).digest())
        self.assertEqual(b.samples[:15], a.samples[:15])
        self.assertEqual(b.samples[25:], a.samples[25:])
        self.assertEqual(self.files(project_id), before)
        self.assertEqual(store.export_full_wav(project_id), export_before)
        after = store.get_project(project_id)
        self.assertEqual(after['document_revision'], project['document_revision'])
        self.assertEqual(after['history_state']['head_revision_id'], project['history_state']['head_revision_id'])
        self.assertEqual(len(after['candidates']), len(project['candidates']))
        self.assertEqual(after['adoptions'], [])

    def test_existing_adoption_is_in_a_and_only_selected_candidate_is_added_to_b(self):
        project, cover = self.project()
        project_id = project['project_id']
        project, c1, s1 = self.candidate(project_id, SampleSpan(5, 25), SampleSpan(10, 20), [200] * 20)
        project, c2, s2 = self.candidate(project_id, SampleSpan(45, 65), SampleSpan(50, 60), [300] * 20)
        store = self.server.project_store
        project = store.adopt_candidate(project_id, c1)
        before = self.files(project_id)
        a = decode_pcm16_wav(self.context(project, c2, 'a')[2])
        b = decode_pcm16_wav(self.context(project, c2, 'b')[2])
        expected_a = compose_candidates(cover, [AdoptedCandidate(c1, store.candidate_audio(project_id, c1), s1)])
        expected_b = compose_candidates(cover, [AdoptedCandidate(c1, store.candidate_audio(project_id, c1), s1),
                                                AdoptedCandidate(c2, store.candidate_audio(project_id, c2), s2)])
        self.assertEqual(a.samples, expected_a.samples)
        self.assertEqual(b.samples, expected_b.samples)
        self.assertEqual(encode_pcm16_wav(a), store.export_full_wav(project_id))
        self.assertEqual(a.samples[:50], b.samples[:50])
        self.assertEqual(a.samples[60:], b.samples[60:])
        self.assertEqual([item['candidate_id'] for item in store.get_project(project_id)['adoptions']], [c1])
        self.assertEqual(self.files(project_id), before)

    def test_nonzero_local_render_origin_is_applied_once(self):
        project, cover = self.project(5_000)
        project_id = project['project_id']
        project, candidate_id, _ = self.candidate(project_id, SampleSpan(1_000, 4_000),
                                                  SampleSpan(1_500, 3_500), list(range(3_000)))
        a = decode_pcm16_wav(self.context(project, candidate_id, 'a')[2])
        b = decode_pcm16_wav(self.context(project, candidate_id, 'b')[2])
        self.assertEqual(a.samples, cover.samples)
        self.assertEqual(b.frame_count, 5_000)
        self.assertEqual(b.samples[1_499], 100)
        self.assertEqual(b.samples[1_500], 500)
        self.assertEqual(b.samples[3_499], 2_499)
        self.assertEqual(b.samples[3_500], 100)

    def test_full_project_overlay_artifact_with_local_blend(self):
        project, cover = self.project()
        project_id = project['project_id']
        completed = array('h', cover.samples)
        completed[40:50] = array('h', [700] * 10)
        project, candidate_id, _ = self.candidate(project_id, SampleSpan(0, 100),
                                                  SampleSpan(40, 50), completed)
        a = decode_pcm16_wav(self.context(project, candidate_id, 'a')[2])
        b = decode_pcm16_wav(self.context(project, candidate_id, 'b')[2])
        self.assertEqual(a.samples, cover.samples)
        self.assertEqual(b.samples, completed)
        self.assertEqual(b.samples[:40], a.samples[:40])
        self.assertEqual(b.samples[50:], a.samples[50:])

    def test_adopted_and_conflicting_candidates_allow_a_but_block_b(self):
        project, _ = self.project()
        project_id = project['project_id']
        project, c1, _ = self.candidate(project_id, SampleSpan(10, 35), SampleSpan(15, 30), [200] * 25)
        project, c2, _ = self.candidate(project_id, SampleSpan(20, 45), SampleSpan(25, 40), [300] * 25)
        store = self.server.project_store
        project = store.adopt_candidate(project_id, c1)
        before = self.files(project_id)
        exported = store.export_full_wav(project_id)
        for cid in (c1, c2):
            status, _, wav = self.context(project, cid, 'a')
            self.assertEqual(status, 200)
            self.assertEqual(wav, exported)
            self.assertEqual(decode_pcm16_wav(wav).samples, decode_pcm16_wav(exported).samples)
            self.assertEqual(self.context(project, cid, 'b')[0], 409)
        self.assertEqual((decode_pcm16_wav(exported).sample_rate,
                          decode_pcm16_wav(exported).frame_count), (44_100, 100))
        self.assertEqual(sha256(self.context(project, c1, 'a')[2]).digest(), sha256(exported).digest())
        self.assertEqual(self.files(project_id), before)

    def test_rejected_candidate_allows_read_only_a_but_blocks_b(self):
        project, _ = self.project()
        project_id = project['project_id']
        project, candidate_id, _ = self.candidate(project_id, SampleSpan(10, 30),
                                                  SampleSpan(15, 25), [400] * 20)
        project = self.server.project_store.reject_candidate(project_id, candidate_id, {
            'document_revision': project['document_revision'],
            'head_revision_id': project['history_state']['head_revision_id'],
        })
        before = self.files(project_id)
        exported = self.server.project_store.export_full_wav(project_id)
        self.assertEqual(self.context(project, candidate_id, 'a')[2], exported)
        self.assertEqual(self.context(project, candidate_id, 'a')[0], 200)
        self.assertEqual(self.context(project, candidate_id, 'b')[0], 409)
        self.assertEqual(self.files(project_id), before)

    def test_same_repair_alternative_is_not_a_replacement_preview(self):
        project, _ = self.project()
        project_id = project['project_id']
        project, c1, _ = self.candidate(project_id, SampleSpan(10, 30), SampleSpan(15, 25), [200] * 20)
        store = self.server.project_store
        repair_id = project['repairs'][0]['repair_id']
        project = store.import_candidate(project_id, repair_id,
            encode_pcm16_wav(PCM16Audio(44_100, 1, array('h', [300] * 20))), 'alternative.wav')
        c2 = next(item['candidate_id'] for item in project['candidates'] if item['candidate_id'] != c1)
        project = store.adopt_candidate(project_id, c1)
        before = self.files(project_id)
        self.assertEqual(self.context(project, c2, 'b')[0], 409)
        self.assertEqual(self.files(project_id), before)

    def test_same_length_cover_replacement_rejects_stale_candidate(self):
        project, _ = self.project()
        project_id = project['project_id']
        project, candidate_id, _ = self.candidate(project_id, SampleSpan(10, 30),
                                                  SampleSpan(15, 25), [400] * 20)
        store = self.server.project_store
        changed = encode_pcm16_wav(PCM16Audio(44_100, 1, array('h', [101] * 100)))
        project = store.set_track(project_id, 'current_cover', changed, 'new-cover.wav')
        before = self.files(project_id)
        for side in ('a', 'b'):
            self.assertEqual(self.context(project, candidate_id, side)[0], 409)
        self.assertEqual(self.files(project_id), before)

    def test_stale_expected_snapshot_and_mutation_during_composition(self):
        project, _ = self.project()
        project_id = project['project_id']
        project, candidate_id, _ = self.candidate(project_id, SampleSpan(10, 30),
                                                  SampleSpan(15, 25), [400] * 20)
        store = self.server.project_store
        before = self.files(project_id)
        self.assertEqual(self.context(project, candidate_id, 'a', revision=project['document_revision'] - 1)[0], 409)
        self.assertEqual(self.context(project, candidate_id, 'b', head='revision_' + '0' * 32)[0], 409)
        self.assertEqual(self.files(project_id), before)
        original_compose = compose_candidates
        mutated = False

        def mutate_during_composition(base, candidates):
            nonlocal mutated
            if not mutated:
                mutated = True
                span = SampleSpan(70, 75)
                store.create_repair(project_id, {'spans': RepairSpans(span, span, span).to_dict()})
            return original_compose(base, candidates)

        with patch('vocal_repairer.project_store.compose_candidates', side_effect=mutate_during_composition):
            status, _, _ = self.context(project, candidate_id, 'b')
        self.assertEqual(status, 409)
        latest = store.get_project(project_id)
        self.assertEqual(latest['document_revision'], project['document_revision'] + 1)
        self.assertEqual(len(latest['candidates']), 1)
        self.assertEqual(latest['adoptions'], [])

    def test_mutation_during_wav_encoding_rejects_before_response(self):
        project, _ = self.project()
        project_id = project['project_id']
        project, candidate_id, _ = self.candidate(project_id, SampleSpan(10, 30),
                                                  SampleSpan(15, 25), [400] * 20)
        store = self.server.project_store
        original_encode = encode_pcm16_wav
        mutated = False

        def mutate_during_encode(audio):
            nonlocal mutated
            if not mutated:
                mutated = True
                span = SampleSpan(70, 75)
                store.create_repair(project_id, {'spans': RepairSpans(span, span, span).to_dict()})
            return original_encode(audio)

        with patch('vocal_repairer.project_store.encode_pcm16_wav', side_effect=mutate_during_encode):
            status, _, _ = self.context(project, candidate_id, 'a')
        self.assertEqual(status, 409)
        latest = store.get_project(project_id)
        self.assertEqual(latest['document_revision'], project['document_revision'] + 1)
        self.assertEqual(latest['adoptions'], [])


if __name__ == '__main__':
    unittest.main()
