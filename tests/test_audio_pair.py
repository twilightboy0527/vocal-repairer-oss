from array import array
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from vocal_repairer.audio import PCM16Audio, decode_pcm16_wav, encode_pcm16_wav
from vocal_repairer.audio_pair import canonicalize_pair, load_audio_source, prepare_canonical_pair
from vocal_repairer.cli import build_parser, main
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import UnsupportedAudioError, ValidationError
from vocal_repairer.generation.media_tools import MediaToolProfile, QualifiedMediaToolRunner
from vocal_repairer.generation.media_tools import MediaToolFailure
from tests.helpers import wav_fixture


class PairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.g = self.root / "guide.wav"
        self.t = self.root / "target.wav"
        self.g.write_bytes(encode_pcm16_wav(PCM16Audio(44100, 2, array('h', [1000, 3000] * 882))))
        self.t.write_bytes(wav_fixture(sample_rate=48000, seconds=.03))

    def prepare(self, **kwargs):
        options = dict(case_id="synthetic", guide_path=self.g, target_path=self.t,
                       guide_range=SampleSpan(100, 541), target_range=SampleSpan(300, 780),
                       canonical_sample_rate=48000, output_directory=self.root / "out")
        options.update(kwargs)
        return prepare_canonical_pair(**options)

    def test_independent_ranges_stereo_resample_manifest_and_originals(self):
        originals = [self.g.read_bytes(), self.t.read_bytes()]
        pair, paths = self.prepare()
        g, t = map(decode_pcm16_wav, (pair.guide_wav, pair.target_wav))
        self.assertEqual((g.sample_rate, g.channels, g.frame_count), (48000, 1, 480))
        self.assertEqual((t.sample_rate, t.channels, t.frame_count), (48000, 1, 480))
        self.assertEqual(set(g.samples), {2000})
        original_target = decode_pcm16_wav(originals[1])
        self.assertEqual(t.samples, original_target.samples[300:780])
        self.assertEqual([self.g.read_bytes(), self.t.read_bytes()], originals)
        m = json.loads(paths['manifest'].read_text(encoding='utf-8'))
        self.assertEqual(m, pair.manifest)
        self.assertTrue(m['created_at'].endswith('Z'))
        self.assertEqual(m['canonical_format'], 'PCM_16')
        self.assertEqual(m['canonical_sample_count'], 480)
        for role, payload, path, span in zip(('guide', 'target'), originals, (self.g, self.t),
                                            (SampleSpan(100, 541), SampleSpan(300, 780))):
            record = m['inputs'][role]
            self.assertEqual(record['original_path'], str(path.resolve()))
            self.assertEqual(record['original_sha256'], sha256(payload).hexdigest().upper())
            self.assertEqual(record['selected_range'], span.to_dict())
            self.assertEqual(record['selected_duration_fraction'], {'numerator': 1, 'denominator': 100})
            self.assertEqual(record['output_sha256'], sha256(paths[role].read_bytes()).hexdigest().upper())
        self.assertEqual(m['inputs']['guide']['source_sample_count'], 882)
        self.assertEqual(m['inputs']['guide']['source_channels'], 2)
        self.assertEqual(m['inputs']['guide']['conversion']['resampler'], 'audio_core_linear')

    def test_mismatch_fails_without_outputs(self):
        with self.assertRaisesRegex(ValidationError, 'GUIDE=480, TARGET=481'):
            self.prepare(target_range=SampleSpan(300, 781))
        self.assertFalse((self.root/'out').exists())

    def test_bounds_empty_rate_and_missing_range_fail(self):
        for options in [dict(guide_range=SampleSpan(0, 883)), dict(canonical_sample_rate=24000),
                        dict(guide_range=None), dict(case_id='')]:
            with self.subTest(options=options), self.assertRaises(ValidationError):
                self.prepare(**options)
        for start, end in [(-1, 10), (1, 1), (2, 1), (True, 4), (0.1, 4)]:
            with self.assertRaises(ValidationError):
                SampleSpan(start, end)
        self.assertFalse((self.root/'out').exists())

    def test_equal_rounded_durations_not_automatic_length_adjustment(self):
        # 1/44100 and 1/48000 both map to 1 frame at 44100 by the existing rounding rule.
        pair, _ = self.prepare(guide_range=SampleSpan(1, 2), target_range=SampleSpan(2, 3),
                               canonical_sample_rate=44100)
        self.assertEqual(pair.manifest['canonical_sample_count'], 1)
        self.assertFalse(pair.manifest['inputs']['guide']['conversion']['automatic_length_adjustment'])

    def test_no_overwrite_even_when_output_contains_input(self):
        original = self.g.read_bytes()
        with self.assertRaisesRegex(ValidationError, 'already exists'):
            self.prepare(output_directory=self.root)
        self.assertEqual(self.g.read_bytes(), original)
        self.prepare()
        with self.assertRaises(ValidationError):
            self.prepare()

    def test_downsample_to_project_44100(self):
        pair, _ = self.prepare(canonical_sample_rate=44100)
        self.assertEqual(decode_pcm16_wav(pair.target_wav).frame_count, 441)
        self.assertEqual(pair.manifest['inputs']['target']['conversion']['target_sample_rate'], 44100)

    def test_partial_write_failure_cleans_only_new_output(self):
        original_open = Path.open

        def fail_target(path, *args, **kwargs):
            if path.name == 'target-canonical.wav':
                raise OSError('simulated disk failure')
            return original_open(path, *args, **kwargs)

        with patch.object(Path, 'open', fail_target), self.assertRaises(OSError):
            self.prepare()
        self.assertFalse((self.root/'out').exists())
        self.assertTrue(self.g.is_file())
        self.assertTrue(self.t.is_file())

    def test_cli_media_failure_is_reported_without_server_or_output(self):
        args = ['canonicalize-pair', '--case-id', 'cli', '--guide', str(self.g), '--target', str(self.t),
                '--guide-start', '100', '--guide-end', '541', '--target-start', '300', '--target-end', '780',
                '--canonical-sample-rate', '48000', '--output-dir', str(self.root/'cli')]
        with patch('vocal_repairer.cli.prepare_canonical_pair', side_effect=MediaToolFailure('FAIL', 'decoder failed')):
            with redirect_stderr(io.StringIO()) as error:
                self.assertEqual(main(args), 2)
                self.assertIn('decoder failed', error.getvalue())
        self.assertFalse((self.root/'cli').exists())

    def test_pcm16_needs_no_external_decoder_and_missing_decoder_fails(self):
        self.assertEqual(load_audio_source(self.g).decoding['decoder'], 'audio_core_pcm16_wav')
        bad = self.root/'unsupported.flac'
        bad.write_bytes(b'not audio')
        with self.assertRaises(UnsupportedAudioError):
            load_audio_source(bad)

    def test_cli_is_thin_and_does_not_start_server(self):
        args = ['canonicalize-pair', '--case-id', 'cli', '--guide', str(self.g), '--target', str(self.t),
                '--guide-start', '100', '--guide-end', '541', '--target-start', '300', '--target-end', '780',
                '--canonical-sample-rate', '48000', '--output-dir', str(self.root/'cli')]
        with patch('vocal_repairer.cli.create_server') as server, redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 0)
            server.assert_not_called()
        args[args.index('780')] = '781'
        args[-1] = str(self.root/'failed-cli')
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(args), 2)
        self.assertFalse((self.root/'failed-cli').exists())
        self.assertIsNone(build_parser().parse_args([]).command)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(['canonicalize-pair', '--case-id', 'missing'])


class LosslessPairTests(unittest.TestCase):
    def test_real_qualified_pcm24_wav_and_flac(self):
        repo = Path(__file__).resolve().parents[1]
        installation = repo.parents[1]/'runtimes/vocal-repairer/media-tools/ffmpeg-n8.1.2-34-g9b6c8969e0-win64-lgpl-8.1'
        if os.name != 'nt' or not installation.is_dir():
            self.skipTest('existing qualified Windows media tools unavailable')
        profile = MediaToolProfile.from_json_bytes((repo/'runtime-profiles/rvc-v2-f0/phase2a10-media-tools.json').read_bytes())
        runner = QualifiedMediaToolRunner(profile, installation)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'24.wav'
            with wave.open(str(source), 'wb') as out:
                out.setparams((2, 3, 44100, 0, 'NONE', 'not compressed'))
                out.writeframes(b''.join(v.to_bytes(3, 'little', signed=True) for v in [256000, 768000]*600))
            flac = root/'24.flac'
            runner._run(profile.ffmpeg, ('-nostdin', '-v', 'error', '-i', str(source), '-c:a', 'flac', '-n', str(flac)),
                        work_directory=root, timeout_seconds=30, cancellation=None)
            originals = [source.read_bytes(), flac.read_bytes()]
            pair, _ = prepare_canonical_pair(
                case_id='synthetic-pcm24', guide_path=source, target_path=flac,
                guide_range=SampleSpan(10, 451), target_range=SampleSpan(100, 541),
                canonical_sample_rate=48000, output_directory=root/'pair', media_runner=runner,
            )
            self.assertEqual(pair.guide_wav, pair.target_wav)
            audio = decode_pcm16_wav(pair.guide_wav)
            self.assertEqual((audio.sample_rate, audio.channels, audio.frame_count), (48000, 1, 480))
            self.assertEqual(set(audio.samples), {2000})
            self.assertEqual([source.read_bytes(), flac.read_bytes()], originals)
            for record in pair.manifest['inputs'].values():
                self.assertEqual(record['source_sample_format'], 'PCM_24')
                self.assertEqual(record['conversion']['decoding']['decoder_sha256'], profile.ffmpeg.sha256_digest)


if __name__ == '__main__':
    unittest.main()
