"""Isolated Stage 8B runner integration tests (mocked capture, NOT real QMIX)."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from run_stage8b_integrated import freeze, smoke, pilot, _mapping, _reviewed_manifest
from test_stage8b_integration_partial import sample_event
from causal_stage8 import build_plans


class Stage8BIntegratedOfflineTest(unittest.TestCase):
    def test_unreviewed_seed_manifest_must_block(self):
        with TemporaryDirectory() as d:
            p = Path(d) / 'manifest.json'
            p.write_text(json.dumps({'verified_all_stage1_to_stage7': False,
                                     'reviewed_sources': ['x'], 'used_training_seeds': []}))
            with self.assertRaisesRegex(ValueError, 'not independently reviewed'):
                _reviewed_manifest(p)

    def test_freeze_rejects_training_seed_collision(self):
        with TemporaryDirectory() as d:
            p = Path(d) / 'manifest.json'
            p.write_text(json.dumps({'verified_all_stage1_to_stage7': True,
                                     'reviewed_sources': ['x'], 'used_training_seeds': [301]}))
            opts = SimpleNamespace(used_seeds_file=p, mapping=['301:1', '302:2'], output_dir=Path(d)/'freeze')
            with self.assertRaisesRegex(ValueError, 'overlap'):
                freeze(opts)

    def test_pilot_rejects_modified_seed_manifest_after_freeze(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            manifest = root / 'reviewed.json'
            manifest.write_text(json.dumps({
                'verified_all_stage1_to_stage7': True,
                'reviewed_sources': ['mock-only'],
                'used_training_seeds': [127],
            }))
            opts = SimpleNamespace(used_seeds_file=manifest, mapping=['301:1', '302:2'],
                                   output_dir=root / 'frozen')
            def git(*args):
                if args == ('status', '--porcelain'): return ''
                if args == ('branch', '--show-current'): return 'research/stage8-candidate-coverage'
                if args == ('rev-parse', 'HEAD'): return 'mock-sha-not-real'
                raise AssertionError(args)
            with patch('run_stage8b_integrated._git', side_effect=git), \
                 patch('run_stage8b_integrated._source_hashes', return_value={'mock': 'hash'}):
                freeze(opts)
                manifest.write_text(json.dumps({'verified_all_stage1_to_stage7': True,
                                                'reviewed_sources': ['modified'],
                                                'used_training_seeds': [127]}))
                with self.assertRaisesRegex(ValueError, 'manifest missing or changed'):
                    pilot(SimpleNamespace(frozen_protocol=opts.output_dir / 'stage8b_frozen_protocol.json',
                                          output_dir=root / 'pilot'))

    def test_smoke_label_boundary_is_observed_identity(self):
        e = sample_event()
        e['submitted_q'] = {'sha256': 'ab'*32}
        e['original_decision_hash'] = 'cd'*32
        e['original_hdbscan'] = {'accepted': [0, 1, 2, 3], 'rejected': []}
        with TemporaryDirectory() as d:
            opts = SimpleNamespace(seed=301, agent_id=1, output_dir=Path(d)/'smoke')
            context = [SimpleNamespace(attack_stats={'traitor_ids': [1]})]
            with patch('run_stage8b_integrated._capture', return_value=(e,context,build_plans(e))):
                smoke(opts)
            result = json.loads((opts.output_dir/'stage8b_smoke_result.json').read_text())
            self.assertEqual(result['status'], 'PASS')
            self.assertTrue(result['smoke_not_scored'])

    def test_full_runner_mock_workflow_not_real_qmix(self):
        e1 = sample_event()
        e2 = sample_event()
        e1['submitted_q'] = {'sha256': 'ee'*32}
        e2['submitted_q'] = {'sha256': 'ff'*32}
        e2['seed'] = 302
        e2['submission_id'] = 'second-submit'
        with TemporaryDirectory() as d:
            root = Path(d)
            manifest = root/'verified-manifest.json'
            manifest.write_text(json.dumps({'verified_all_stage1_to_stage7': True,
                                            'reviewed_sources': ['mock record'],
                                            'used_training_seeds': [127]}))
            frozen = root/'frozen'
            opts = SimpleNamespace(used_seeds_file=manifest, mapping=['301:1','302:2'], output_dir=frozen)
            def git(*args):
                if args == ('status', '--porcelain'): return ''
                if args == ('branch', '--show-current'): return 'research/stage8-candidate-coverage'
                if args == ('rev-parse', 'HEAD'): return 'mock-sha-not-a-real-commit'
                raise AssertionError(args)
            with patch('run_stage8b_integrated._git', side_effect=git), \
                 patch('run_stage8b_integrated._source_hashes', return_value={'fake':'hash'}):
                freeze(opts)
                def capture(seed, agent, protocol_hash):
                    self.assertIn(seed, (301, 302))
                    e = e1 if seed==301 else e2
                    return e, [SimpleNamespace(attack_stats={'traitor_ids':[agent]})], build_plans(e)
                pilot_opts = SimpleNamespace(frozen_protocol=frozen/'stage8b_frozen_protocol.json',
                                             output_dir=root/'pilot')
                with patch('run_stage8b_integrated._capture', side_effect=capture):
                    pilot(pilot_opts)
            summary = json.loads((pilot_opts.output_dir/'stage8b_summary.json').read_text())
            self.assertEqual(summary['completed_seed_count'], 2)
            self.assertTrue(summary['complete_primary_estimate_valid'])
            self.assertEqual(summary['schema'], 'stage8b-pilot-v1')
            self.assertTrue((pilot_opts.output_dir/'stage8b_prelabel_manifest.json').exists())
            with self.assertRaises(FileExistsError):
                with patch('run_stage8b_integrated._git', side_effect=git), \
                     patch('run_stage8b_integrated._source_hashes', return_value={'fake':'hash'}):
                    pilot(pilot_opts)


if __name__ == '__main__':
    unittest.main()
