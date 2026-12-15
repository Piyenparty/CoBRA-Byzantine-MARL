"""Synthetic provenance guard tests. NOT real QMIX or HDBSCAN equivalence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import run_stage8b_integrated as runner


class Stage8BSourceFreezeGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        src = root / 'pymarl2_BC' / 'src'
        src.mkdir(parents=True)
        self.bridge = root / runner.STAGE7_BRIDGE_PATH
        self.filter = root / runner.STAGE7_FILTER_PATH
        for p, raw in ((self.bridge, b'bridge-original'), (self.filter, b'filter-original'),
                       (src / 'causal_stage8.py', b'stage8-original')):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        self.expected = {
            runner.STAGE7_BRIDGE_PATH: runner._sha(self.bridge.read_bytes()),
            runner.STAGE7_FILTER_PATH: runner._sha(self.filter.read_bytes()),
            'pymarl2_BC/src/causal_stage8.py': runner._sha((src / 'causal_stage8.py').read_bytes()),
        }
        self.proto = root / runner.STAGE7_PROTOCOL_RELATIVE
        self.proto.parent.mkdir(parents=True, exist_ok=True)
        self.proto.write_text(json.dumps({'source_sha256': self.expected}))
        self.root = root
        for name, value in {
            'REPO': root, 'SRC': src, 'SOURCE_FILES': ('causal_stage8.py',),
            'STAGE7_PROTOCOL_SHA256': runner._sha(self.proto.read_bytes()),
            'STAGE7_BRIDGE_SHA256': self.expected[runner.STAGE7_BRIDGE_PATH],
            'STAGE7_FILTER_SHA256': self.expected[runner.STAGE7_FILTER_PATH],
        }.items():
            guard = patch.object(runner, name, value)
            guard.start()
            self.addCleanup(guard.stop)

    def test_freeze_scope_covers_original_bridge_and_filter(self):
        self.assertEqual(runner._source_hashes(), self.expected)

    def test_bridge_and_filter_changes_are_not_accepted(self):
        for changed in (self.bridge, self.filter):
            with self.subTest(path=str(changed)):
                original = changed.read_bytes()
                changed.write_bytes(b'tampered-raw-source')
                with self.assertRaisesRegex(ValueError, 'Stage 7 original source mismatch'):
                    runner._source_hashes()
                changed.write_bytes(original)

    def test_missing_filter_is_rejected(self):
        self.filter.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Required Stage 8B source missing'):
            runner._source_hashes()

    def test_changed_stage7_protocol_is_rejected(self):
        self.proto.write_bytes(self.proto.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'Stage 7 protocol bytes mismatch'):
            runner._source_hashes()

    def test_pilot_rejects_filter_or_runtime_mutation_before_capture(self):
        manifest = self.root / 'reviewed.json'
        manifest.write_text(json.dumps({'verified_all_stage1_to_stage7': True,
                                       'reviewed_sources': ['test-synthetic'],
                                       'used_training_seeds': [127]}))
        def fake_git(*args):
            return {('status', '--porcelain'): '',
                    ('branch', '--show-current'): 'research/stage8-candidate-coverage',
                    ('rev-parse', 'HEAD'): 'test-only-not-git-sha'}[args]
        with patch.object(runner, '_git', side_effect=fake_git):
            runner.freeze(SimpleNamespace(used_seeds_file=manifest,
                                          mapping=['301:1', '302:2'],
                                          output_dir=self.root / 'frozen'))
            frozen = self.root / 'frozen' / 'stage8b_frozen_protocol.json'
            with patch.object(runner, '_capture') as capture:
                with patch.object(runner, '_runtime_versions', return_value={'python':'different'}):
                    with self.assertRaisesRegex(ValueError, 'versions differ from frozen protocol'):
                        runner.pilot(SimpleNamespace(frozen_protocol=frozen,
                                                     output_dir=self.root / 'pilot'))
                self.filter.write_bytes(b'filter-different')
                with self.assertRaisesRegex(ValueError, 'Stage 7 original source mismatch'):
                    runner.pilot(SimpleNamespace(frozen_protocol=frozen,
                                                 output_dir=self.root / 'pilot'))
                capture.assert_not_called()
        self.assertFalse((self.root / 'pilot').exists())


if __name__ == '__main__':
    unittest.main()
