"""All data in these tests are drawn in memory. No download or GPU required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from e1.controlled import create, observations
from e1.evaluate import evaluate, score
from e1.initialize import initialize
from e1.io import load_npz, read_json
from e1.policy import plan, update
from e1.run import execute, parser


class Protocol(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.world = create(self.root)
        self.scene = self.root / 'input/scene.npz'
        self.audit = self.root / 'audit/world.json'
        self.out = self.root / 'run'
        self.data = load_npz(self.scene)

    def args(self, backend='oracle'):
        args = ['--input', str(self.scene), '--out', str(self.out), '--backend', backend,
                '--baseline', '0.38']
        if backend == 'oracle':
            args += ['--world', str(self.audit)]
        return parser().parse_args(args)

    def test_identical_observations_despite_both_opposite_truths(self):
        twin = observations(dict(self.world, weak_z=2.38, has_card=False))
        for key, v in self.data.items():
            np.testing.assert_array_equal(v, twin[key], err_msg=key)

    def test_rotating_occlusion_rotates_the_choice(self):
        for i, name in enumerate(['right', 'down', 'left', 'up']):
            d = observations(dict(self.world, turns=i))
            init = initialize(**{k: v for k, v in d.items() if k not in ('weak', 'hidden_box')})
            self.assertEqual(plan(d, init, .38)[0], name)

    def test_controlled_full_pipeline_and_protected_region(self):
        a = self.args()
        r = execute(a)
        self.assertEqual(r['status'], 'complete')
        m = evaluate(self.out, self.scene, self.audit)
        self.assertTrue(m['ideal_frames_only'])
        none, fixed, active = (m['policies'][k] for k in ('none', 'fixed', 'active'))
        self.assertEqual([p['calls'] for p in [none, fixed, active]], [0, 1, 1])
        self.assertGreater(active['hidden']['recovered_m2'], 0.)
        self.assertLess(active['weak']['mae_after_mm'], none['weak']['mae_after_mm'])
        self.assertEqual(active['weak']['protected_changes'], 0)
        self.assertEqual(none['hidden']['recall'], 0)
        self.assertIsNone(none['hidden']['precision'])
        a.resume = True
        self.assertEqual(len(execute(a)['attempts']), 3)
        a.seed += 1
        with self.assertRaises(ValueError):
            execute(a)
        path = self.out / r['policies']['active']['prediction']
        with path.open('ab') as f:
            f.write(b'tamper')
        with self.assertRaises(ValueError):
            evaluate(self.out, self.scene, self.audit)

    def test_reject_audit_leak_and_report_failure(self):
        a = self.args()
        a.backend = 'none'
        with self.assertRaises(ValueError):
            execute(a)
        a = self.args()
        with patch('e1.run.request_video', side_effect=RuntimeError('forced failure')):
            r = execute(a)
        self.assertEqual(r['status'], 'failed')
        self.assertEqual(len(r['failures']), 2)
        self.assertEqual(len(read_json(self.out / 'run.json')['attempts']), 3)
        with self.assertRaises(RuntimeError):
            evaluate(self.out, self.scene, self.audit)

    def test_valid_empty_is_different_from_unknown(self):
        depth = np.full((256, 256), 2.)
        gt = np.full((32, 32), np.nan)
        lo, hi = self.data['hidden_box']
        centre = lo + (hi - lo) / 64
        pred = dict(depth=depth, hidden_xyz=centre[None])
        x = score(self.data, pred, pred, depth, gt, .05)['hidden']
        self.assertIsNone(x['false_m2'])
        self.assertEqual(x['unverified_predictions'], 1)
        gt[0, 0] = 0.
        y = score(self.data, pred, pred, depth, gt, .05)['hidden']
        self.assertGreater(y['false_m2'], 0.)
        self.assertIsNone(y['recall'])
        self.assertEqual(y['precision'], 0.)

    def test_no_video_does_not_load_camera_model(self):
        a = self.args('none')
        with patch('e1.run.request_video', side_effect=AssertionError('unexpected request')):
            r = execute(a)
        self.assertEqual(list(r['policies']), ['none'])
        self.assertEqual(r['policies']['none']['actions']['hidden_cells'], 0)
        d = self.data
        state = load_npz(self.out / 'initial.npz')
        # A split set of near and far tracks should not force a geometry decision.
        pts = np.tile([[0, 0, 1.9], [0, 0, 2.38]], (8, 1))
        _, actions = update(d, state, dict(weak_xyz=pts, hidden_xyz=np.empty((0, 3))))
        self.assertEqual(actions['weak_action'], 'keep')


if __name__ == '__main__':
    unittest.main()
