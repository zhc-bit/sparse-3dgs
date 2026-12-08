import unittest
import numpy as np
from experiments.twins import pose_stats
from e1.policy import motion


class PoseAuditTest(unittest.TestCase):
    def test_missing_endpoint_not_replaced_by_command(self):
        command = motion('right', .38)
        poses = command.copy()
        poses[-1] = np.nan
        result = pose_stats(poses, command, [{'reason': 'ok'}] * 15 + [{'reason': 'anchor_support'}])
        self.assertEqual(result['valid'], 15)
        self.assertIsNone(result['endpoint_ratio'])
        self.assertAlmostEqual(result['median_command_error_m'], 0.)

    def test_reverse_motion_and_bad_flags(self):
        p = motion('up', .38)
        actual = motion('down', .19)
        ok = [{'reason': 'ok'}] * 16
        self.assertAlmostEqual(pose_stats(actual, p, ok)['endpoint_ratio'], -.5)
        actual[:] = np.nan
        with self.assertRaises(ValueError):
            pose_stats(actual, p, ok)
        empty = pose_stats(actual, p, [{'reason': 'anchor_support'}] * 16)
        self.assertIsNone(empty['median_command_error_m'])
