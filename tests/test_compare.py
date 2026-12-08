import unittest

from experiments.compare import compare


class ReplayTests(unittest.TestCase):
    def test_numeric_tolerance_and_decisions(self):
        self.assertFalse(compare({'a': 1., 'dir': 'up'}, {'a': 1.0000001, 'dir': 'up'}))
        diff = compare({'dir': 'right', 'x': 2}, {'dir': 'up', 'x': 2.1})
        self.assertEqual(set(diff), {'dir', 'x'})

    def test_missing_and_nonfinite_values(self):
        with self.assertRaises(ValueError):
            compare({'a': 1}, {})
        self.assertIn('a', compare({'a': float('inf')}, {'a': float('inf')}))
