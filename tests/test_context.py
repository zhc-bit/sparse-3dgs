import unittest
import numpy as np
from experiments.context import margins


class MarginTest(unittest.TestCase):
    def test_one_source_reverses_preference(self):
        a, b = np.zeros((1,2)), np.ones((1,2))
        z = np.array([[1.,0.],[1.,0.],[1.,0.],[0.,0.]])[:,None,:]
        worst, mean = margins(z, a, b)
        np.testing.assert_allclose(worst, [[-1.,-1.]])
        np.testing.assert_allclose(mean, [[1./3,-1.]])

    def test_ties_and_incomplete_groups(self):
        a = np.ones((3,3))
        z = np.stack([2*a]*4)
        for v in margins(z,a,3*a):
            np.testing.assert_array_equal(v,np.zeros_like(a))
        with self.assertRaises(ValueError):
            margins(z[:3],a,3*a)
