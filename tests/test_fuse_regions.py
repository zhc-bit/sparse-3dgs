import unittest

import numpy as np

from experiments.fuse_regions import reproject, aggregate
from experiments.regions import windows


class RegionGeometry(unittest.TestCase):
    def test_identity_and_visibility(self):
        z = np.arange(1., 65537.).reshape(256, 256)
        np.testing.assert_array_equal(reproject(z, np.eye(3), np.eye(3)), z)
        k = np.eye(3)
        k[0, 2] = 1.
        projected = reproject(z, np.eye(3), k)
        self.assertTrue(np.isnan(projected[:, -1]).all())
        np.testing.assert_array_equal(projected[:, :-1], z[:, 1:])

    def test_projection_and_crop_order(self):
        crops = windows()
        self.assertEqual(len(set(map(tuple, crops))), 27)
        self.assertEqual(crops[4::9], [[320,120,960], [440,240,720], [260,60,1080]])
        z = np.ones((256,256)) * 2
        k = np.array([[2.,0.,-127.5],[0.,2.,-127.5],[0.,0.,1.]])
        projected = reproject(z, np.eye(3), k)
        self.assertEqual(int(np.isfinite(projected).sum()), 128**2)
        self.assertTrue(np.nanmin(projected) == np.nanmax(projected) == 2.)

    def test_scale_votes_anchors_and_fallback(self):
        original = np.ones((3,3))
        a = np.zeros_like(original, bool)
        a[1,1] = True
        first = 2 * original
        second = 4 * original
        first[0,0] = second[0,0] = np.nan
        p = aggregate([first]*9 + [second]*9, original, a)
        for z in p.values():
            self.assertEqual(z[0,0], 1.)
            self.assertEqual(z[1,1], 1.)
        self.assertEqual(p["balanced"][2,2], 2.)
        with self.assertRaises(ValueError):
            aggregate([first]*8, original, a)
