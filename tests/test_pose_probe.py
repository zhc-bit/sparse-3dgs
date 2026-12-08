import unittest

import numpy as np

from experiments.pose_probe import anchors
from experiments.pose_refine import refine


class ProbeGeometryTest(unittest.TestCase):
    def test_no_evidence_is_never_filled(self):
        im=np.zeros((256,256,3),np.uint8)
        uv=np.array([[8.,8.],[180.,155.]])
        out=refine(im,im,uv,np.full_like(uv,np.nan))
        self.assertTrue(np.isnan(out).all())

    def test_unique_anchor_holdout(self):
        xy=np.array([[10.,20.],[10.1,20.1],[40.,30.],[180.,180.]])
        weak=np.zeros((256,256),bool)
        weak[180,180]=True
        uv,xyz,held=anchors(dict(weak=weak),dict(anchor_uv=xy,anchor_xyz=np.c_[xy,np.ones(4)]))
        self.assertEqual(len(uv),2)
        self.assertEqual(int(held.sum()),1)
        self.assertTrue(np.array_equal(uv,xyz[:,:2]))

    def test_known_translation(self):
        import cv2
        im=np.random.default_rng(23).integers(0,256,(256,256,3),dtype=np.uint8)
        moved=cv2.warpAffine(im,np.float32([[1,0,2],[0,1,1]]),(256,256))
        xy=np.array([[50.,38.],[60.,107.],[130.,130.],[206.,170.]])
        out=refine(im,moved,xy,xy+[2.,1.])
        np.testing.assert_allclose(out,xy+[2.,1.],atol=.05)
