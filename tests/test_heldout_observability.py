import unittest

import numpy as np

from experiments import heldout_observability as m


class ObservabilityTest(unittest.TestCase):
    def test_conservative_occlusion_free_space_and_crop(self):
        d=np.ones((1200,1600),np.float32)
        xy=np.array([[500.,500.],[550.,500.],[600.,500.],[650.,500.],[100.,500.],[700.,500.]])
        z=np.array([1.,1.02,.98,.98,1.,.98])
        d[499,649]=np.nan;d[500,699]=.965
        np.testing.assert_array_equal(m.observation(d,xy,z),[1,2,3,4,0,4])
        k=np.array([[600.,0,800.],[0.,600.,600.],[0.,0.,1.]])
        cams={cid:(k,np.eye(4)) for cid in m.INPUTS}
        xyz=np.array([[0.,0.,1.02],[0.,0.,1.],[0.,0.,.95],[-2.,0.,1.]])
        strata,_=m.classify(xyz,cams,{cid:d for cid in cams})
        np.testing.assert_array_equal(strata,[1,0,4,2])

    def test_paired_first_surfaces_and_unknown_rays(self):
        k=np.array([[600.,0,800.],[0.,600.,600.],[0.,0.,1.]])
        e=np.eye(4);cams={cid:(k,e) for cid in m.INPUTS}
        raw=np.zeros((1200,1600),np.float32)
        pos=np.floor((np.arange(256)+.5)*1200/256).astype(int)
        for x in range(4):
            yy,xx=pos[0],200+pos[x]
            raw[yy-1:yy+2,xx-1:xx+2]=1.
        src=np.ones_like(raw)
        maps={cid:src for cid in m.INPUTS};maps[23]=raw
        original=np.full((256,256),np.nan);new=original.copy()
        original[0,:5]=[1.,.97,np.nan,1.,.75];new[0,:5]=[np.nan,1.,.97,1.04,.75]
        crop=np.array([[256/1200,0,(.5-200)*256/1200-.5],
                       [0,256/1200,.5*256/1200-.5],[0,0,1.]])
        info,masks=m.analyse(cams,maps,23,crop@k,e,{"original":original,"anchor_gaussian":new})
        vals=info["arms"]["anchor_gaussian"]["paired"]["all_valid"]
        self.assertEqual(info["valid_pfm"],4)
        self.assertEqual((vals["new_hole"],vals["recovered_correct"],vals["new_certified_false"]),(1,1,1))
        self.assertEqual(vals["removed_certified_false"],1)
        self.assertEqual(info["arms"]["anchor_gaussian"]["hits_at_unknown_pfm"],1)
        self.assertEqual(masks["certified_false_point_stratum_anchor_gaussian"][0,4],255)


if __name__=="__main__":unittest.main()
