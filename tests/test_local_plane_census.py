import unittest

import numpy as np

from e1.io import backproject,project
from experiments import local_plane_candidates as c,route3_methods


def fixture(step_height):
    k=np.array([[220.,0,128.],[0,220.,128.],[0,0,1.]])
    e=np.tile(np.eye(4),(3,1,1));e[1:,0,3]=[-.09,.09]
    y,x=np.mgrid[107:150:3,107:150:3]
    uv=np.c_[x.ravel(),y.ravel()].astype(float)
    z=np.where(uv[:,0]<128,.9,.9+step_height)
    z[(uv==[128,128]).all(1)]=.9+step_height/2
    xyz=backproject(uv,z,k)
    image=np.broadcast_to(np.arange(256,dtype=np.uint8)[None,:,None],(256,256,3)).copy()
    rows=[np.c_[np.full(len(uv),j),uv,project(xyz,k,e[j])[0]] for j in (1,2)]
    return dict(images=np.stack([image]*3),K=np.stack([k]*3),w2c=e,matches=np.vstack(rows))


class LocalPlaneTest(unittest.TestCase):
    def test_surface_provenance_and_certification(self):
        f=fixture(.03);xy=np.array([[128.,128.]])
        b=c.nominate(f,xy)
        np.testing.assert_allclose(b["candidates_m"][0],[.9,.93],atol=1e-8)
        self.assertEqual(len(set(b["side_camera"][0])),2)
        owned=[]
        for s in (0,1):
            tr=b["training_match_rows"][0,s];ho=b["held_match_rows"][0,s]
            tr=tr[tr>=0];ho=ho[ho>=0]
            self.assertTrue(set(tr).isdisjoint(ho));self.assertGreaterEqual(len(ho),2)
            pos=f["matches"][np.r_[tr,ho],1:3]
            self.assertTrue((np.linalg.norm(pos-xy,axis=1)>=2).all())
            owned.append(set(map(tuple,np.rint(pos))))
        self.assertTrue(owned[0].isdisjoint(owned[1]))
        state=route3_methods.choice.input_checks(xy,b["candidates_m"],f["K"],f["w2c"],f["matches"])
        self.assertTrue((state==1).all())
        valid=(f["matches"][:,1:3]!=xy).any(1)
        dropped=f|dict(matches=f["matches"][valid])
        unconstrained=c.nominate(dropped,xy)
        np.testing.assert_allclose(b["candidates_m"],unconstrained["candidates_m"],atol=1e-8)
        self.assertTrue((route3_methods.choice.input_checks(xy,unconstrained["candidates_m"],f["K"],f["w2c"],
                                                          dropped["matches"])==0).all())

    def test_single_plane_does_not_manufacture_disagreement(self):
        b=c.nominate(fixture(0),np.array([[128.,128.]]))
        np.testing.assert_allclose(b["candidates_m"],[[.9,.9]],atol=1e-8)


if __name__=="__main__":
    unittest.main()
