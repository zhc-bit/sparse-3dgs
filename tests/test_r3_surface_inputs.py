import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from e1.io import write_json
from experiments import r3_prepare_surface as prep, r3_surface_inputs as inputs


class InputPreparation(unittest.TestCase):
    def test_real_observations_are_not_replaced_by_reprojections(self):
        K=np.repeat(np.array([[[140.,0,128],[0,140,128],[0,0,1]]]),3,axis=0)
        E=np.repeat(np.eye(4)[None],3,axis=0)
        E[1,0,3]=.18
        E[2,0,3]=-.18
        uv=np.array([[80.2,88.4],[120.3,100.2],[160.1,90.1]])
        rows=[]
        for j,xy in enumerate(uv):
            for side in (1,2):
                if j==1 and side==2:
                    continue
                z=1.1 if (j==2 and side==2) else 1.
                side_uv=xy+[K[0,0,0]*E[side,0,3]/z,.035 if side==2 else 0]
                rows.append([side,*xy,*side_uv])
        matches=np.array(rows)
        absolute=np.eye(4)
        absolute[:3,3]=[.2,-.1,.3]
        values=inputs.measured_anchors(matches,K,E,absolute)
        self.assertEqual(len(values["anchor_uv"]),2)
        np.testing.assert_array_equal(values["anchor_sides"],[[True,True],[True,False]])
        np.testing.assert_array_equal(values["anchor_side_uv"][0,1],matches[1,3:])
        self.assertTrue(np.isnan(values["anchor_side_uv"][1,1]).all())
        ray=values["anchor_xyz_world_m"]@absolute[:3,:3].T+absolute[:3,3]
        np.testing.assert_allclose(ray[:,2],values["anchor_z_m"])

    def test_reference_features_and_raw_scene_can_be_reused_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=SimpleNamespace(scan=37,assets=root/"old",prior=root/"previous",work=root/"work")
            raw=a.prior/"e2/data/scan37"
            raw.mkdir(parents=True)
            (raw/"cameras.npz").touch()
            self.assertEqual(prep.raw_scene(a),raw)
            original=a.assets/"runs/dtu_e1/scan37"
            original.mkdir(parents=True)
            write_json(original/"features.json",{"stage":"complete"})
            self.assertEqual(prep.find_features(a,25),original)
            self.assertIsNone(prep.find_features(a,22))


if __name__=="__main__":
    unittest.main()
