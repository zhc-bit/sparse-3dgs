import unittest

import cv2
import numpy as np

from experiments import route3_methods as m, route3_video as v


class ThirdRoundVideoTest(unittest.TestCase):
    def test_equal_area_bank_and_independent_support(self):
        k=np.array([[160.,0,128.],[0,160.,128.],[0,0,1.]])
        e=np.tile(np.eye(4),(3,1,1));e[1,0,3]=.05;e[2,0,3]=-.05
        rng=np.random.default_rng(55)
        image=rng.integers(0,256,(256,256,3),np.uint8)
        ims=[cv2.warpAffine(image,np.array([[1,0,160*t],[0,1,0.]]),(256,256)) for t in e[:,0,3]]
        f=dict(K=np.tile(k,(3,1,1)),w2c=e,images=np.stack(ims),
               matches=np.array([[1,10,9,18,9],[2,10,9,2,9]]))
        z=np.ones((256,256,2));z[:,:,1]=1.01
        bank=m.bank("scan40",f,z)
        self.assertEqual((len(bank["uv"]),bank["primary"].sum()),(900,899))
        np.testing.assert_array_equal(bank["uv"][0],[10,9]);self.assertTrue(bank["strict"][0])
        self.assertEqual(int(bank["strict"].sum()),1);self.assertGreater(int(bank["photometric"].sum()),600)
        selected,sc=m.scores_for_routes(bank,z,k,m.patch.gray(image))
        self.assertEqual(set(selected),set(m.POLICIES));self.assertIsNone(selected["no_video"])
        self.assertEqual(sc["stationary"]["weighted_disparity"],0.)

    def test_static_or_repeated_geometry_cannot_supply_a_second_reference(self):
        k=np.array([[150.,0,128.],[0,150.,128.],[0,0,1.]])
        e=np.tile(np.eye(4),(4,1,1));e[:,0,3]=[-.24,-.12,.12,.24]
        image=np.random.default_rng(3).integers(0,256,(256,256,3),np.uint8)
        ims=np.stack([cv2.warpAffine(image,np.array([[1.,0,150*t],[0.,1.,0]]),(256,256)) for t in e[:,0,3]])
        uv=np.array([[96.,72.],[144.,72.]])
        b=dict(uv=uv,candidates_m=np.tile([1.5,1.],(2,1)),original_input_state=np.ones((2,2,2),int))
        out=v.predictions(b,m.patch.gray(image),k,ims,e,np.zeros(4))
        np.testing.assert_array_equal(out["time_specific"],[1,1])
        np.testing.assert_array_equal(out["static_first"],[0,0])
        same=np.repeat(e[:1],4,0)
        forced=dict(verdict=np.ones(2,int),votes=np.ones((2,4),int))
        np.testing.assert_array_equal(m.independent_votes(b,k,same,np.zeros(4),ims,forced),[0,0])

    def test_seedwise_gain_requires_policy_advantage_and_repeated_scenes(self):
        from experiments.route3_attribution import attribution
        records=[]
        for seed in v.NEW:
            for n in v.SCANS:
                for p in m.POLICIES:
                    good=p=="competition" and n in (24,37)
                    records.append(dict(seed=seed,scene=f"scan{n}",tier="strict",order="time_specific",policy=p,
                        motion="negative" if p=="competition" else "positive",certified=3,decided=int(good),
                        regained5=int(good),damaged5=0,damaged20=0,wrong=0,mean_gain_mm=float(good),useful_cells=[5] if good else []))
        gate=attribution(records);self.assertTrue(gate["reference_depth_screen_passed"])
        self.assertTrue(gate["bespoke_trajectory_advantage"])
        self.assertEqual(gate["E3_status"],"candidate_requires_structure_verification")
        for a in records:
            if a["policy"]=="weighted_disparity":
                peer=next(b for b in records if b["policy"]=="competition" and (a["seed"],a["scene"])==(b["seed"],b["scene"]))
                a.update({k:peer[k] for k in ("regained5","useful_cells","mean_gain_mm","motion","decided")})
        tied=attribution(records)
        self.assertTrue(tied["shared_candidate_screen_passed"])
        self.assertFalse(tied["bespoke_trajectory_advantage"])
        self.assertEqual(tied["seed_results"]["101"]["same_or_different_trajectory"]["weighted_disparity"]["same"]["n"],4)
        for r in records:
            if r["seed"]==137:r["useful_cells"]=[]
        self.assertFalse(attribution(records)["reference_depth_screen_passed"])


if __name__=="__main__":
    unittest.main()
