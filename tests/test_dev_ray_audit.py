import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from e1.io import read_json, sha, write_json
from experiments import dev_ray_audit as audit


def raw_calibration(root, K, E):
    # Build original millimetre world projections from an off-origin rotated reference.
    angle = .21
    ref = np.eye(4)
    ref[:3,:3] = [[np.cos(angle),0,np.sin(angle)], [0,1,0], [-np.sin(angle),0,np.cos(angle)]]
    ref[:3,3] = [.08,-.04,.12]
    A = np.eye(3)
    A[0,0] = A[1,1] = 256/1200
    A[:2,2] = [(0.5-200)*256/1200-.5, .5*256/1200-.5]
    cameras = {}
    for i, camera in enumerate(audit.IDS):
        absolute = E[i] @ ref
        absolute[:3,3] *= 1000
        cameras[f"world_mat_{camera}"] = np.linalg.solve(A,K[i]) @ absolute[:3]
    path = root/"data/scan24/cameras.npz"
    path.parent.mkdir(parents=True)
    np.savez(path,**cameras)
    return [sha(path),"fixture22","fixture25","fixture28"]


class TestRayAudit(unittest.TestCase):
    def setUp(self):
        self.shape = (32, 32)
        self.base = np.ones(self.shape)
        self.prop = self.base*2
        self.K = np.diag([100., 100., 1.])
        self.E = np.eye(4)
        self.E[0, 3] = .08

    def rows(self, pixels, shift=4, source=2):
        return np.array([[source, x, y, x+shift, y] for x, y in pixels], float).reshape(-1, 5)

    def run_gate(self, train, verifier):
        return audit.validate(self.base,self.prop,self.K,self.K,self.E,train,verifier)

    def test_disjoint_correspondences_and_unseen_transfer(self):
        fresh = [(8.25,8.25), (9.25,9.25), (10.25,10.25)]
        train = self.rows([(11.25,11.25)], source=1)
        test = self.rows(fresh + [(11.25,11.25),(12,12),(12,12)])
        d, n = self.run_gate(train, test)
        self.assertEqual(n["overlap_rows"], 1)
        self.assertEqual(n["duplicate_rows_after_overlap"], 2)
        self.assertEqual(n["joint"], 3)
        self.assertEqual(n["supported_cells"], 1)
        self.assertEqual(n["updated"], 59)
        self.assertFalse(np.any(d["gate"] & (d["raw_train"] | d["raw_verifier"])))
        np.testing.assert_allclose(d["heldout_sep_px"], 4.)
        np.testing.assert_allclose(d["heldout_err_px"][:,1], 0., atol=1e-12)
        self.assertFalse(d["gate"][0,0])

    def test_one_disagreement_or_insufficient_support_falls_back(self):
        empty = self.rows([])
        favor = self.rows([(8,8),(9,9),(10,10)])
        for test in [favor[:2], np.vstack([favor,self.rows([(11,11)],shift=8)]),
                     np.vstack([favor,self.rows([(11,11)],shift=6)])]:
            d, n = self.run_gate(empty, test)
            self.assertFalse(d["gate"].any())
            self.assertEqual(n["updated"], 0)
        self.E[0,3] = .01
        d, n = self.run_gate(empty, favor)
        self.assertEqual(n["separable"], 0)
        self.assertFalse(d["distinguishable"].any())

    def test_random_expected_matches_enumeration_and_damage_tails(self):
        base = np.full((2,3), .100)
        prop = np.array([[.15,.11,.12],[.03,.094,.100]])
        valid = base != prop
        gt = np.array([[100.,100.,120.],[30.,94.,0.]])
        use = np.array([[True,False,False],[True,False,False]])
        got = audit.statistics(gt, base, prop, valid, use)
        records = []
        for subset in itertools.combinations(np.flatnonzero(valid),2):
            m = np.zeros(base.size,bool)
            m[list(subset)] = True
            e = abs(np.where(m.reshape(base.shape),prop,base)*1000-gt)
            records.append(e[gt>0].mean())
        self.assertAlmostEqual(got["random_expected_mae_mm"], np.mean(records))
        self.assertAlmostEqual(got["damage_sum_mm"], 50)
        self.assertAlmostEqual(got["benefit_sum_mm"], 70)
        self.assertEqual(got["new_gt20_count"], 1)
        self.assertEqual(got["rescued_gt20_count"], 1)
        self.assertEqual(got["top1pct_of_updates_damage_share"], 1.)
        self.assertEqual(got["valid"],5)

    def test_training_candidates_run_real_fitter_and_reinsert_anchors(self):
        K = np.stack([self.K,self.K])
        E = np.stack([np.eye(4),self.E])
        yy, xx = np.indices(self.shape)
        mono = .8 + .02*yy + .008*xx
        uv = [(x,y) for x in range(2,14,3) for y in range(2,27,4)]
        def rows(source):
            return np.array([[source,x,y,x+8*(mono[y,x]+.05*np.sin(x)),y] for x,y in uv])
        first = audit.candidates(mono,K,E,rows(1),"cpu")
        second = audit.candidates(mono,K,E,rows(2),"cpu")
        self.assertEqual(first[2], len(uv))
        np.testing.assert_array_equal(first[0],second[0])
        np.testing.assert_array_equal(first[1],second[1])
        for x,y in uv:
            self.assertEqual(first[0][y,x],first[1][y,x])
            self.assertAlmostEqual(first[0][y,x],1/(mono[y,x]+.05*np.sin(x)),places=8)
        self.assertTrue(np.any(first[0] != first[1]))

    def test_calibration_proof_requires_all_three_cameras_and_raw_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            K = np.repeat(self.K[None], 3, axis=0)
            E = np.repeat(np.eye(4)[None], 3, axis=0)
            E[1:,0,3] = [.08,-.08]
            inputs = raw_calibration(root,K,E)
            data = dict(K=K, w2c=E, images=np.zeros((3,256,256,3),np.uint8))
            meta = dict(inputs=inputs, roundtrip_px=[0,0,0], camera_unit_m=.001)
            with patch.dict(audit.dtu.HASHES,{24:tuple(inputs)}):
                info = audit.verified_geometry(root,24,meta,data)
                self.assertEqual(info["schema"],"verified_legacy_missing_crop")
                self.assertEqual(info["crop"],[200,0,1200])
                self.assertEqual(audit.verified_geometry(root,24,dict(meta,crop=None),data)["schema"],"crop_field")
                with self.assertRaisesRegex(ValueError,"central"):
                    audit.verified_geometry(root,24,dict(meta,crop=[200,0,1190]),data)
                for key, i, delta in (("K",(1,0,2),.5), ("w2c",(2,0,3),.001)):
                    changed = data[key].copy()
                    changed[i] += delta
                    with self.assertRaisesRegex(ValueError,"Camera"):
                        audit.verified_geometry(root,24,meta,dict(data,**{key:changed}))
                with self.assertRaisesRegex(ValueError,"round-trip"):
                    audit.verified_geometry(root,24,dict(meta,roundtrip_px=[0,.01,0]),data)
                with (root/"data/scan24/cameras.npz").open("ab") as f:
                    f.write(b"different")
                with self.assertRaisesRegex(ValueError,"digests"):
                    audit.verified_geometry(root,24,meta,data)

    def test_end_to_end_fixture(self):
        import torch
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root/"new"
            src = root/"runs/dtu_e1/scan24"
            src.mkdir(parents=True)
            yy, xx = np.indices((256,256))
            mono = .8 + .002*xx + .003*yy
            K = np.repeat(self.K[None], 3, axis=0)
            E = np.repeat(np.eye(4)[None],3,axis=0)
            E[1:,0,3] = [.08,-.08]
            rows = []
            for s,t in ((1,0),(2,1)):
                for y in range(8+t,240,16):
                    for x in range(20+t,220,18):
                        rows.append([s,x,y,x+100*E[s,0,3]*(mono[y,x]+.20*np.sin(x/11)),y])
            audit.real.save(src/"features.npz", mono=mono, K=K, w2c=E, matches=np.array(rows),
                            images=np.zeros((3,256,256,3),np.uint8))
            mock_inputs = raw_calibration(root,K,E)
            write_json(src/"features.json",dict(stage="complete",ids=[25,22,28],scan=24,
                       camera_unit_m=.001,inputs=mock_inputs,roundtrip_px=[0,0,0],sha256=sha(src/"features.npz")))
            def cli(stage,*args):
                audit.main([stage,"--root",str(root),"--out",str(out),*args])
            with patch.dict(audit.dtu.HASHES,{24:tuple(mock_inputs)}):
                cli("freeze")
                cli("predict","--scan","24","--train","22","--device","cpu")
            folder=out/"scan24/fit22"
            self.assertEqual(read_json(folder/"frozen.json")["calibration"]["schema"],"verified_legacy_missing_crop")
            with self.assertRaises(FileNotFoundError):
                cli("score","--scan","24","--train","22")
            self.assertTrue((folder/"failure.json").is_file())
            data = root/"data/audit"
            data.mkdir(parents=True)
            pfm=data/"scan24_25.pfm"
            with pfm.open("wb") as f:
                f.write(b"Pf\n1600 1200\n-1\n")
                np.full((1200,1600),1000,dtype="<f4").tofile(f)
            h, crc = audit.dtu.hashes(pfm)
            write_json(str(pfm)+".json",dict(sha256=h,crc=crc,bytes=pfm.stat().st_size,
                                            entry="scan24/depth_map_0025.pfm"))
            cli("score","--scan","24","--train","22")
            cli("summary")
            self.assertEqual(read_json(folder/"score.json")["results"]["ray_gate"]["valid"],65536)
            summary=read_json(out/"summary.json")
            self.assertEqual(len(summary["manifest"]),12)
            self.assertEqual(summary["scene_macro"],{})


if __name__ == "__main__":
    unittest.main()
