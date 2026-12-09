from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from experiments import ray_error_decomposition as rays


class HitAudit(unittest.TestCase):
    def test_coverage_composition_and_error_transitions(self):
        gt=np.array([1000.,1000.,1000.,1000.,1000.,1000.,np.nan])
        before=np.array([1.030,1.001,.989,1.050,np.nan,np.nan,1.])
        after=np.array([1.002,1.030,.989,np.nan,.994,np.nan,1.])
        d=rays.decompose(gt,before,after,np.ones(7,bool))
        self.assertEqual([d[k] for k in ("valid_gt","invalid_gt","common","gained","lost","neither")],[6,1,3,1,1,1])
        self.assertEqual(d["common_error"]["improved"],1)
        self.assertEqual(d["common_error"]["worsened"],1)
        self.assertEqual(d["common_error"]["equal"],1)
        tr=d["common_error"]["thresholds_mm"]["20"]
        self.assertEqual([tr[k] for k in ("denominator","rescued","newly_exceeds","rescue_at_risk","newly_exceeds_at_risk")],[3,1,1,1,2])
        self.assertEqual(d["gained_after"]["tail"]["5"]["nearer_than_gt"],1)
        self.assertEqual(d["lost_before"]["tail"]["20"]["farther_than_gt"],1)
        calc=d["mae_accounting"]
        self.assertAlmostEqual(calc["observed_hit_mae_delta_mm"],-10.75)
        self.assertAlmostEqual(calc["common_geometry_component_mm"],1./3.)
        self.assertAlmostEqual(calc["coverage_composition_total_mm"],-10.75-1./3.)
        self.assertAlmostEqual(calc["closure_residual_mm"],0.)

    def test_one_sided_and_empty_denominators_stay_undefined(self):
        gt=np.array([900.,np.nan,850.])
        a=np.array([.8,np.nan,np.nan])
        b=np.array([np.nan,.9,.8])
        row=rays.decompose(gt,a,b,np.ones(3,bool))
        self.assertEqual([row["gained"],row["lost"],row["common"]],[1,1,0])
        self.assertAlmostEqual(row["mae_accounting"]["observed_hit_mae_delta_mm"],-50.)
        self.assertIsNone(row["mae_accounting"]["coverage_composition_total_mm"])
        self.assertIsNone(row["common_error"]["before"]["mae_mm"])
        empty=rays.decompose(gt,a,b,np.zeros(3,bool))
        self.assertIsNone(empty["coverage_delta"])
        self.assertIsNone(empty["mae_accounting"]["observed_hit_mae_delta_mm"])

    def test_original_anchor_replacement_and_eligibility_partition(self):
        ref=dict(spatial=np.ones(5),joint=np.array([1.,1.1,1.15,1.,1.]),selected=np.array([1.,1.1,1.,1.,1.]),
                 anchor=np.array([True,False,False,False,False]))
        layers=rays.masks(ref)
        nonanchor=("nine_window_replaced","other_nonanchor")
        np.testing.assert_array_equal(sum(layers[k].astype(int) for k in ("original_anchor",*nonanchor)),1)
        np.testing.assert_array_equal(layers["other_eligible_unreplaced"] | layers["other_no_alternative"],layers["other_nonanchor"])
        self.assertEqual(rays.count(layers["nine_window_replaced"]),1)
        self.assertEqual(rays.count(layers["other_eligible_unreplaced"]),1)
        row=rays.anchored_hits(ref,np.array([np.nan,1.,1.,1.,1.]),np.full(5,1000.))
        self.assertEqual(row["missing_hit"],1)
        self.assertEqual(row["hit_error_to_original_anchor"]["n"],0)
        ref["selected"][0]=1.1
        with self.assertRaisesRegex(ValueError,"protected"):
            rays.masks(ref)

    def test_partial_runs_preserve_both_stages_and_calculate_available_macro(self):
        gt=np.full((2,3),1100.)
        a=np.full(gt.shape,1.1)
        b=np.full(gt.shape,1.108)
        row=rays.decompose(gt,a,b,np.ones(gt.shape,bool))
        pair=dict(status="scored",full_scan_delta_mm=None,regions={"all":row})
        key="full_spatial_minus_shared_native"
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            root=Path(temp)
            for stage in ("initial","final"):
                rays.store_unit(root,"scan55/"+stage,dict(status="scored",pairs={key:pair}))
                saved=rays.report(root)
            self.assertEqual(saved["completed"],2)
            for stage in ("initial","final"):
                unit=saved["units"]["scan55/"+stage]
                self.assertEqual(rays.sha(root/unit["source"]),unit["sha256"])
                macro=saved["macro"][stage][key]["by_quantity"]["common_geometry_component_mm"]
                self.assertIsNone(macro["equal_macro"])
                self.assertAlmostEqual(macro["available_mean"],8.)
                self.assertEqual(macro["n"],1)

    def test_complete_renderer_receipt_and_dtu_source_hashes(self):
        from experiments import dtu
        shape=(256,256)
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            run=Path(temp).resolve()
            vis=run/rays.results.site(55)/"metrics/initial/visible"
            vis.mkdir(parents=True)
            reference=run/"e2/runs/matcha-views/scan55/ref25/camera25.npz"
            reference.parent.mkdir(parents=True)
            a=np.ones(shape,dtype=np.float32)
            np.savez(reference,spatial=a,joint=a,selected=a,anchor=np.zeros(shape,bool),view_ids=[25,22,28])
            pfm=run/"e2/data/audit/scan55_25.pfm"
            pfm.parent.mkdir(parents=True)
            raw=b"Pf\n1600 1200\n-1\n"+np.full((1200,1600),1005.,"<f4").tobytes()
            pfm.write_bytes(raw)
            crc=zlib.crc32(raw)
            rays.put(Path(str(pfm)+".json"),dict(bytes=len(raw),crc=crc,sha256=rays.sha(pfm),entry="scan55/depth_map_0025.pfm"))
            groups=("shared_native","full_spatial","full_selected","depth_spatial","depth_selected")
            np.savez(vis/"first_hits.npz",**{g:a+i*.007 for i,g in enumerate(groups)})
            renderer=dict(scan=55,reference_view=25,gt_sha=rays.sha(pfm),first_hits_sha=rays.sha(vis/"first_hits.npz"),
                source_sha=rays.sha(reference),meshes={g:"d"*64 for g in groups},
                groups={g:dict(valid_reference=a.size,hit_reference=a.size) for g in groups})
            rays.put(vis/"metrics.json",renderer)
            with patch.dict(dtu.DEPTH_CRC,{55:crc}):
                full=rays.scan_stage(run,55,"initial")
            self.assertEqual(len(full["pairs"]),6)
            result=full["pairs"]["full_spatial_minus_shared_native"]
            self.assertLess(result["regions"]["all"]["mae_accounting"]["common_geometry_component_mm"],0)
            self.assertIsNone(result["full_scan_delta_mm"])
            renderer["first_hits_sha"]="f"*64
            rays.put(vis/"metrics.json",renderer)
            with self.assertRaisesRegex(ValueError,"Immutable input differs"):
                rays.scan_stage(run,55,"initial")


if __name__=="__main__":
    unittest.main()
