"""Offline checks for three equal-weight camera decisions and optical-depth raycasting."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import anchor_mesh_policy as policy


GROUPS = ("shared_native", "full_spatial", "full_selected", "depth_spatial", "depth_selected")
CAMERAS = (22, 25, 28)


def anchor_fixture():
    targets = np.ones((3, 1, 12), dtype=np.float64)
    masks = np.zeros_like(targets, dtype=bool)
    hits = {g: targets.copy() for g in GROUPS}
    total, common = (9, 5, 4), (7, 2, 1)
    for j in range(3):
        masks[j, 0, :total[j]] = True
        for i, g in enumerate(GROUPS):
            # Private hit pixels should never steer the common-anchor objective.
            hits[g][j, 0, :total[j]] += (0., .40, .020, .030, .040)[i]
        hits["shared_native"][j, 0, :common[j]] = (
            (1.0,)*7, (1.020, .980), (1.020,))[j]
        hits["full_spatial"][j, 0, :common[j]] = (
            (.991, .991, .991, 1.009, 1.009, 1.009, 1.6), (.991, 1.009), (1.009,))[j]
        for x in range(common[j], total[j]):
            hits[GROUPS[(x+j)%len(GROUPS)]][j, 0, x] = np.nan if x%2 else np.inf
        # One non-anchor ray per view also misses in one of the five meshes.
        hits["full_selected"][j, 0, -1] = np.inf
    return targets, masks, hits


class TestAnchorDecision(unittest.TestCase):
    def test_five_way_intersection_at_each_view_and_equal_view_medians(self):
        targets, masks, hits = anchor_fixture()
        result = policy.decide(targets, masks, hits)
        self.assertEqual(result["chosen"], "full_spatial")
        self.assertFalse(result["fallback"])
        # Native wins the pooled-anchor median and the ray-count-weighted score.
        # The full-spatial outlier would also make a per-view mean select native.
        expected = dict(zip(GROUPS, [40/3, 9., 20., 30., 40.]))
        for g in GROUPS:
            self.assertAlmostEqual(result["objective_mm"][g], expected[g], places=7)
        for cid, total, common in zip(CAMERAS, (9, 5, 4), (7, 2, 1)):
            row = result["views"][str(cid)]
            self.assertEqual(row["total_anchors"], total)
            self.assertEqual(row["common_anchors"], common)
            self.assertEqual(row["joint_nonanchor_hits"], masks.shape[-1]-total-1)

    def test_one_view_missing_one_group_falls_back_and_preserves_denominators(self):
        targets, masks, hits = anchor_fixture()
        hits["depth_selected"][1, 0, :5] = np.inf
        result = policy.decide(targets, masks, hits)
        self.assertEqual(result["chosen"], "shared_native")
        self.assertTrue(result["fallback"])
        self.assertTrue(all(result["objective_mm"][g] is None for g in GROUPS))
        self.assertEqual(result["views"]["25"]["total_anchors"], 5)
        self.assertEqual(result["views"]["25"]["common_anchors"], 0)
        self.assertEqual(result["views"]["22"]["common_anchors"], 7)
        self.assertEqual(result["views"]["28"]["common_anchors"], 1)

    def test_complete_absence_never_yields_zero_error(self):
        targets = np.ones((3, 2, 3))
        for miss in (np.inf, np.nan):
            with self.subTest(miss=miss):
                hits = {g: np.full(targets.shape, miss) for g in GROUPS}
                result = policy.decide(targets, targets.astype(bool), hits)
                self.assertTrue(result["fallback"])
                self.assertEqual(result["chosen"], "shared_native")
                self.assertTrue(all(result["objective_mm"][g] is None for g in GROUPS))
                self.assertTrue(all(v["common_anchors"] == 0 for v in result["views"].values()))

    def test_exact_tie_uses_fixed_order_despite_reverse_dict_insertion(self):
        targets = np.ones((3, 2, 3))
        hits = {g: targets + .125 for g in reversed(GROUPS)}
        result = policy.decide(targets, targets.astype(bool), hits)
        self.assertFalse(result["fallback"])
        self.assertEqual(result["chosen"], "shared_native")
        self.assertEqual([result["objective_mm"][g] for g in GROUPS], [125.]*5)


class TestMeshRaycasting(unittest.TestCase):
    def test_layered_planes_in_metres_from_front_side_and_behind(self):
        scratch = Path.cwd() / "runs" / "qa-anchor-mesh-policy"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            mesh = Path(temp) / "planes.ply"
            # Two opaque square planes at world z=1.5 and 2.4 m; the rear one is wider.
            vertices = [f"{x*r} {y*r} {z}" for r,z in ((1.,1.5),(2.5,2.4))
                        for x,y in ((-1,-1),(1,-1),(1,1),(-1,1))]
            faces = ["3 0 1 2","3 0 2 3","3 4 5 6","3 4 6 7"]
            mesh.write_text("\n".join(["ply","format ascii 1.0","element vertex 8","property float x",
                "property float y","property float z","element face 4",
                "property list uchar int vertex_indices","end_header",*vertices,*faces,""]),encoding="ascii")
            origins = np.array([[.07,.08,0.],[-1.3,.23,.4],[.1,.1,2.]])
            directions = np.array([[[.2,-.04,1],[.83,.07,1],[2,.1,1]],
                                   [[1,.2,1],[1,-.3,.5],[1,.1,0]],
                                   [[.03,.01,-1],[.5,.3,-1],[9,.1,-1]]])
            # The second camera's optical axis is +world X. All its directions have X=1.
            rays = np.concatenate((np.broadcast_to(origins[:,None,:],directions.shape),
                                   directions),axis=-1)[:,None].astype(np.float32)
            depth = policy.cast_mesh(mesh,rays,1)
            expected = np.array([[1.5,2.4,np.nan],[1.1,2.2,np.nan],[.5,.5,np.nan]])[:,None]
            self.assertEqual(depth.shape,expected.shape)
            np.testing.assert_array_equal(np.isfinite(depth),np.isfinite(expected))
            np.testing.assert_allclose(depth[np.isfinite(expected)],expected[np.isfinite(expected)],atol=1e-5,rtol=0)


if __name__ == "__main__":
    unittest.main()
