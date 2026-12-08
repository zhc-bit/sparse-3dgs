"""Synthetic JSON only. No project datasets, video models or network required."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from experiments import report


class Report(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        self.out = self.root / "record.md"
        self.args = ["--root", str(self.root), "--out", self.out.name]

    def put(self, module, data, filename="summary.json"):
        p = self.root / "runs" / module / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data), encoding="utf-8")
        return p

    def test_absence_invalid_refresh_and_history(self):
        report.main(self.args)
        old = self.out.read_bytes()
        self.assertIn("暂无可核实", old.decode())
        report.main(self.args)
        self.assertFalse(self.out.with_suffix(".history").exists())
        self.put("routes", []).write_text("{", encoding="utf-8")
        report.main(self.args)
        changed = self.out.read_text(encoding="utf-8")
        self.assertIn("无法核实", changed)
        self.assertIn("尚无汇总，等待 `runs/cami_twins/summary.json`", changed)
        archive = self.root / "record.history" / (sha256(old).hexdigest() + ".md")
        self.assertEqual(archive.read_bytes(), old)
        report.main(self.args)
        self.assertEqual(len(list(archive.parent.glob("*.md"))), 1)

    def test_mean_from_scenes_with_missing_macro_fields(self):
        scenes = {}
        for i, scan in enumerate(report.SCANS):
            scenes[scan] = {"results": {
                "one": dict(n=50, mae_mm=1 + i, within10=.5, p90_mm=6, stl_oneway_mm=10 + i),
                "joint_median": dict(n=50, mae_mm=2 + i, within10=.3, p90_mm=7,
                                     stl_oneway_mm=13 + i)}}
        self.put("audit_gt", dict(scenes=scenes, macro={}))
        text = report.render(self.root)
        self.assertIn("2.500 | 6.000 | 50.00% | 11.500", text)
        self.assertIn("200 个有效像素", text)
        self.assertIn("需保留失败案例", text)
        del scenes["scan106"]
        self.put("audit_gt", dict(scenes=scenes, macro={}))
        self.assertIn("暂不计算四景等权指标", report.render(self.root))

    def test_route_timing_twins_and_replay(self):
        outcome = {"gt_m2": 1., "recovered_m2": .75, "false_m2": .001}
        sel = {name: "down" for name in ("active", "fixed", "reveal")}
        self.put("routes", [dict(family="ideal038", case="c0", selected=sel,
                                 outcomes={"down": outcome})])
        self.put("timing", dict(aggregate=[
            dict(family="ALL", method=name, recall=.5, paired_micro_f1=score)
            for name, score in zip(report.TIMING, [.5, .3, .4])]))
        self.put("cami_twins", dict(policies={k: dict(
            clips=0 if k == "none" else 1, valid_poses=[] if k == "none" else [11],
            card_recall=.5, card_false_m2=.01234, empty_false_m2=.04567, twin_weak_mae_mm=3.)
            for k in ("none", "fixed", "active")}))
        self.put("replay-sample", dict(total=17, differences={"a": [1, 2]}), "comparison.json")
        text = report.render(self.root)
        for token in ("1 组同向", "均未超过匀速", "0.01234", "0.04567", "核对 17 项，差异 1 项"):
            self.assertIn(token, text)
        self.assertNotIn("无法核实", text)


if __name__ == "__main__":
    unittest.main()
