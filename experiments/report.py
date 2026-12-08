"""Build a deterministic Chinese E1 lab record from server-side JSON summaries."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile


SCANS = ("scan24", "scan37", "scan40", "scan106")
METHODS = {"affine": "全局仿射", "one": "单分区", "edge": "边缘分区",
           "spatial_median": "空间中位数", "joint_mean": "联合加权均值",
           "joint_median": "联合加权中位数", "always": "全部接受",
           "one_or_more": "至少一票且无反对", "both": "两票同意"}
TIMING = {"uniform": "匀速", "exposure": "按显露率", "readable": "按可三角化程度"}


def value(x, percent=False):
    if type(x) not in (int, float) or not math.isfinite(x):
        return "—"
    return f"{x:.2%}" if percent else f"{x:.3f}"


def table(head, rows):
    def line(row):
        return "| " + " | ".join(str(x).replace("|", "／") for x in row) + " |"
    return "\n".join([line(head), line(["---"] * len(head)), *(line(r) for r in rows)])


def scene_report(data, key):
    scenes = data["scenes"]
    # Reconstruct each macro directly from scene rows. Earlier summaries omitted
    # some aggregates, including the structured-light and update-risk columns.
    by_name = {s: scenes[s]["results"] for s in SCANS if s in scenes}
    if not by_name or not all(by_name.values()):
        raise ValueError("no scene results")
    keys = [k for k in METHODS if any(k in v for v in by_name.values())]
    if not keys:
        raise ValueError("no known methods")

    def mean(k, field="mae_mm"):
        vals = [by_name.get(s, {}).get(k, {}).get(field) for s in SCANS]
        return fmean(vals) if all(value(v) != "—" for v in vals) else None

    extra = {"audit_gt": [("stl_oneway_mm", "到结构光点云单向距离 mm")],
             "photo_gate": [("improve5", "改善 >5 mm"), ("damage5", "恶化 >5 mm")]}.get(key, [])
    header = ["方法", *SCANS, "等权 MAE", "等权 P90", "≤10 mm", *(h for _, h in extra)]
    rows = []
    for k in keys:
        cells = [value(by_name.get(s, {}).get(k, {}).get("mae_mm")) for s in SCANS]
        rows.append([METHODS[k], *cells, value(mean(k)), value(mean(k, "p90_mm")),
                     value(mean(k, "within10"), True),
                     *(value(mean(k, f), key == "photo_gate") for f, _ in extra)])
    lines = [table(header, rows)]
    if len(by_name) != len(SCANS):
        lines.append(f"仅有 {len(by_name)} 个场景，暂不计算四景等权指标。")
    if key == "audit_gt":
        counts = [by_name.get(s, {}).get("one", {}).get("n") for s in SCANS]
        if all(type(n) is int and n > 0 for n in counts):
            lines.append(f"单分区基线共计 {sum(counts):,} 个有效像素。")
        lines.append("评测限于相机 25 的中心裁切有效深度。单向距离缺少反向完整度，不能作为官方 DTU Chamfer。")
    if key in ("weighted", "crosscam", "audit_gt") and mean("joint_median") is not None:
        worse = [s for s in SCANS if "one" in by_name[s]
                 and by_name[s]["joint_median"]["mae_mm"] > by_name[s]["one"]["mae_mm"]]
        if worse:
            lines.append("联合加权中位数在 " + "、".join(worse) + " 上的 MAE 高于单分区，需保留失败案例。")
        if key == "audit_gt" and mean("edge") is not None and mean("joint_median") >= mean("edge"):
            lines.append("联合加权中位数未降低边缘分区的四景平均误差，不能据此宣称整体更优。")
    if key == "photo_gate":
        lines.append("改善与恶化均对照单分区，分母为全部有效像素。实拍投票检验初始化候选，未检验视频补面。")
        if all(mean(k, f) is not None for k in ("both", "always") for f in ("damage5", "improve5")):
            if all(mean("both", f) < mean("always", f) for f in ("damage5", "improve5")):
                lines.append("两票同意减少了大幅恶化，也减少了大幅改善。后续需在相同更新覆盖率下比较。")
    return lines


def route_report(rows):
    if not rows or len({(r["family"], r["case"]) for r in rows}) != len(rows):
        raise ValueError("empty or repeated route cases")
    same = sum(r["selected"]["active"] == r["selected"]["reveal"] for r in rows)
    lines = [f"共记录 {len(rows)} 组设置，主动与仅按显露率选路有 {same} 组同向。旋转与成对真值共享场景，不能当作独立样本。"]
    if same == len(rows):
        lines.append("两种策略的选择完全相同。相对固定方向的收益无法证明组合打分有额外价值。")
    results = []
    for family in sorted({r["family"] for r in rows}):
        group = [r for r in rows if r["family"] == family]
        for key, label in (("fixed", "固定"), ("active", "主动"), ("reveal", "显露率")):
            pos, neg = [], []
            for r in group:
                (pos if r["case"].startswith("c") else neg).append(r["outcomes"][r["selected"][key]])
            total = sum(x["gt_m2"] for x in pos)
            recall = sum(x["recovered_m2"] for x in pos) / total if total else None
            results.append([family, label, value(recall, True),
                            *(f"{fmean(v['false_m2'] for v in items):.5f}" if items else "—"
                              for items in (pos, neg))])
    lines.append(table(["基线组", "策略", "有面召回", "有面误补 m²", "空场误补 m²"], results))
    return lines


def timing_report(data):
    rows = [v for v in data["aggregate"] if v["method"] in TIMING]
    if not rows:
        raise ValueError("no schedule results")
    lines = [table(["基线组", "取帧规则", "有面召回", "配对 F1"],
                   [[r["family"], TIMING[r["method"]], value(r["recall"], True),
                     value(r["paired_micro_f1"])] for r in rows])]
    overall = {r["method"]: r["paired_micro_f1"] for r in rows if r["family"] == "ALL"}
    if overall.keys() == TIMING.keys() and overall["uniform"] >= max(overall.values()):
        lines.append("两种自适应取帧均未超过匀速的合并配对 F1。保留匀速作为后续对照。")
    lines.append("每条路径固定 16 帧、方向、终点和路程。配对 F1 将空场误补计入假阳性。")
    return lines


def twins_report(data):
    rows = []
    for name, label in (("none", "不调用视频"), ("fixed", "固定"), ("active", "主动")):
        v = data["policies"][name]
        rows.append([label, v["clips"], "、".join(map(str, v["valid_poses"])) or "—",
                     value(v["card_recall"], True), f"{v['card_false_m2']:.5f}",
                     f"{v['empty_false_m2']:.5f}", value(v["twin_weak_mae_mm"])])
    return [table(["策略", "视频数", "各段有效位姿数", "有面召回", "有面误补 m²", "空场误补 m²",
                   "配对弱区 MAE mm"], rows),
            "同一预测接受两套相反真值的审计。两套标签不增加独立观测，恢复隐藏结构仍依赖先验。"]


def stability_report(data):
    rows = []
    for name, label in (("one", "原始面"), ("always", "全部接受"),
                        ("stable", "稳定性筛选"), ("shuffled", "同预算随机")):
        v = data["macro"][name]
        rows.append([label, value(v["coverage"], True), value(v["mae_mm"]),
                     value(v["improve5"], True), value(v["damage5"], True),
                     value(v.get("risk5_given_update"), True)])
    return [table(["策略", "候选更新覆盖率", "MAE mm", "改善 >5 mm", "恶化 >5 mm", "更新后恶化风险"], rows),
            "重采样只使用实拍匹配。所有策略锁定原始锚点，随机组和筛选组的逐景更新数相同。"
            "改善和恶化比例以全部有效像素为分母，最后一列以更新像素为分母。",
            table(["候选覆盖率", "置信排序 MAE mm", "随机 MAE mm", "置信排序风险", "随机风险"],
                  [[f"{item['percent']}%", value(item["confidence"]["mae_mm"]),
                    value(item["shuffled"]["mae_mm"]), value(item["confidence"].get("risk5_given_update"), True),
                    value(item["shuffled"].get("risk5_given_update"), True)] for item in data["macro_curve"]])]


def render(root):
    lines = ["# 稀疏三视图实验记录", "核心问题是固定实拍输入和视频预算后，主动选择相机路径能否增加隐藏表面恢复，同时控制误补。",
             "## 证据边界", "逐景数值为深度 MAE，单位为 mm。各场景等权，P90 列取逐景第 90 百分位的均值。破折号表示缺项或不适用。"]
    records = []

    def section(title, path, fn):
        lines.append("## " + title)
        rel = path.relative_to(root).as_posix()
        if not path.is_file():
            lines.append(f"尚无汇总，等待 `{rel}`。")
            return
        try:
            raw = path.read_bytes()
            rows = fn(json.loads(raw))
        except (ValueError, TypeError, KeyError, AttributeError, OSError, IndexError, ArithmeticError) as exc:
            lines.append(f"无法核实 `{rel}`，本节暂不计入结论（{type(exc).__name__}）。")
            return
        lines.extend(rows)
        records.append([f"`{rel}`", "`" + sha256(raw).hexdigest() + "`"])

    runs = root / "runs"
    for key, title in (("audit_gt", "实拍可见表面的独立真值"),
                       ("weighted", "空间五折留出，使用匹配深度代理"),
                       ("crosscam", "跨相机留出，排除重复参考像素"),
                       ("photo_gate", "实拍重投影投票")):
        section(title, runs / key / "summary.json", lambda d: scene_report(d, key))
    lines.append("两种留出实验共享匹配器。代理误差可用于诊断，精度结论需由独立真值检验。")
    section("实拍证据重采样与同预算对照", runs / "stability/summary.json", stability_report)
    section("理想帧下的选路", runs / "routes/summary.json", route_report)
    section("理想帧下的取帧", runs / "timing/summary.json", timing_report)
    section("CamI2V 生成视频配对审计", runs / "cami_twins/summary.json", twins_report)

    def compare(data):
        diff, total = data["differences"], data["total"]
        if not isinstance(diff, dict) or type(total) is not int or total <= 0:
            raise ValueError("invalid comparison")
        msg = f"核对 {total} 项，差异 {len(diff)} 项。"
        return [msg + ("请先检查差异再合并结果。" if diff else "所列指标在记录的容差内一致。")]

    replays = sorted(runs.glob("replay-*/comparison.json"))
    for p in replays:
        section("回放核验 " + p.parent.name, p, compare)
    if not replays:
        lines.extend(["## 回放核验", "尚无回放比较文件。"])
    lines.extend(["## 下一步", "先检查生成帧的有效位姿和视差，再比较同预算策略。单独保留空场误补、未通过定姿的片段和失败场景。新方法应冻结参数后在独立场景复核。",
                  "## 复现与恢复", f"任务根目录为 `{root}`。只在该目录下读取记录或续跑。"])
    for file, desc in (("run.json", "运行清单"), ("logs/events.tsv", "阶段事件"),
                       ("logs/freeze-sm70.txt", "环境版本"), ("logs/predictions-before-gt.sha256", "真值评测前的预测散列"),
                       ("status.sh", "检查作业状态"), ("recover.sh", "确认旧进程和锁状态后恢复")):
        marker = "" if (root / file).is_file() else "（未找到）"
        lines.append(f"- {desc} `{root / file}`{marker}")
    lines.append("## 报告输入")
    lines.append(table(["相对任务根目录的路径", "SHA256"], records) if records else "暂无可核实的汇总文件。")
    return "\n\n".join(lines) + "\n"


def atomic_write(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Markdown file under ROOT")
    args = parser.parse_args(argv)
    root = args.root.resolve(strict=True)
    out = (root / args.out).resolve()
    if root not in out.parents or out.suffix.lower() != ".md":
        parser.error("choose a .md file under --root")
    content = render(root).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        old = out.read_bytes()
        if old == content:
            print("Unchanged", out)
            return
        history = out.with_suffix(".history")
        if history.is_symlink():
            raise ValueError("refusing symlinked history directory")
        history.mkdir(exist_ok=True)
        archive = history / (sha256(old).hexdigest() + ".md")
        if not archive.exists():
            atomic_write(archive, old)
        elif archive.read_bytes() != old:
            raise ValueError("historical report digest mismatch")
    atomic_write(out, content)
    print("Updated", out)


if __name__ == "__main__":
    main()
