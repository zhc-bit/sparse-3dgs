"""Rebuild published round-two metrics without opening raw data, weights, meshes, or checkpoints."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory


SCANS = (55, 63, 65, 69, 83, 97)
GROUPS = ("native", "shared_native", "full_spatial", "full_selected", "depth_spatial", "depth_selected")
STAGES = ("initial", "final")
FIELDS = ("accuracy_mm", "completeness_mm", "chamfer_mm")
PAIRS = (("shared_native", "full_spatial"), ("full_spatial", "full_selected"),
         ("shared_native", "depth_spatial"), ("depth_spatial", "depth_selected"),
         ("depth_spatial", "full_spatial"), ("depth_selected", "full_selected"),
         ("native", "shared_native"))
EVALUATOR = "927f7dd95eb8a61db65f910c8a8f7d577e599ad92f35139fd1d4cd75186e59ba"
MAX_JSON = 32*1024*1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)+"\n").encode("utf-8")


def good_hash(s):
    return isinstance(s,str) and len(s)==64 and all(c in "0123456789abcdef" for c in s)


def finite(n):
    return type(n) in (int,float) and math.isfinite(n)


def summarize(values):
    present={str(scan):values[str(scan)] for scan in SCANS if str(scan) in values}
    missing=[scan for scan in SCANS if str(scan) not in present]
    complete=not missing
    return dict(n=len(present),expected=len(SCANS),missing=missing,by_scan=present,
                available_mean=fmean(present.values()) if present else None,
                equal_macro=fmean(present.values()) if complete else None,
                leave_one_out={s:fmean(v for k,v in present.items() if k!=s) for s in present} if complete else {})


class Sources:
    def __init__(self,run):
        self.run=run
        self.hashes={}
        self.cache={}
        self.errors=[]

    def read(self, rel):
        if rel in self.cache:
            return self.cache[rel]
        p=self.run/rel
        if not p.is_file():
            return None
        if p.resolve()!=self.run and self.run not in p.resolve().parents:
            raise ValueError(f"Input resolves outside the job: {rel}")
        if p.suffix.lower()!=".json" or p.stat().st_size>MAX_JSON:
            raise ValueError(f"Expected a bounded JSON result receipt: {rel}")
        with p.open("rb") as stream:
            data=stream.read(MAX_JSON+1)
        if len(data)>MAX_JSON:
            raise ValueError(f"Result grew beyond size limit: {rel}")
        self.hashes[rel]=dict(sha256=digest(data),bytes=len(data))
        obj=json.loads(data)
        if not isinstance(obj,dict):
            raise ValueError(f"Result is not a JSON object: {rel}")
        self.cache[rel]=obj
        return obj

    def attempt(self, label, func, fallback):
        try:
            return func()
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            self.errors.append(dict(unit=label,error=type(exc).__name__,detail=str(exc).replace(str(self.run)+os.sep,"")))
            return fallback


def site(scan,v2=True):
    return f"{'e2-surface-v2' if v2 else 'e2'}/e2/scan{scan}"


def mesh_paths(scan,stage,group):
    actual="shared_native" if stage=="initial" and group=="native" else group
    roots=[site(scan)]
    if actual in ("shared_native","native"):
        # Only the raw native initial surface and the free native result precede v2.
        if stage=="initial" or actual=="native":
            roots.append(site(scan,False))
    paths=[f"{r}/metrics/{stage}/{actual}/metrics.json" for r in roots]
    if group=="native" and stage=="final":
        paths.insert(0,f"metrics/native-scan{scan}/metrics.json")
    return actual,roots,paths


def metric_record(record,scan):
    inputs=record["inputs"]
    expected=dict(scan=scan,evaluator=EVALUATOR,seed=23,metres_to_mm=1000.,density_mm=.2,patch_mm=60.,truncation_mm=20.)
    if any(inputs.get(k)!=v for k,v in expected.items()) or not good_hash(inputs.get("mesh")):
        raise ValueError("DTU evaluator configuration or mesh fingerprint differs")
    truth=inputs["truth"]
    if set(truth)!={f"ObsMask{scan}_10.mat",f"Plane{scan}.mat",f"stl{scan:03d}_total.ply"} or not all(map(good_hash,truth.values())):
        raise ValueError("Invalid independent DTU evaluation fingerprints")
    if any(not finite(record[k]) or record[k]<0 for k in FIELDS):
        raise ValueError("Invalid DTU distances")
    if not math.isclose(record["chamfer_mm"],(record["accuracy_mm"]+record["completeness_mm"])/2,abs_tol=1.e-6,rel_tol=1.e-7):
        raise ValueError("Directional means differ from recorded Chamfer")
    counts={k:record[k] for k in ("prediction_points_retained","scan_points_retained",
            "surface_samples_down","prediction_points_in_mask","scan_points_above_plane") if k in record}
    if any(type(counts.get(k))!=int or counts[k]<=0 for k in ("scan_points_retained","prediction_points_retained")):
        raise ValueError("Scoring denominator absent or empty")
    protocol=digest(encode({k:v for k,v in inputs.items() if k!="mesh"}))
    return {**{k:record[k] for k in FIELDS},**counts,"mesh_sha256":inputs["mesh"],"evaluation_sha256":protocol}


def read_mesh(src,scan,stage,group):
    actual,roots,paths=mesh_paths(scan,stage,group)
    scores={}
    for path in paths:
        doc=src.read(path)
        if doc is not None:
            scores[path]=metric_record(doc,scan)
    if not scores:
        return dict(status="pending",expected_source=paths[0])
    path,selected=next(iter(scores.items()))
    if any(r!=selected for r in scores.values()):
        raise ValueError(f"Duplicate result records disagree: {list(scores)}")
    receipts=[]
    for root in roots:
        if stage=="final":
            marks=[(f"{root}/final_meshes/{actual}/round2-mesh.json",True)]
        else:
            marks=[(f"{root}/initial_meshes/{actual}.json",False),
                   (f"{root}/metrics/initial/{actual}/initial-source.json",False)]
        for marker,final in marks:
            record=src.read(marker)
            if record is not None:
                h=record["artifacts"]["tetra_mesh_binary_search_7.ply"] if final else record["mesh"]
                if h!=selected["mesh_sha256"]:
                    raise ValueError(f"Mesh and score digests disagree: {marker} vs {path}")
                receipts.append(marker)
    return dict(status="scored",source=path,corroborating_sources=list(scores)[1:],artifact_receipts=receipts,
                initial_alias_of="shared_native" if (stage,group)==("initial","native") else None,**selected)


def read_visible(src,scan,stage):
    path=f"{site(scan)}/metrics/{stage}/visible/metrics.json"
    v=src.read(path)
    if v is None:
        return dict(status="pending",expected_source=path)
    if v["scan"]!=scan or v["reference_view"]!=25 or not good_hash(v["gt_sha"]) or not good_hash(v["first_hits_sha"]):
        raise ValueError("Reference view or first-hit/ground truth fingerprint differs")
    rows=v["groups"]
    if not rows or set(rows)-set(GROUPS) or set(rows)!=set(v["meshes"]):
        raise ValueError("Visible renderer group inputs differ")
    for k,row in rows.items():
        if not good_hash(v["meshes"][k]) or not 0<=row["hit_reference"]<=row["valid_reference"]:
            raise ValueError("Visible denominator or mesh fingerprint differs")
    return dict(status="scored",source=path,reference_camera=25,groups=rows,meshes=v["meshes"],
                missing_groups=[g for g in GROUPS if g not in rows and not (stage=="initial" and g=="native")])


def read_depth(src,scan):
    root=f"e2/runs/round2_depth/scan{scan}"
    path=f"{root}/metrics/depth.json"
    v=src.read(path)
    if v is None:
        return dict(status="pending",expected_source=path)
    frozen=src.read(f"{root}/frozen.json")
    if v["scan"]!=scan or v["reference_camera"]!=25 or not good_hash(v["pfm_sha"]) or not good_hash(v["depth_sha"]):
        raise ValueError("Invalid camera-25 report")
    if not frozen or v["depth_sha"]!=frozen["depth_sha"] or v["protocol"]!=frozen["protocol"]:
        raise ValueError("Camera-25 scores and frozen prediction differ")
    methods=v["methods"]
    for k in ("spatial","selected"):
        if not finite(methods[k]["mae_mm"]) or not 0<=methods[k]["updated_pixels"]<=methods[k]["eligible_pixels"]<=v["valid"]:
            raise ValueError("Invalid camera-25 distances or denominators")
    return dict(status="scored",source=path,freeze=f"{root}/frozen.json",valid=v["valid"],
                grid_pixels=v["grid_pixels"],methods=methods,protocol=v["protocol"])


def group_stats(scenes):
    by_group={}
    by_pair={}
    for stage in STAGES:
        by_group[stage]={}
        by_pair[stage]={}
        for name in GROUPS:
            vals={s:row[stage][name] for s,row in scenes.items() if row[stage][name]["status"]=="scored"}
            by_group[stage][name]={k:summarize({s:r[k] for s,r in vals.items()}) for k in FIELDS}
        for start,end in PAIRS:
            if stage=="initial" and (start,end)==("native","shared_native"):
                continue
            rows=[(s,row[stage][start],row[stage][end]) for s,row in scenes.items()]
            same={s:(a,b) for s,a,b in rows if a.get("status")==b.get("status")=="scored"
                  and a["evaluation_sha256"]==b["evaluation_sha256"]}
            by_pair[stage][f"{end}_minus_{start}"]={k:summarize({s:b[k]-a[k] for s,(a,b) in same.items()}) for k in FIELDS}
    change={}
    for group in GROUPS:
        rows=[(s,row["initial"][group],row["final"][group]) for s,row in scenes.items()]
        same={s:(a,b) for s,a,b in rows if a.get("status")==b.get("status")=="scored"
              and a["evaluation_sha256"]==b["evaluation_sha256"]}
        change[group]={k:summarize({s:b[k]-a[k] for s,(a,b) in same.items()}) for k in FIELDS}
    return by_group,by_pair,change


def record_failure(src,scan,stage,group):
    base=src.run/site(scan)/"score_existing"/stage/group
    if not base.is_dir():
        return None
    files=[]
    for pattern in ("failure-*/error.log","attempt-*/failure.log"):
        files.extend(base.glob(pattern))
    if not files:
        return None
    latest=max(files,key=lambda p:p.stat().st_mtime_ns)
    return dict(attempts=len(files),latest=latest.relative_to(src.run).as_posix())


def report_tree(x, run, level=0):
    """Keep aggregate JSON values. Large per-pixel/per-frame arrays stay in the source receipt."""
    if level>=12:
        return {"omitted":"depth limit"}
    if isinstance(x,dict):
        if len(x)>500:
            return {"omitted_dictionary_entries":len(x)}
        return {k:report_tree(v,run,level+1) for k,v in x.items()}
    if isinstance(x,list):
        if len(x)>64:
            return {"omitted_array_length":len(x)}
        return [report_tree(v,run,level+1) for v in x]
    if isinstance(x,str):
        return x.replace(str(run)+os.sep,"")[:1000]
    if isinstance(x,float) and not math.isfinite(x):
        return None
    return x


def evidence(src,extra):
    entries={"group_report":"metrics/round2-group-report.json"}
    for name,pattern in (("heldout_surface","metrics/heldout-surface-audit/summary-*.json"),
                         ("pose_noise_replay","metrics/pose-noise-replay/*/summary-*.json")):
        for p in sorted(src.run.glob(pattern)):
            rel=p.relative_to(src.run).as_posix()
            entries[name+"/"+rel]=rel
    for rel in extra:
        path=Path(rel)
        if (path.is_absolute() or ".." in path.parts or path.suffix!=".json"
                or any(p in ("data","models","weights","checkpoints") or p.startswith("env-") for p in path.parts)):
            raise ValueError(f"--e1-json requires a published relative JSON report: {rel}")
        entries["extra/"+path.as_posix()]=path.as_posix()
    result={}
    for key,rel in sorted(entries.items()):
        def take():
            doc=src.read(rel)
            if doc is None:
                return dict(status="pending",expected_source=rel)
            data=report_tree(doc,src.run)
            if key=="group_report":
                for name in ("groups","control_groups","units","controls","interfaces"):
                    if isinstance(doc.get(name),list):
                        data[name]=[report_tree(v,src.run) for v in doc[name]]
            return dict(status="published",source=rel,summary=data)
        result[key]=src.attempt("E1/"+key,take,dict(status="invalid",source=rel))
    return result


def heldout_units(e1):
    unique={}
    for item in e1.values():
        if item.get("status")!="published" or "heldout-surface-audit/" not in item["source"]:
            continue
        for u in item["summary"].get("units",[]):
            if not isinstance(u,dict) or not all(k in u for k in ("unit","source_sha256","truth_sha256","cells")):
                continue
            identity=(u["unit"],u["source_sha256"],u["truth_sha256"])
            if identity in unique:
                continue
            unique[identity]={k:u[k] for k in ("unit","source_points","submitted","cells","restricted_hidden_recall",
                              "registration","qualified_confirmation") if k in u}
            unique[identity].update(source=item["source"],prediction_sha256=u["source_sha256"],truth_sha256=u["truth_sha256"])
    return list(unique.values())


def build(run,extra):
    src=Sources(run)
    scenes={}
    depth={}
    visible={}
    errors_on_disk=[]
    for scan in SCANS:
        s=str(scan)
        scenes[s]={}
        visible[s]={}
        for stage in STAGES:
            scenes[s][stage]={}
            for group in GROUPS:
                unit=f"scan{scan}/{stage}/{group}"
                row=src.attempt(unit,lambda:read_mesh(src,scan,stage,group),{"status":"invalid"})
                scenes[s][stage][group]=row
                if row["status"]!="scored":
                    note=src.attempt(unit+"/failure-log",lambda:record_failure(src,scan,stage,group),None)
                    if note:
                        errors_on_disk.append(dict(unit=unit,**note))
            v=src.attempt(f"visible/{s}/{stage}",lambda:read_visible(src,scan,stage),{"status":"invalid"})
            if v.get("status")=="scored":
                mismatched=[g for g,h in v["meshes"].items() if scenes[s][stage][g].get("mesh_sha256",h)!=h]
                if mismatched:
                    src.errors.append(dict(unit=f"visible/{s}/{stage}",error="MeshMismatch",detail=" ".join(mismatched)))
                    v={"status":"invalid","source":v["source"]}
            visible[s][stage]=v
        depth[s]=src.attempt(f"depth/{s}",lambda:read_depth(src,scan),{"status":"invalid"})
    by_group,paired,change=group_stats(scenes)
    for scan in SCANS:
        for stage in STAGES:
            accepted=scenes[str(scan)][stage]
            protocols={r["evaluation_sha256"] for r in accepted.values() if r.get("status")=="scored"}
            if len(protocols)>1:
                src.errors.append(dict(unit=f"scan{scan}/{stage}",error="IncomparableProtocol",
                                       detail="Directional scores use different GT/evaluator settings; mismatched pairs omitted"))
    scored={s:x for s,x in depth.items() if x.get("status")=="scored"}
    depth_protocols={x["protocol"] for x in scored.values()}
    if len(depth_protocols)>1:
        src.errors.append(dict(unit="depth",error="IncomparableProtocol",detail="Mixed frozen prediction protocols; depth macro withheld"))
        scored={}
    dep_pairs=summarize({s:r["methods"]["selected"]["mae_mm"]-r["methods"]["spatial"]["mae_mm"] for s,r in scored.items()})
    dep_means={k:summarize({s:r["methods"][k]["mae_mm"] for s,r in scored.items()}) for k in ("spatial","selected")}
    checks={}
    for label,path in {"budget":"e2-surface-v2/runs/round2_matcha_camera_v2/gaussian_budget.json",
                       "v2_protocol":"e2-surface-v2/runs/round2_matcha_camera_v2/protocol.json",
                       "depth_protocol":"e2/runs/round2_depth/manifest.json"}.items():
        obj=src.attempt(label,lambda:src.read(path),None)
        checks[label]=dict(source=path,available=obj is not None)
        if obj is not None and label=="budget":
            checks[label].update(count=obj.get("count"),scan=obj.get("scan"))
    e1=evidence(src,extra)
    vr={}
    for stage in STAGES:
        vr[stage]={}
        for group in GROUPS:
            vals={s:v[stage]["groups"][group] for s,v in visible.items()
                  if v[stage].get("status")=="scored" and group in v[stage]["groups"]}
            vr[stage][group]={k:summarize({s:r[k] for s,r in vals.items() if finite(r.get(k))})
                              for k in ("coverage","common_mae_mm","mae_mm","mean_anchor_abs_diff_mm")}
    return (dict(format_version=1,expected_scans=list(SCANS),groups=list(GROUPS),stages=list(STAGES),
            e1=e1,heldout_units=heldout_units(e1),e2=dict(mesh=scenes,by_group=by_group,paired=paired,final_minus_initial=change,visible=visible,
                         visible_by_group=vr,camera25=depth,camera25_group=dep_means,camera25_selected_minus_spatial=dep_pairs),
            provenance=checks,source_errors=src.errors,archived_failures=errors_on_disk,
            producer_sha256=digest(Path(__file__).read_bytes())),src.hashes)


def numbers(obj,src=None,path=()):
    if isinstance(obj,dict):
        source=obj.get("source",src)
        if not isinstance(source,str):
            source=src
        for k,v in obj.items():
            yield from numbers(v,source,(*path,str(k)))
    elif isinstance(obj,list):
        for i,v in enumerate(obj):
            yield from numbers(v,src,(*path,str(i)))
    elif finite(obj):
        pointer="/"+"/".join(x.replace("~","~0").replace("/","~1") for x in path)
        item=dict(value=obj,source=src)
        if len(path)>1 and path[0]=="e2" and src is None:
            origin={"by_group":"mesh","paired":"mesh","final_minus_initial":"mesh",
                    "camera25_group":"camera25","camera25_selected_minus_spatial":"camera25",
                    "visible_by_group":"visible"}.get(path[1])
            if origin:
                item["derived_from"]="/e2/"+origin
        yield pointer,item


def fmt(x,decimals=5):
    return f"{x:.{decimals}f}" if finite(x) else "—"


def markdown(r,version,hashes):
    e=r["e2"]
    lines=["# 稀疏三视图重建第二轮结果","",f"快照 `{version}`。全部路径相对于作业根目录。"
           "下表显示已发布的评分。缺少结果与数值为零分别表示。","","## E2 六景参考深度","",
           "| 场景 | 空间中值 MAE mm | 9 窗 MAE mm | 9 窗减空间 mm | 更新 / 合格像素 |",
           "|---|---:|---:|---:|---:|"]
    for s,d in e["camera25"].items():
        if d["status"]!="scored":
            lines.append(f"| scan{s} | {d['status']} | — | — | — |")
            continue
        a,b=(d["methods"][k] for k in ("spatial","selected"))
        lines.append(f"| scan{s} | {fmt(a['mae_mm'])} | {fmt(b['mae_mm'])} | {fmt(b['mae_mm']-a['mae_mm'])} | {b['updated_pixels']} / {b['eligible_pixels']} |")
    d=e["camera25_selected_minus_spatial"]
    lines.extend(["",f"六景配对完成 {d['n']}/6。六景等权 MAE 差为 {fmt(d['equal_macro'])} mm。"])
    for stage in STAGES:
        lines.extend(["","## "+("E2 优化前网格" if stage=="initial" else "E2 优化后网格"),"",
                      "| 场景 | 组别 | 准确性 mm | 完整性 mm | 双向均值 mm | 保留预测点 / 扫描点 |","|---|---|---:|---:|---:|---:|"])
        for s,scene in e["mesh"].items():
            for g,v in scene[stage].items():
                if stage=="initial" and g=="native":
                    continue
                if v["status"]=="scored":
                    lines.append(f"| {s} | {g} | {fmt(v['accuracy_mm'])} | {fmt(v['completeness_mm'])} | {fmt(v['chamfer_mm'])} | {v['prediction_points_retained']} / {v['scan_points_retained']} |")
                else:
                    lines.append(f"| {s} | {g} | {v['status']} | — | — | — |")
        lines.extend(["","| 后组减前组 | 已配对 | 已配对场景均值 mm | 六景等权 mm | 缺失场景 |","|---|---:|---:|---:|---|"])
        for name,stats in e["paired"][stage].items():
            v=stats["chamfer_mm"]
            lines.append(f"| {name} | {v['n']}/6 | {fmt(v['available_mean'])} | {fmt(v['equal_macro'])} | {', '.join(map(str,v['missing'])) or '无'} |")
    lines.extend(["","## 参考视图首交与已测锚点","","下表汇总各组实际存在的联合可见评分，逐景有效像素数、首交覆盖与锚点损伤见 RESULTS.json。",
                  "","| 阶段 | 组别 | 有共同像素 MAE 的场景 | 六景等权 MAE mm |","|---|---|---:|---:|"])
    for stage in STAGES:
        for group,metrics in e["visible_by_group"][stage].items():
            if stage=="initial" and group=="native":
                continue
            v=metrics["common_mae_mm"]
            lines.append(f"| {stage} | {group} | {v['n']}/6 | {fmt(v['equal_macro'])} |")
    lines.extend(["","## E1 视频读出与留出验证","","| 结果记录 | 状态 | 源文件 |","|---|---|---|"])
    for name,item in r["e1"].items():
        source=item.get("source",item.get("expected_source"))
        lines.append(f"| {name} | {item['status']} | `{source}` |")
    groups=r["e1"].get("group_report",{}).get("summary",{}).get("groups",[])
    if groups:
        lines.extend(["","| 场景 | 生成入口 | 生成调用 / 预期 | 几何读出 / 预期 | 可定位帧 / 读出帧位置 | 弱区写回 | 隐藏候选点 / 写入格 |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        for g in groups:
            if not isinstance(g,dict):
                continue
            def pair(k,j):
                return f"{g.get(k,'—')} / {g.get(j,'—')}"
            row=[g.get("reference","—"),g.get("entry","—"),pair("generated_calls","expected_calls"),
                 pair("geometry_finished","expected_units"),pair("valid_pose_positions","evaluated_pose_positions"),
                 g.get("weak_accepts","—"),pair("hidden_proposals","hidden_cells")]
            lines.append("| "+" | ".join(map(str,row))+" |")
    if r["heldout_units"]:
        lines.extend(["","| 留出核验单元 | 提交格 | 有面支持 | 空域反证 | 冲突 | 不可判 | 可核验真值格 | 框内召回 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for u in r["heldout_units"]:
            c=u["cells"]
            recall=u.get("restricted_hidden_recall",{})
            keys=("heldout_surface_only","heldout_free_only","heldout_surface_free_conflict","heldout_inconclusive")
            values=[u["unit"],u.get("submitted","—"),*(c.get(k,"—") for k in keys),recall.get("audited_gt_cells","—"),fmt(recall.get("recall"))]
            lines.append("| "+" | ".join(map(str,values))+" |")
    lines.extend(["","E1 各单位的已发布汇总保留在 RESULTS.json 的 e1 中。NUMERIC_INDEX.json 使用 JSON Pointer 标识数值及其来源。"
                  "大型逐帧或逐像素数组从原始文件读取，汇总仅列其长度。","","## 复现与中断恢复","",
                  "共享初始化使用 e2-surface-v2，原版自由预算另列。原版初值与 shared_native 指向同一曲面。"
                  "冻结规则、开发景高斯预算和读到的源文件摘要分别见 provenance 与 SOURCE_SHA256.json。",
                  "","评分依赖按组归档的输入指纹、带毫米单位的双向 DTU 距离和两个有效分母。"
                  "本汇总器仅使用 Python 标准库，在已冻结预测之后读取独立评分结果。"
                  "重新运行同一命令可纳入新完成的组。训练断点、提面与评分续跑以各阶段完成标记和作业日志为准。",
                  "",f"本次读取 {len(hashes)} 份 JSON。汇总校验异常 {len(r['source_errors'])} 项，待完成组中已有评分失败日志 {len(r['archived_failures'])} 项。"
                  "详情见本快照 ERRORS.json。各场景的配对差、等权宏平均及逐景剔除值在 RESULTS.json 的 e2.paired 中。"])
    return ("\n".join(lines)+"\n").encode("utf-8")


def unit_manifest(r,hashes):
    entries={}
    def add(label,row):
        files=[row.get("source"),row.get("freeze"),*row.get("corroborating_sources",[]),*row.get("artifact_receipts",[])]
        entries[label]=dict(status=row.get("status"),inputs={x:hashes[x]["sha256"] for x in files if x in hashes})
    for s,scene in r["e2"]["mesh"].items():
        for stage in STAGES:
            for g,row in scene[stage].items():
                add(f"mesh/scan{s}/{stage}/{g}",row)
            add(f"visible/scan{s}/{stage}",r["e2"]["visible"][s][stage])
        add(f"camera25/scan{s}",r["e2"]["camera25"][s])
    for name,row in r["e1"].items():
        add("e1/"+name,row)
    report=r["e1"].get("group_report",{})
    parent=report.get("source")
    root=report.get("summary",{})
    for section in ("units","controls"):
        for u in root.get(section,[]):
            if not isinstance(u,dict):
                continue
            identity="/".join(str(u.get(k,"-")) for k in ("reference","entry","motion","cameras","reader","seed"))
            entries[f"e1/{section}/{identity}"]=dict(status=u.get("status"),source=parent,
                group_report_sha256=hashes.get(parent,{}).get("sha256"),
                recorded_receipt=u.get("receipt"),recorded_receipt_sha256=u.get("receipt_sha256"),
                recorded_frame_sha256=u.get("frame_sha256"))
    return dict(files=hashes,units=entries)


def fsync_dir(path):
    if os.name=="posix":
        fd=os.open(path,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_sync(path,content):
    with path.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def lock_report(path):
    import fcntl
    lock=path.open("a+b")
    fcntl.flock(lock,fcntl.LOCK_EX)
    return lock


def publish(out,result,hashes):
    manifest=unit_manifest(result,hashes)
    version=digest(encode({"results":result,"sources":manifest}))[:24]
    snapshot=out/"snapshots"/version
    files={"RESULTS.json":encode({**result,"snapshot":version}),
           "SOURCE_SHA256.json":encode(manifest),
           "NUMERIC_INDEX.json":encode(dict(numbers(result))),
           "ERRORS.json":encode(dict(source_errors=result["source_errors"],archived_failures=result["archived_failures"])),
           "RESULTS.md":markdown(result,version,hashes)}
    out.mkdir(parents=True,exist_ok=True)
    snapshot.parent.mkdir(exist_ok=True)
    if not snapshot.exists():
        with TemporaryDirectory(dir=snapshot.parent,prefix=".building-") as tmp:
            stage=Path(tmp)/"artifacts"
            stage.mkdir()
            for name,data in files.items():
                write_sync(stage/name,data)
            fsync_dir(stage)
            stage.rename(snapshot)
            fsync_dir(snapshot.parent)
    # A single relative directory symlink publishes every file in the same generation.
    # Existing old snapshots and an interrupted run's current pointer stay readable.
    with TemporaryDirectory(dir=out,prefix=".publish-") as tmp:
        staging=Path(tmp)
        for name in files:
            alias=out/name
            target="current/"+name
            if alias.is_symlink():
                if os.readlink(alias)!=target:
                    raise ValueError(f"Unexpected report link: {alias}")
            elif alias.exists():
                raise ValueError(f"Refusing to replace an existing non-report file: {alias}")
            else:
                os.symlink(target,staging/name)
                os.replace(staging/name,alias)
        current=out/"current"
        if current.exists() and not current.is_symlink():
            raise ValueError(f"Unexpected non-link report directory: {current}")
        os.symlink("snapshots/"+version,staging/"current",target_is_directory=True)
        os.replace(staging/"current",current)
        fsync_dir(out)
    return version


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True,help="Job root, e.g. .../sparse-round2/job-911430")
    p.add_argument("--out",type=Path,default=Path("reports/round2"),help="Output inside --run (default reports/round2)")
    p.add_argument("--e1-json",action="append",default=[],help="Additional published E1 JSON, relative to --run; repeatable")
    args=p.parse_args()
    run=args.run.resolve(strict=True)
    if not run.is_dir() or not any((run/x).is_dir() for x in ("e2","metrics","e2-surface-v2")):
        p.error("Expected a second-round job root with an e2 or metrics directory")
    out=(run/args.out).resolve()
    if run not in out.parents:
        p.error("--out must be a child of the job root")
    if os.name!="posix":
        p.error("Atomic multi-file publication requires the job's POSIX filesystem")
    out.mkdir(parents=True,exist_ok=True)
    with lock_report(out/"report.lock"):
        result,hashes=build(run,args.e1_json)
        version=publish(out,result,hashes)
    print(json.dumps(dict(snapshot=version,report=str(out/"RESULTS.md"),data=str(out/"RESULTS.json"),
                          sources=len(hashes),source_errors=len(result["source_errors"])),ensure_ascii=False))


if __name__=="__main__":
    main()
