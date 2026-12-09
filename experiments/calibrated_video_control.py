"""Measure known DTU camera motion with the same target/pose readers used on video."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import cv2
import numpy as np

from e1 import policy,readout
from e1.io import load_npz, read_json, sha, write_json
from e1.prepare import _read,_resize,_roi,_calibration
from . import cami_interface as frontend, interface_geometry as geometry, real, verified_visibility
from .replay_geometry import READERS, event,surface_audit
from .dtu import REVISION


# Hugging Face LFS SHA256 and byte counts at the same revision as the training inputs.
# These calibrated views are excluded from feature construction and all training.
HELDOUT_FILES={
    "scan24/image/000023.png": (2893918,"3080e43a9dfb4aa529ee5abdb1408659c4ee482045097d76875f44d32c0e5951"),
    "scan24/image/000024.png": (2915916,"24843ac2015fda7da68279a9caa0549ae72612ca900d25e38be02be3a8b6bc0c"),
    "scan24/image/000026.png": (2401171,"7802405cac5e63e41eb1cfbea541411e959cdb825b20f2d261069498177f506c"),
    "scan24/image/000027.png": (2226978,"3af6f7707e79bacbff9aaa6b439097d7970caaca8cae96ec754fe6d09e40d0d6"),
    "scan37/image/000023.png": (2049287,"5d68ceb742dd05faa06fc844aeb6999f3ac69b680698f475eedab35c4aba8823"),
    "scan37/image/000024.png": (2024752,"d30dec27f6a2ba44bda2e0bb402c62b872df540041df9a75c2b6826fa6b9ad2a"),
    "scan37/image/000026.png": (2103658,"cff55f42bba636ab3a6ea0eada46a556f0446c5f3beeaed4c44f85698ae52115"),
    "scan37/image/000027.png": (2150835,"819cd932edd6fa8ab3d3a77c2e0358dcb99bc572449116602920757d49c34c98"),
    "scan40/image/000023.png": (2479089,"ac48863a1df414ccb5180dbca755a9670c8e41a8a3d5aa2056f7ecb6e622c39e"),
    "scan40/image/000024.png": (2458975,"f47e762bc7021a7da4c856b04019e5a5f108f6dbf08533d124826a6b414edee5"),
    "scan40/image/000026.png": (2524573,"56f9518b0d9aa5c023791df1b665f7e1b6d6a0c7b4423dde571e1a3cb6efb5fe"),
    "scan40/image/000027.png": (2405408,"205e7328e58fcbfd755a63af3342026224ae4edeb6ebc437609fbff922a3431c"),
    "scan106/image/000023.png": (2608338,"70d953e2c2dcbe9e13966e805f952a0a5ecb5b03868606d646dac0120addf9b5"),
    "scan106/image/000024.png": (2573335,"fd0cda5f88cd746e1f0316911e61dbfb4f6f8e3239d5586129ec946110d97e5b"),
    "scan106/image/000026.png": (2537149,"c7002f14b47dc15681a6743c6324cbd657a5edbe6d0e617051542aaf2514724a"),
    "scan106/image/000027.png": (2564844,"60b3bd3f8e51b521ec7208196b6f5b061f03f3cd5a12841c6270c325ad903e87"),
}


def heldout_input(args,i):
    rel=f"{args.reference}/image/{i:06d}.png"
    archive=(args.raw_scan or args.assets/"data"/args.reference)/"image"/f"{i:06d}.png"
    root=args.heldout_root or args.out/"heldout-inputs"
    path=root/rel
    if not path.is_file() and archive.is_file():
        path=archive
    if args.fetch_heldout and not path.is_file():
        if rel not in HELDOUT_FILES:
            raise ValueError("Download is only registered for cameras 23, 24, 26 and 27")
        size,expected=HELDOUT_FILES[rel]
        url=f"https://{args.fetch_heldout}/datasets/turandai/gaussian-surfels-dtu/resolve/{REVISION}/{rel}"
        path.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=path.parent,delete=False) as handle:
            temp=Path(handle.name)
        try:
            request=Request(url,headers={"User-Agent":"sparse-3dgs-calibrated-views"})
            with urlopen(request,timeout=60) as source,temp.open("wb") as dst:
                written=0
                while part:=source.read(1<<18):
                    written+=len(part)
                    if written>size:
                        raise ValueError(f"Unexpected response size for {rel}")
                    dst.write(part)
            if written!=size or sha(temp)!=expected:
                raise ValueError(f"Wrong bytes for {rel}")
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)
    if rel in HELDOUT_FILES:
        size,expected=HELDOUT_FILES[rel]
        if path.stat().st_size!=size or sha(path)!=expected:
            raise ValueError(f"Held-out image disagrees with pinned DTU data: {rel}")
    return path


def views(args,scene):
    requested=args.cameras
    if len(set(requested))!=len(requested) or 25 in requested:
        raise ValueError("Select unique side views; camera 25 is the reference")
    reused=[i for i in requested if i in (22,28)]
    if reused and any(i not in (22,28) for i in requested):
        raise ValueError("Evaluate input-side and held-out side views as separate groups")
    images=[]; poses=[]
    folder=args.raw_scan or args.assets/"data"/args.reference
    with np.load(folder/"cameras.npz",allow_pickle=False) as cc:
        K,ref,_,_=_calibration(dict(camera_id=25),cc)
        ref[:3,3]*=.001
        for i in requested:
            if i in (22,28):
                j=(25,22,28).index(i)
                image=scene["images"][j]
                # Verify known pose against original input camera archive below.
            else:
                path=heldout_input(args,i)
                data=_read(path,3)
                roi,_=_roi(dict(size=[1600,1200]),data.shape)
                image=_resize(data,roi)
            cam,E,_,_=_calibration(dict(camera_id=i),cc)
            E[:3,3]*=.001
            pose=E@np.linalg.inv(ref)
            _,transform=_roi(dict(size=[1600,1200]),(1200,1600))
            if not np.allclose(transform@cam,scene["K"][0],atol=.01,rtol=1e-6):
                raise ValueError("A side view has different intrinsics; requested fixed-K readout is inapplicable")
            if i in (22,28) and not np.allclose(pose,scene["w2c"][j],atol=1e-5):
                raise ValueError("Side view and input pose differ")
            images.append(image); poses.append(pose)
    return np.stack(images),np.stack(poses),("input_side_views_reused_in_anchor_construction" if reused else "held_out_rgb")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","out"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--cameras",nargs="+",type=int,required=True)
    p.add_argument("--heldout-root",type=Path,help="Separate cache under this run; keep input archives unchanged")
    p.add_argument("--fetch-heldout",choices=("hf-mirror.net","huggingface.co"),
                   help="Fetch missing registered RGB only and verify trusted LFS hashes")
    p.add_argument("--reference",choices=frontend.DEVELOPMENT_REFERENCES,default="scan24")
    p.add_argument("--readers",nargs="+",choices=READERS,default=READERS)
    p.add_argument("--seed",type=int,default=23)
    inputs=p.add_mutually_exclusive_group()
    inputs.add_argument("--features",type=Path);inputs.add_argument("--raw-scan",type=Path)
    for k in ("surface-depth","mast-repo","mast-weights"):
        p.add_argument("--"+k,type=Path)
    gt=p.add_mutually_exclusive_group()
    gt.add_argument("--truth",type=Path);gt.add_argument("--reference-pfm",type=Path)
    args=p.parse_args()
    cv2.setNumThreads(1)
    scene,init,source=frontend.reference(args)
    protocol=geometry.real_surface(args,scene,init,source)
    frames,poses,source_type=views(args,scene)
    tag="-".join(map(str,args.cameras))
    base=args.out/"calibrated"/f"{args.reference}-{tag}"
    base.mkdir(exist_ok=True,parents=True)
    manifest=dict(camera_ids=args.cameras,reference=25,source=source,source_type=source_type,
        frames=geometry.digest(frames),poses=geometry.digest(poses),protocol=protocol,
        source_hashes={p.name:sha(p) for p in [Path(__file__),Path(geometry.__file__),Path(readout.__file__),
                                         Path(policy.__file__),Path(verified_visibility.__file__)]})
    if (base/"manifest.json").exists() and read_json(base/"manifest.json")!=manifest:
        raise ValueError("Different control, choose new result directory")
    write_json(base/"manifest.json",manifest)
    u,v=np.rint(init["anchor_uv"]).astype(int).T
    bg=~scene["weak"][v,u]
    model_state=[]
    for reader in ("known",*dict.fromkeys(args.readers)):
        folder=base/reader;folder.mkdir(exist_ok=True)
        receipt=folder/"frozen.json"
        try:
            if not receipt.is_file():
                event(folder,"start")
                if reader=="known":
                    estimates=poses;checks=[dict(reason="ok",held_p90_px=0.,source="calibration") for _ in frames]
                else:
                    estimates,checks,tracked=geometry.pose_for(args,reader,scene,init,frames,model_state)
                    real.save(folder/"anchor_tracks.npz",**tracked)
                read=readout.read_video(scene["images"][0],frames,scene["K"][0],init["anchor_xyz"][bg],
                    init["anchor_uv"][bg],policy.target_features(scene),scene["hidden_box"],
                    reference_depth=init["depth"],verified_camera=(estimates,checks),trace_tracks=True)
                diag=read.pop("diagnostics"); layer={}
                pred,actions=policy.update(scene,init,read,hidden_diagnostics=layer)
                row=dict(reader=reader,cameras=args.cameras,source_type=source_type,
                    required_usable_side_frames=3,feasible_frame_count=len(frames)>=3,
                    direction=geometry.direction(estimates,poses),weak_points=len(read["weak_xyz"]),
                    hidden_proposals=len(read["hidden_xyz"]),hidden_cells=len(pred["hidden_xyz"]),
                    protected=surface_audit(scene,init,pred),actions=actions)
                real.save(folder/"tracks.npz",**read)
                real.save(folder/"prediction.npz",**pred)
                write_json(folder/"diagnostics.json",dict(read=diag,layer=layer))
                write_json(folder/"geometry.json",row)
                files=["geometry.json","tracks.npz","prediction.npz","diagnostics.json"]
                if reader!="known":
                    files.append("anchor_tracks.npz")
                write_json(receipt,dict(manifest=sha(base/"manifest.json"),outputs={k:sha(folder/k) for k in files}))
                event(folder,"prediction_frozen")
            saved=read_json(receipt)
            if saved["manifest"]!=sha(base/"manifest.json") or any(sha(folder/k)!=v for k,v in saved["outputs"].items()):
                raise ValueError("Control output corruption")
            row=read_json(folder/"geometry.json")
            truth,held=verified_visibility.depth_views(args,scene)
            scores=verified_visibility.score(scene,init,load_npz(folder/"prediction.npz"),truth,held)
            import hashlib
            sid=hashlib.sha256(str(scores).encode()).hexdigest()[:16]
            write_json(folder/f"scores-{sid}.json",dict(scores=scores,frozen=sha(receipt)))
            print(reader,source_type,row["direction"]["valid"],row["direction"]["median_signed_response_ratio"],
                  row["weak_points"],row["hidden_cells"],flush=True)
        except Exception as exc:
            event(folder,"failure",error=repr(exc))
            raise


if __name__=="__main__":
    main()
