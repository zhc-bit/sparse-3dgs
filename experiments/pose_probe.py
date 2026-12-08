"""Audit cached clips with independent frame matches. Never use camera commands to fit."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from e1.io import read_json, load_npz, sha, write_json
from e1 import readout
from .real import save
from .twins import pose_stats


def anchors(data, init):
    u, v = np.rint(init["anchor_uv"]).astype(int).T
    bg = ~data["weak"][v, u]
    uv, xyz = init["anchor_uv"][bg], init["anchor_xyz"][bg]
    unique = np.unique(np.rint(uv).astype(int),axis=0,return_index=True)[1]
    idx = np.random.default_rng(23).permutation(np.sort(unique))[:384]
    return uv[idx], xyz[idx], np.arange(len(idx)) % 3 == 0


def nearest(x, y):
    import torch
    # Descriptor search in chunks avoids a 384 x 512 x 512 temporary matrix.
    return torch.cat([(part @ y.T).argmax(1) for part in x.split(32)])


def matches(ref, target, uv, model):
    import torch
    from dust3r.inference import inference
    import torch.nn.functional as F
    images = torch.from_numpy(np.stack((ref,target))).permute(0,3,1,2).float()
    images = F.interpolate(images,size=(512,512),mode="bicubic",align_corners=False,antialias=True)
    images = images.clamp(0,255)/127.5-1
    pair = tuple(dict(img=images[i:i+1],true_shape=np.array([[512,512]],np.int32),
                      idx=i,instance=str(i)) for i in range(2))
    result = inference([pair],model,"cuda",batch_size=1,verbose=False)
    a,b = [result[f"pred{i}"]["desc"].squeeze(0).detach().float().flatten(0,1) for i in (1,2)]
    if a.shape[0] != 512**2 or b.shape != a.shape:
        raise ValueError("Unexpected descriptor layout")
    xy = torch.as_tensor(uv*2+.5, device=a.device).round().long().clamp(0,511)
    q = nearest(a[xy[:,1]*512+xy[:,0]],b)
    p = nearest(b[q],a)
    def coords(v):
        return (np.stack([v%512,v//512],axis=1)+.5)/2-.5
    back, goal = coords(p.cpu().numpy()),coords(q.cpu().numpy())
    ok = (np.linalg.norm(back-uv,axis=1)<1.5) & readout._inside(goal,ref.shape)
    # Treat many-to-one collisions as ambiguous.
    _, index, counts = np.unique(goal,axis=0,return_inverse=True,return_counts=True)
    ok &= counts[index.reshape(-1)]==1
    goal[~ok]=np.nan
    return goal


def check(K, xyz, q, held):
    cv2.setRNGSeed(23)
    return readout._camera(K,xyz,q,held,(256,256))


def load_frames(path):
    g = read_json(path / "generation.json")
    frames = []
    for j in range(16):
        with Image.open(path / f"frames/{j:03d}.png") as im:
            frames.append(np.asarray(im.convert("RGB")))
    raw = np.stack(frames)
    if g["status"]!="complete" or hashlib.sha256(raw.tobytes()).hexdigest()!=g["frames_sha256"]:
        raise ValueError("Invalid frame provenance")
    return raw,g["frames_sha256"]


def measure(ref, frames, K, uv, xyz, held, model):
    a = cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY)
    rows = []
    poses = {k:np.full((len(frames),4,4),np.nan) for k in ["direct","learned"]}
    tracks = []
    for j,im in enumerate(frames):
        b = cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        direct = readout._tracks([a,b],0,uv)[1]
        learned = matches(ref,im,uv,model)
        tracks.append(learned)
        row = dict(frame=j, mad=float(np.mean(np.abs(a.astype(float)-b))),
                   corr=float(np.corrcoef(a.ravel(),b.ravel())[0,1]) if a.std() and b.std() else None)
        for kind,q in (("direct",direct),("learned",learned)):
            pose, info = check(K,xyz,q,held)
            row[kind] = info
            if pose is not None:
                poses[kind][j] = pose
        rows.append(row)
    return rows,dict(**poses, learned_tracks=np.stack(tracks))


def slot(root,batch,slot,out,model):
    src = root / f"cases/c{slot}/input/scene.npz"
    run = batch / f"slot-{slot}"
    state = read_json(run / "run.json")
    if (state["status"]!="complete" or state["config"]["input_sha256"] != sha(src)
            or state["initial_sha256"] != sha(run/"initial.npz")):
        raise ValueError("Input or slot mismatch")
    scene,init = load_npz(src),load_npz(run/"initial.npz")
    uv, xyz, held = anchors(scene,init)
    ref, K = scene["images"][0],scene["K"][0]
    # Positive control on known input views. Their camera matrices are not used for fitting.
    if not np.allclose(scene["K"],K):
        raise ValueError("This probe requires shared intrinsics")
    ctrl,arr = measure(ref,scene["images"][1:],K,uv,xyz,held,model)
    save(out/f"slot{slot}-control.npz",**arr)
    write_json(out/f"slot{slot}-control.json",ctrl)
    print("control",slot,[c["learned"]["reason"] for c in ctrl],flush=True)
    for policy in ("fixed","active"):
        path = run/state["policies"][policy]["directory"]
        frames,digest = load_frames(path/"clip")
        rows,arr = measure(ref,frames,K,uv,xyz,held,model)
        dst = out/f"slot{slot}-{policy}.npz"
        save(dst,**arr)
        # Requested poses are read for diagnostic evaluation only, after pose fitting.
        command = np.asarray(read_json(path/"command.json")["w2c"])
        stats = {k:pose_stats(arr[k],command,[r[k] for r in rows]) for k in ("direct","learned")}
        stats["chain"] = read_json(path/"readout.json")["valid_poses"]
        record = dict(stats=stats,frames=rows,digest=digest,raw=sha(dst),script=sha(__file__))
        write_json(dst.with_suffix(".json"),record)
        print(slot,policy,stats,flush=True)


def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--batch",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--slots",type=int,nargs="+",choices=range(4),required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    sys.path.insert(0,str(a.root/"external/mast3r"))
    from mast3r.model import AsymmetricMASt3R
    weights=a.root/"models/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
    if sha(weights)!="e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2":
        raise ValueError("Unverified weights")
    with torch.no_grad():
        net=AsymmetricMASt3R.from_pretrained(str(weights)).to("cuda").eval()
        for i in a.slots:
            slot(a.root,a.batch,i,a.out,net)


if __name__=="__main__":
    main()
