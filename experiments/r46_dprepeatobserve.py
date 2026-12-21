"""Observe a nonfinite saved model without changing it. Continue the author's remaining command exactly."""
from pathlib import Path
import json,os,re,sys,hashlib
import numpy as np
from plyfile import PlyData
import r46_dpauthor as q
def restore_receipt(n,t,h,g):
    cmd=q.begin(n,t,g,h)
    r,s,m,y,d=q.paths(n,t)
    assert q.sha(Path(q.__file__))=="397dba8633c3f195a4d0c2cec5387d55730c26bbace6e9677cc762d4047ee0ca"
    assert h=="e9cf28c3aa36dd1f4ca7c557e3d3b2691f9a18eb6ad51e5e5586616071c87b60"
    assert not (d/"trained.json").exists() and not (d/"mesh.log").exists()
    assert (m/"input.ply").read_bytes()==(s/"mast3r/points.ply").read_bytes()
    stat=json.loads((d/"train.status.json").read_bytes())
    assert stat["cmd"]==cmd["train"] and stat["returncode"]==0 and stat["log"]==q.sha(d/"train.log")
    data=(d/"train.log").read_text(errors="replace")
    assert "Training complete." in data and "[ITER 10000] Saving Gaussians" in data
    f=m/"point_cloud/iteration_10000/point_cloud.ply"
    assert f.resolve(strict=True)==f
    p=PlyData.read(str(f))["vertex"].data
    h0=q.sha(f)
    assert len(p)>0 and {"x","y","z"}<=set(p.dtype.names)
    bad={k:int((~np.isfinite(p[k])).sum()) for k in p.dtype.names}
    bm=~np.isfinite(np.column_stack([p[k] for k in p.dtype.names])).all(axis=1)
    n0=int(bm.sum())
    assert 0<n0<=len(p)
    cameras=json.loads((m/"cameras.json").read_bytes());assert len(cameras)==3
    logs=re.findall(r"(?i)(?:Loss|depth_prop|gt_normal|depth_smooth)=[+-]?(?:nan|inf)",data)
    cloud=dict(sha=h0,bytes=f.stat().st_size,vertices=len(p),fields=list(p.dtype.names))
    audit=dict(scan=n,plan=h,model=h0,nonfinite_rows=n0,per_field=bad,finite=int((~bm).sum()),
            runner=q.sha(Path(__file__)),policy="Preserve the original checkpoint including all invalid rows. Run unmodified upstream extraction. Report separately.",selected_log_faults=len(logs))
    q.write(d/"nonfinite.json",audit)
    entry=dict(scan=n,plan=h,initial=q.sha(m/"input.ply"),count=q.CLOUD[q.SIX.index(n)],point=cloud,cameras=cameras,
            numeric=len(logs)+n0,first=logs[:5],nonfinite_rows=n0,anomaly=q.sha(d/"nonfinite.json"),
            status=q.sha(d/"train.status.json"),cfg=q.sha(m/"cfg_args"))
    q.write(d/"trained.json",entry)
    print("UNMODIFIED_ANOMALY",n,n0,len(p),h0,flush=True)
    assert q.sha(f)==h0
    q.extract(n,t,g,h,cmd)
    assert q.sha(f)==h0
if __name__=="__main__":
    n=int(sys.argv[1]);g=str(q.SIX.index(n)%2)
    assert n in (55,63)
    restore_receipt(n,"native2",sys.argv[2],g)
