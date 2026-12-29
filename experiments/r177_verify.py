"""R177D. Explicit SH3 and ordered contribution checks on a frozen field.

Use only source poses plus an off-axis translation defined by source centres.
This audit runs after the compact field has been saved and reloaded.
"""
import torch
import numpy as np
if __package__:
    from . import r177_appearance as A
else:
    import r177_appearance as A
S = A.S
need = S.need


def primal(xyz, eyes, v, b, c, chunk=8192):
    """Recover explicit coefficients independently of all stored angular offsets."""
    n = len(xyz)
    dc = c.new_empty((n,3),dtype=torch.float64)
    coef = c.new_empty((n,15,3),dtype=torch.float64)
    for i in range(0,n,chunk):
        r = slice(i,i+chunk)
        d = eyes[None].double()-xyz[r,None].double()
        a, p, _ = S.explicit(d,v[r],b[r],c[r])
        dc[r],coef[r] = a,p
    need(torch.isfinite(dc).all() and torch.isfinite(coef).all(), "invalid dense SH3")
    return dc,coef


def queries(w):
    for i,(K,E) in enumerate(zip(w["K"],w["E"])):
        yield f"source-{i}",K,E
    E = w["E"][1].astype(np.float64).copy()
    eye = A.pose_center(E).astype(np.float64)
    eye += .23*(A.pose_center(w["E"][2])-A.pose_center(w["E"][0]))
    E[:3,3] = -E[:3,:3]@eye
    yield "translated",w["K"][1],E


def direction_colors(eye,xyz,dc,coef):
    unit = S.unit(torch.as_tensor(eye,device=xyz.device).double()[None] - xyz.double())
    return (dc+(S.design(unit,3)[:,:,None]*coef).sum(1)).float()


def rows(C,lib,cam,model,col):
    # Use the original row builder. Its output contains the ordered IDs and
    # weights after per-pixel rejection, including the transmittance cutoff.
    op = C.A.D.light.query(cam,model)
    q = dict(cam=cam,op=op,y=col.new_empty((504,672,3)))
    return C.A.D.Rows.Rows(lib,q,col.clamp(0,1).contiguous())


@torch.no_grad()
def audit(C,w,geo,reader,eyes,v,b,c):
    need(len(w["K"])==len(eyes)==3 and len(c)==1016064,"development trio")
    D = C.A.D
    X = geo["xyz"]
    dc,coef = primal(X,eyes,v,b,c)
    model = dict(kind="two",base=(X,geo["quat"],geo["scale"],c,geo["axis"][:,:1]),
                 a=geo["axis"].T.contiguous(),reference=geo["reference"])
    lib = D.Rows.load()
    results = []
    for key,K,E in queries(w):
        eye = A.pose_center(E)
        col = reader.color(eye)
        dense = direction_colors(eye,X,dc,coef)
        gap = float((col-dense).abs().amax())
        u = A.render(C,geo,col,K,E,504,672)
        y = A.render(C,geo,dense,K,E,504,672)
        cam = C.k.calibration(K,E,504,672)
        p,q = rows(C,lib,cam,model,col), rows(C,lib,cam,model,dense)
        need(torch.equal(p.ptr,q.ptr) and torch.equal(p.pairs,q.pairs) and p.nnz==q.nnz>0,
             "contributor order or weights changed")
        need(torch.equal(u["alpha"],y["alpha"]) and torch.equal(u["z"],y["z"])
             and torch.equal(u["alpha"],p.alpha) and torch.equal(u["rgb"],p.original)
             and torch.equal(y["rgb"],q.original),"depth, transmittance or operator")
        err = float((u["rgb"]-y["rgb"]).abs().amax())
        need(gap<=1e-5 and err<=1e-5 and all(torch.isfinite(x).all() for x in u.values()),
             (key,gap,err))
        results.append(dict(view=key,points=len(c),camera_center=eye.tolist(),pairs=p.nnz,
                            contributors_equal=True,depth_equal=True,alpha_equal=True,
                            color_max=gap,rgb_max=err,depth=D.A.hash_tensor(u["z"]),
                            alpha=D.A.hash_tensor(u["alpha"])))
        del p,q,u,y
    return dict(views=results,max_rgb=max(r["rgb_max"] for r in results),
                max_color=max(r["color_max"] for r in results),threshold=1e-5)
