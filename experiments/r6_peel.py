"""Input-only conditional second pass. Freeze actual mesh outputs before evaluation."""
import json, hashlib, argparse
from pathlib import Path
import numpy as np
from . import r6_library as L
from . import real_anchor_surface as s
from . import r6_attribution as A
from .r4_a1_face_baselines import verify_geometry, select_area

OUT=L.R/'peel'
assert L.R in OUT.resolve().parents
def run(n,front):
    k=f'scan{n}'; d=OUT/front/k
    if (d/'record.json').exists():
        assert s.read(d/'record.json')['code']==s.sha(Path(__file__))
        return
    i=front=='I3'
    stage=L.R/'variants/I3'/k if i else L.R/'6A'/k
    original=L.R/'variants/I3'/k/'arms'/k if i else L.R/'controls'/k
    path,v,h=s.load_input(stage/'local/staging'/k/'derived-r3',n)
    seal=s.verify_seal(original,h)
    src=s.verified(original/'gaussian/mesh.ply',seal['arms']['gaussian']['mesh_sha256'])
    mesh,scene=s.mesh_scene(src,2)
    x=np.asarray(mesh.vertices); t=np.asarray(mesh.triangles); size=len(t)
    counts=np.zeros(size,np.int64); pos=counts.copy(); bad=np.zeros(size,bool)
    ids=[]; rays=[]; pre=[]
    for cid in s.VIEWS:
        cam=v[cid]
        _,_,_,protect,_=s.dense_votes(scene,cam,size,2)
        bad |= protect
        pos += A.same_identity(scene,cam,size)
        ray=s.raw_rays(cam,A.UV)
        z,idx,_=s.cast(scene,ray,2)
        counts+=np.bincount(idx[idx>=0],minlength=size)
        ids.append(idx);rays.append(ray);pre.append(z)
    av,tr,ap,_=s.triangulated_votes(scene,v,size,2)
    safe=~bad&~ap
    av2=np.isin(av,[3,5,6,7])
    double=(pos>=2)&safe
    anchored=(pos>=1)&(tr>=2)&av2&safe
    hybrid=anchored|double
    pool=np.flatnonzero((counts>0)&safe)
    order=pool[np.lexsort((pool,-counts[pool]))]
    tri=x[t[order]]
    area=np.zeros(size)
    area[order]=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    def to_mask(f):
        a=np.zeros(size,bool);a[f]=True;return a
    q=np.flatnonzero(counts>0)
    unrestricted=q[np.lexsort((q,-counts[q]))]
    equal=to_mask(order[:int(hybrid.sum())])
    equal_area=to_mask(select_area(order,area[order],area[hybrid].sum())) if hybrid.any() else equal
    raw=to_mask(unrestricted[:int(hybrid.sum())])
    # For each proposed deletion, require a surviving physical hit behind it for all
    # observed input rays affected by the complete proposed set.
    def backing(mask):
        mask=mask.copy()
        for ray,face in zip(rays,ids):
            pick=(face>=0)&mask[face.clip(0)]
            if not pick.any():continue
            packet=A.hits(scene,ray[pick])
            after=A.masked_depth(packet,mask,int(pick.sum()))
            mask[np.unique(face[pick][~np.isfinite(after)])]=False
        return mask
    back=backing(hybrid)
    variants={'dual':double,'fused':hybrid,'backed':back,'anchor':anchored,'count':equal,'area':equal_area,'raw_count':raw}
    result={};seen={}
    for name,mask in variants.items():
        chosen=np.flatnonzero(mask)
        idsha=hashlib.sha256(chosen.tobytes()).hexdigest()
        if idsha not in seen:
            if len(chosen):
                digest=s.write_arm(mesh,src,d/name,mask)
                dest=d/name/'mesh.ply'
                verify_geometry(dest,x,t,mask)
                obj,m=s.mesh_scene(dest,2)
                after=[s.cast(m,ray,2)[0] for ray in rays]
                del m,obj
            else:
                digest=s.sha(src);dest=src;after=pre
            holes=sum(int((np.isfinite(a)&~np.isfinite(b)).sum()) for a,b in zip(pre,after))
            changed=sum(int((np.isfinite(a)&((~np.isfinite(b))|(np.abs(b-a)>.00001))).sum())for a,b in zip(pre,after))
            seen[idsha]=dict(path=str(dest),sha=digest,removed=len(chosen),area_m2=float(area[mask].sum()),
                     new_input_miss=holes,changed=changed,ids=chosen.tolist(),pinned_rejections=int((~safe&mask).sum()))
        result[name]=seen[idsha]
    assert result['backed']['new_input_miss']==0
    s.put(d/'record.json',dict(code=s.sha(Path(__file__)),source=h,first_sha=s.sha(src),front=front,n=n,
          both=int((double&anchored).sum()),variants=result,scope='2nd pass; no test views or sensor truth'))
    print('PEEL',front,n,[(k,r['removed'],r['new_input_miss'],r['changed'])for k,r in result.items()],flush=True)

def index():
    out={}
    for n in L.N:
        key=f'scan{n}'; out[key]={}
        for front in ['I1','I3']:
            record=s.read(OUT/front/key/'record.json')
            assert record['code']==s.sha(Path(__file__))
            for name,v in record['variants'].items():
                out[key][front+'_peel_'+name]=str(s.verified(L.checked(Path(v['path'])),v['sha']))
    s.put(OUT/'extra.json',out)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--index',action='store_true')
    ap.add_argument('--scan',nargs='+',type=int,choices=L.N,default=L.N)
    a=ap.parse_args()
    if a.index:index()
    else:
        for n in a.scan:
            for front in ['I1','I3']:run(n,front)

