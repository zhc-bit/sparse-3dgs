"""R9D. Verify clipped rear hypotheses by materializing and casting them.
No GT. The original foreground block is immutable. All distances in mm except XYZ in m.
"""
from pathlib import Path
import argparse,time
import numpy as np
import torch
from . import real_anchor_surface as io
from .r7_mesh import NS,IDS,folder,write_mesh,merge
from .r8_recheck import tri,cast
from .r9_direct import parent9,readmap
from .r9_connect import prior9,compact,fine_grid,measure_area
from .r9_back import project

@torch.no_grad()
def support(vs,x,neighborhood=False):
    # Margin of the point behind the farthest valid depth of the enclosing pixel cell.
    cams=[tuple(torch.as_tensor(v[key],device='cuda',dtype=torch.float64) for key in
                ('K','w2c','direct','g','median5')) for v in vs]
    margins=[];backs=[];counts=[]
    for a in range(0,len(x),350000):
        X=torch.as_tensor(x[a:a+350000],device='cuda',dtype=torch.float64)
        M=torch.full((len(X),),torch.inf,device='cuda',dtype=torch.float64)
        B=torch.zeros(len(X),dtype=torch.int16,device='cuda')
        C=torch.zeros_like(B)
        for K,E,z,g,h in cams:
            p=X@E[:3,:3].T+E[:3,3];uv=p@K.T;u=uv[:,:2]/uv[:,2:].clamp_min(1.e-7)
            v=p[:,2]
            cell=u.round().long()
            valid=(cell>=0).all(1)&(cell<512).all(1)&(v>.01)
            i,j=cell.clamp(0,511).T
            G=g[j,i];H=h[j,i]
            B+=(valid&(((G>0)&((v-G).abs()<=.005))|((H>0)&((v-H).abs()<=.005)))).short()
            if neighborhood:
                l,m=u.floor().long().T
                l1=(l+1).clamp(0,511);m1=(m+1).clamp(0,511)
                l=l.clamp(0,511);m=m.clamp(0,511)
                W=torch.maximum(torch.maximum(z[m,l],z[m,l1]),torch.maximum(z[m1,l],z[m1,l1]))
            else:W=z[j,i]
            V=valid&(W>0);C+=V.short()
            M=torch.where(V,torch.minimum(M,v-W),M)
        margins.append(M.cpu().numpy()*1000.)
        backs.append(B.cpu().numpy());counts.append(C.cpu().numpy())
    return [np.concatenate(t) for t in (margins,backs,counts)]

def filled(vs):
    parts=[]
    for v in vs:
        x,f=fine_grid(v,v['direct'],.020)
        E=v['w2c']
        z=x@E[2,:3]+E[2,3]
        gap=np.ptp(z[f],axis=1)
        parts.append(compact(x,f[gap>.0060001]))
    return merge(parts)

def repair(d,name,base,rays,T,x,f,allow):
    P,Q,zp=base
    keep=allow.copy();trace=[];removed=[]
    for i in range(5):
        iq=np.flatnonzero(keep)
        if not len(iq):raise RuntimeError('empty extra block')
        block=compact(x,f[iq])
        # Each iteration overwrites only its own unsealed trial. Preserve all edit masks.
        out=write_mesh(d/(name+'.ply'),[(P,Q),block])
        m,s=tri(out);z,face=cast(s,rays)
        assert np.array_equal(np.asarray(m.triangles)[:len(Q)],Q)
        assert np.array_equal(np.asarray(m.vertices)[:len(P)],P)
        del m,s
        def early(limit):
            return (T>0)&(z<T-limit)&(~np.isfinite(zp)|(zp>=T-limit))
        good=(T>0)&(np.abs(zp-T)<=5)
        wrong=good&(~np.isfinite(z)|(np.abs(z-T)>5))
        err=early(5)|early(20)|wrong
        rear=face>=len(Q)
        dead=np.unique(iq[face[err&rear]-len(Q)])
        trace.append(dict(count=len(iq),remove=len(dead),over5=int(early(5).sum()),over20=int(early(20).sum()),
                     wrong=int(wrong.sum()),at_front=int((err&~rear).sum()),at_rear=int((err&rear).sum()),
                     lost=int((np.isfinite(zp)&~np.isfinite(z)).sum()),added=int((~np.isfinite(zp)&np.isfinite(z)).sum())))
        if not len(dead) or i==4:break
        keep[dead]=False;removed.append(dead)
    io.npz_atomic(d/(name+'.npz'),allow=allow,keep=keep,idx=np.flatnonzero(err),face=face[err],z=z[err],
        prev=zp[err],target=T[err],**{f'drop{j}':v for j,v in enumerate(removed)})
    print(name,len(trace),int(allow.sum()),len(iq),trace[0]['at_rear'],trace[-1]['at_rear'],trace[-1]['at_front'],
          trace[-1]['over20'],trace[-1]['wrong'],flush=True)
    return out,dict(trace=trace,masks=io.sha(d/(name+'.npz')),area=measure_area([block]))

def run(n):
    t=time.monotonic();r=folder('R9');k=f'scan{n}';d=r/'9D'/k;d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    bank=parent9(n);bank.update(prior9(n,['direct','nearest']))
    bank.update(prior9(n,['close','bridge20'],'9B1'));bank.update(prior9(n,['center','corners'],'9C'))
    src=r/'9C'/k;rec=io.read(src/'sealed.json')
    assert rec['bank']['ov_union']==bank['ov_union']
    V=[readmap(n,i) for i in IDS]
    uv=np.indices((512,512))[::-1].reshape(2,-1).T
    rays=np.concatenate([io.raw_rays(v,uv) for v in V])
    T=np.concatenate([v['direct'].ravel()*1000. for v in V])
    m,s=tri(bank['ov_union']);del s
    X=np.asarray(m.vertices);F=np.asarray(m.triangles)
    with np.load(io.verified(src/'audit.npz',rec['mask'])) as q:
        center=q['seen']&(q['center']>5.);exclude=q['forbidden']
        corners=q['seen']&(q['margin']>5.)
    print('mask_check',n,int(center.sum())-rec['stats']['center']['faces'],int(corners.sum())-rec['stats']['corners']['faces'])
    cmask=center&~exclude
    sel=np.flatnonzero(cmask)
    mmax,_,num=support(V,X,True)
    robust=cmask&(mmax[F].min(1)>5.)&(num[F].min(1)>0)
    _,seen,_=support(V,X[F[sel]].mean(1))
    co=np.zeros(len(F),bool);co[sel[seen>0]]=True
    def origin(label):
        mesh,s=tri(bank[label]);z,_=cast(s,rays)
        return np.asarray(mesh.vertices).copy(),np.asarray(mesh.triangles).copy(),z
    D=origin('direct');G=origin('close');stats={}
    for label,B,take in [('recast',D,cmask),('cone',D,robust),('cohere',D,co),('blend',G,cmask)]:
        bank[label],stats[label]=repair(d,label,B,rays,T,X,F,take)
    x,f=filled(V)
    pr=project(V,x[f].mean(1))
    allow=(pr['seen']>0)&(pr['margin']>=-5.)
    bank['donly'],stats['donly']=repair(d,'donly',D,rays,T,x,f,allow)
    io.put(d/'sealed.json',dict(scan=n,bank=bank,stats=stats,code=io.sha(Path(__file__)),input=io.sha(src/'sealed.json'),
          parent=io.sha(r/'6F9C/frozen.json'),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),
          device=torch.cuda.get_device_name()))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['build']);a.add_argument('--scan',type=int,required=True,choices=NS)
    run(a.parse_args().scan)

