"""10C1. Register proposed outer strips against an immutable square center.
No scene parameters, evaluation rays or measured depth are read during the build.
"""
from pathlib import Path
import numpy as np
import torch
import argparse,time
from scipy.ndimage import maximum_filter,minimum_filter,median_filter
from . import real_anchor_surface as io
from .r7_mesh import NS,IDS,folder,scoped,merge,write_mesh
from .r8_recheck import tri,cast
from .r9_connect import compact,measure_area
from .r10_mesh import pinned,central,extra,parent10

def prior10(n,stage,names):
    m=io.read(folder('R10')/('6F'+stage)/'frozen.json')[f'scan{n}']
    for key in names:io.verified(scoped(m[key]['path']),m[key]['sha'])
    return {key:m[key] for key in names}

def bias(u,w):
    v=central(w)
    np.testing.assert_allclose(u['K'],v['K'],atol=2.e-4,rtol=1.e-6)
    assert np.array_equal(u['rgb'],v['rgb'])
    def selected(a):
        z=a['z'];c=a['c']
        return (z>0)&np.isfinite(z)&(c>=np.quantile(c,.5))&((maximum_filter(z,3)-minimum_filter(z,3))<.01)
    ok=selected(u)&selected(v)
    assert int(ok.sum())>200
    z=u['z'].astype('f8');t=v['z'].astype('f8')
    r=np.log(z.clip(1.e-6)/t.clip(1.e-6))
    one=float(np.median(r[ok]))
    near=[]
    for sl in [slice(0,42),slice(-42,None)]:
        vals=r[:,sl][ok[:,sl]]
        near.append(float(np.median(vals)) if len(vals)>=200 else one)
    return r[ok],(z[ok],t[ok]),np.array(near)

@torch.no_grad()
def projections(X,crop):
    views=[tuple(torch.as_tensor(v[k],dtype=torch.float64,device='cuda') for k in ('K','w2c','z')) for v in crop]
    out=[];seen=[]
    for a in range(0,len(X),240000):
        x=torch.as_tensor(X[a:a+240000],dtype=torch.float64,device='cuda')
        margin=torch.full_like(x[:,0],torch.inf);count=torch.zeros(len(x),dtype=torch.int16,device='cuda')
        for K,E,z in views:
            p=x@E[:3,:3].T+E[:3,3]
            uv=p@K.T
            ij=(uv[:,:2]/uv[:,2:].clamp_min(1.e-6)).round().long()
            inside=(p[:,2]>.01)&(ij>=0).all(1)&(ij<z.shape[0]).all(1)
            i,j=ij.clamp(0,z.shape[0]-1).T
            y=z[j,i];ok=inside&(y>0)&torch.isfinite(y)
            count+=ok.short()
            margin=torch.where(ok,torch.minimum(margin,p[:,2]-y),margin)
        out.append(margin.cpu().numpy()*1000.);seen.append(count.cpu().numpy())
    return np.concatenate(out),np.concatenate(seen)

def adjust(parts,wide,scale):
    out=[]
    for j,((x,f),v) in enumerate(zip(parts,wide)):
        E=v['w2c'];O=-(E[:3,3]@E[:3,:3])
        if np.ndim(scale[j]):
            p=((x-O)@E[:3,:3].T)@v['K'].T
            s=scale[j][(p[:,0]/p[:,2]>336).astype(int),None]
        else:s=scale[j]
        out.append((O+(x-O)*s,f))
    return merge(out)
def origin(n,bank,crop):
    uv=np.indices((504,504))[::-1].reshape(2,-1).T
    R=np.concatenate([io.raw_rays(v,uv) for v in crop])
    T=np.concatenate([v['z'].ravel()*1000. for v in crop])
    m,s=tri(bank['native504'])
    D=np.asarray(m.vertices).copy(),np.asarray(m.triangles).copy()
    z,f=cast(s,R)
    return D,R,T,z

def run(n):
    t=time.monotonic();key=f'scan{n}';d=folder('R10')/'10C1'/key
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    data,front=pinned(n);src=data['native504'];wide=data['wide']
    bank=parent10(n);bank.update(prior10(n,'10A',['wide','ring','wide_mid','low']))
    D,R,T,zp=origin(n,bank,src)
    ratios,zt,two=zip(*(bias(a,b) for a,b in zip(src,wide)))
    glob=np.exp(np.median(np.concatenate(ratios)))
    per=np.exp(np.array([np.median(r) for r in ratios]))
    edge=np.exp(np.array(two))
    z,b=np.hstack(zt);med=np.median(np.abs(z-b))*1000.;after=np.median(np.abs(z-b*glob))*1000.
    print('ALIGN',n,round(glob,7),*np.round(per,6),round(med,4),round(after,4),flush=True)
    reg=dict(common=glob,per=per.tolist(),edges=edge.tolist(),pixels=[len(r) for r in ratios],med_mm=med,after_mm=after)
    parts=[extra(v) for v in wide]
    stats={};masks={}
    for mode,scale in [('base',np.ones(3)),('ratio',np.repeat(glob,3)),('bycam',per),('seam',edge)]:
        X,F=adjust(parts,wide,scale)
        c,seen=projections(X[F].mean(1),src)
        vert,obs=projections(X,src)
        masks[mode+'_center']=c.astype('f4');masks[mode+'_margin']=vert[F].min(1).astype('f4')
        allfaces=np.ones(len(F),bool)
        options={}
        if mode!='base':options[mode]=allfaces
        if mode in ['base','ratio']:
            options[mode+'_clip']=c>=-5.
            options[mode+'_back']=vert[F].min(1)>=5.
        if mode=='base':
            options['exterior']=(obs[F].max(1)==0)&(seen==0)
        if mode=='seam':options['seam_clip']=c>=-5.
        for label,sel in options.items():
            masks[label]=sel
            if not sel.any():raise ValueError(label)
            block=compact(X,F[sel]);total=measure_area([block])
            bank[label]=write_mesh(d/(label+'.ply'),[D,block])
            m,s=tri(bank[label]);znew,face=cast(s,R)
            assert np.array_equal(np.asarray(m.vertices)[:len(D[0])],D[0])
            err=(T>0)&(np.abs(zp-T)<=5)&(~np.isfinite(znew)|(np.abs(znew-T)>5))
            early=(T>0)&(znew<T-20.)&(~np.isfinite(zp)|(zp>=T-20.))
            total.update(agree_loss=int(err.sum()),over20=int(early.sum()),
                from_new=int((err&(face>=len(D[1]))).sum()),over20_new=int((early&(face>=len(D[1]))).sum()))
            stats[label]=total;del m,s
            print(label,total['faces'],total['agree_loss'],total['from_new'],total['over20'],total['over20_new'],flush=True)
    io.npz_atomic(d/'masks.npz',**masks)
    io.put(d/'sealed.json',dict(scan=n,bank=bank,stats=stats,bias=reg,code=io.sha(Path(__file__)),front=front,
          mask=io.sha(d/'masks.npz'),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['build']);p.add_argument('--scan',choices=NS,type=int,required=True)
    run(p.parse_args().scan)

