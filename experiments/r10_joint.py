"""10C2. Same central chart for all controls; full-frame measurements and local
continuation are two independent experimental factors. Use only input predictions.
"""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from . import real_anchor_surface as io
from .r7_mesh import folder,NS,IDS,write_mesh,merge
from .r8_recheck import tri,cast
from .r9_direct import readmap
from .r9_connect import compact,measure_area
from .r10_mesh import pinned,parent10
from .r10_ring import prior10,projections
from .r10_edge import parent_block

def post(ref,parent):
    # Appended submesh strictly follows the unchanged parent vertices and faces.
    m,s=tri(ref);del s
    x=np.asarray(m.vertices);f=np.asarray(m.triangles)
    i,j=parent['vertices'],parent['faces']
    assert f[:j].max()<i and f[j:].min()>=i
    return x[i:].copy(),f[j:]-i
@torch.no_grad()
def outside(points,vset,scales):
    dev='cuda'
    def t(x):return torch.as_tensor(x,dtype=torch.float64,device=dev)
    X=t(points);near=torch.full_like(X[:,0],torch.inf)
    count=torch.zeros(len(X),dtype=torch.int16,device=dev)
    for v,r in zip(vset,scales):
        E=t(v['w2c']);K=t(v['K']);z=t(v['z']);h,w=z.shape
        p=X@E[:3,:3].T+E[:3,3];q=p@K.T
        ij=(q[:,:2]/q[:,2:].clamp_min(1.e-7)).round().long()
        i,j=ij.T
        ok=(i>=0)&(i<w)&(j>=0)&(j<h)&(p[:,2]>.01)&((i<w//8)|(i>=w-w//8))
        val=z[j.clamp(0,h-1),i.clamp(0,w-1)]*t(r)[(i>=w//2).long()]
        ok=ok&(val>0)&torch.isfinite(val)
        count+=ok.short()
        near=torch.where(ok,torch.minimum(near,p[:,2]-val),near)
    return near.cpu().numpy()*1000.,count.cpu().numpy()

def run(n):
    d=folder('R10')/'10C2'/f'scan{n}';d.mkdir(exist_ok=True,parents=True);t0=time.monotonic()
    if (d/'sealed.json').exists():raise FileExistsError(d)
    b=parent10(n)
    b.update(prior10(n,'10A',['wide','ring','union']))
    b.update(prior10(n,'10C1',['seam','seam_clip']))
    b.update(prior10(n,'10B',['flat','chosen','combined']))
    b.update(prior10(n,'10B2',['allcombined','cvwidth','cvcombined']))
    data,h=pinned(n)
    wide=data['wide']
    reg=io.read(folder('R10')/'10C1'/f'scan{n}'/'sealed.json')
    assert reg['bank']['seam']==b['seam'] and h==reg['front']
    scales=reg['bias']['edges']
    V=[readmap(n,cid) for cid in IDS]
    for v in V:v['z']=v['direct']
    P,Q,S=parent_block(b['direct'])
    uv=np.indices((512,512))[::-1].reshape(2,-1).T
    R=np.concatenate([io.raw_rays(v,uv) for v in V])
    T=np.concatenate([v['z'].ravel()*1000. for v in V])
    z0,_=cast(S,R);del S
    X,F=post(b['seam'],b['native504'])
    c,obs=projections(X[F].mean(1),V)
    outer=compact(X,F[c>=-5])
    interior=(P,Q)
    extra={};stats={};index=dict(main=c>=-5,margin=c.astype('f4'))
    for tag,ref in [('donly','direct'),('flat','direct'),('chosen','direct'),('cvwidth','direct')]:
        x,f=post(b[tag],b[ref])
        near,count=outside(x[f].mean(1),wide,scales)
        ok=near>=-5.
        index[tag]=ok;index[tag+'_margin']=near.astype('f4')
        extra[tag]=(x,f);extra[tag+'_safe']=compact(x,f[ok])
        print('CROSS',n,tag,len(f),int((count>0).sum()),int((~ok).sum()),flush=True)
    fullx,fullf,s=parent_block(b['wide']);del s
    additions={
      'full_union':[(fullx,fullf)],
      'seam512':[outer],
      'seam_donly':[extra['donly'],outer],
      'seam_flat':[extra['flat'],outer],
      'seam_chosen':[extra['chosen'],outer],
      'seam_combined':[extra['donly'],extra['chosen'],outer],
      'seam_all':[extra['donly'],extra['flat'],outer],
      'seam_cv':[extra['donly'],extra['cvwidth'],outer],
      'cross_flat':[extra['donly_safe'],extra['flat_safe'],outer],
      'cross_chosen':[extra['donly_safe'],extra['chosen_safe'],outer]}
    for tag,tail in additions.items():
        b[tag]=write_mesh(d/(tag+'.ply'),[interior]+tail)
        m,s=tri(b[tag]);z,ids=cast(s,R)
        np.testing.assert_array_equal(P,np.asarray(m.vertices)[:len(P)])
        np.testing.assert_array_equal(Q,np.asarray(m.triangles)[:len(Q)])
        del m,s
        stat=measure_area(tail)
        wrong=(T>0)&(np.abs(z0-T)<=5.)&(~np.isfinite(z)|(np.abs(z-T)>5.))
        early=(T>0)&(z<T-20.)&(~np.isfinite(z0)|(z0>=T-20.))
        stat.update(agree_loss=int(wrong.sum()),over20=int(early.sum()),new_wrong=int((wrong&(ids>=len(Q))).sum()),
                    new_early=int((early&(ids>=len(Q))).sum()))
        print(tag,stat['faces'],stat['agree_loss'],stat['new_wrong'],stat['over20'],stat['new_early'],flush=True)
        stats[tag]=stat
    io.npz_atomic(d/'selection.npz',**index)
    io.put(d/'sealed.json',dict(scan=n,bank=b,code=io.sha(Path(__file__)),stats=stats,front=h,scales=scales,
         selection=io.sha(d/'selection.npz'),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t0))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['build']);a.add_argument('--scan',required=True,type=int,choices=NS)
    run(a.parse_args().scan)

