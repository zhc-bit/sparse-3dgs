"""17A. Retrospective analysis of sealed parent meshes. No label maps are exported."""
from pathlib import Path
import argparse,time
import numpy as np
import torch
from .r11_layers import by_source,io,folder,NS,IDS,tri,cast,hits,rays,table,classify
from .r10_strata import reference,HASHES,_calibration

ARMS=['x_pair_mix','x_raw_one','cross_flat']
def T(a):return torch.as_tensor(np.ascontiguousarray(a),device='cuda')
def refs(n):
    out=[];h={}
    with np.load(io.verified(folder('R1')/f'data/scan{n}/cameras.npz',HASHES[n][0])) as cam:
        for c in IDS:
            d,h[c]=reference(n,c);k,e,_,_=_calibration(dict(camera_id=c,size=[1600,1200]),cam)
            out.append((T(d).double(),T(k).double(),T(e).double()))
    return out,h
def relation(X,refs):
    valid=torch.zeros(len(X),device='cuda',dtype=torch.int32)
    near=valid.clone();clean=valid.clone();inframe=valid.clone();hidden=valid.clone()
    intrusion=torch.zeros(len(X),device='cuda',dtype=torch.float64)
    for z,K,E in refs:
        cam=X@E[:3,:3].T+E[:3,3]
        p=cam@K.T;uv=p[:,:2]/p[:,2:].clamp_min(1.e-9)
        x,y=uv.round().long().T
        on=(cam[:,2]>0)&(x>=0)&(y>=0)&(x<1600)&(y<1200)
        t=z[y.clamp(0,1199),x.clamp(0,1599)]
        ok=on&(t>0)&torch.isfinite(t)
        near+=ok&((t-cam[:,2]).abs()<=5)
        hidden+=ok&(cam[:,2]>t+5)
        inframe+=on;valid+=ok
        i,j=uv.floor().long().T
        keep=(cam[:,2]>0)&(i>=0)&(i<1599)&(j>=0)&(j<1199)
        i=i.clamp(0,1598);j=j.clamp(0,1198)
        q=torch.stack([z[j+b,i+a] for a in (0,1) for b in (0,1)])
        keep&=((q>0)&torch.isfinite(q)).all(0)
        diff=q-cam[:,2]
        clean+=keep&(diff.abs()<=5).all(0)
        intrusion=torch.maximum(intrusion,torch.where(keep,diff.amin(0),0.))
    return dict(near=near,clean=clean,hidden=(hidden==inframe)&(inframe>0),inside=inframe,gap=intrusion,valid=valid)
def gather(R,ids,z,refs):
    out=[]
    for i in range(0,len(z),262144):
        ray=R[ids[i:i+262144]]
        out.append(relation(ray[:,:3]*1000+ray[:,3:]*z[i:i+len(ray),None],refs))
    return {k:torch.cat([a[k] for a in out]) for k in out[0]}

@torch.no_grad()
def run(n):
    t=time.monotonic();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    key=f'scan{n}';d=folder('R17')/'17A'/key;d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    ray,y,weak,_,held=rays(n)
    geo,checks=classify(n,ray[:,:3]+ray[:,3:]*y[:,None]*.001)
    bank=folder('R11')/'6F11C2'/'frozen.json';b=io.read(bank)[key]
    old=folder('R11')/'11C2'/key/'eval';a=io.read(old/'complete.json');assert a['bank']==io.sha(bank)
    with np.load(io.verified(old/'all.npz',a['arrays'])) as q:
        np.testing.assert_array_equal(q['gt'],y)
        target={k:q[k] for k in ARMS}
    V,h=refs(n);assert h==checks
    R=T(ray).double();Y=T(y).double();N=len(Y)
    ind=torch.arange(N,device='cuda');truth=gather(R,ind,Y,V)
    assert int((truth['hidden']!=T(geo['full_occ'])).sum())<=6
    groups={k:T(geo[k]) for k in ['all','crop_visible','new_visible','full_occ','uncertain','full_out','robust_all3']}
    groups.update(weak=T(weak).bool(),clean1=truth['clean']==1,clean2=truth['clean']>=2)
    end=by_source(n,'cross_flat',b)
    hist=[];acts=[];sources={}
    def red(j,v,size):
        return torch.full((size,),torch.inf,dtype=v.dtype,device='cuda').scatter_reduce_(0,j,v,'amin',include_self=True)
    for name in ARMS:
        mesh,S=tri(b[name]);expected,face=cast(S,ray)
        np.testing.assert_allclose(expected,target[name],atol=.001,rtol=0,equal_nan=True)
        assert len(mesh.triangles)==end[-1]
        r,f,z=hits(S,ray)
        Z=T(z).double();J=T(r);A=red(J,Z,N);on=torch.isfinite(A)
        assert torch.equal(torch.isfinite(T(expected)),on)
        assert float(abs(T(expected)[on]-A[on]).max())<.1
        E=(A-Y).abs();cap=E.clamp_max(200)
        first=torch.searchsorted(J,ind).clamp_max(len(J)-1)
        assert torch.all(J[first[on]]==ind[on])
        src=T(np.searchsorted(end,f,side='right'))
        src0=src[first]
        parents=red(J*6+src,Z,N*6).reshape(N,6)
        near=(torch.abs(parents-A[:,None])<=5).sum(1)
        ref=gather(R,J,Z,V);gap=ref['gap'];front=gap[first]
        best=red(J,(Z-Y[J]).abs(),N)
        assert not torch.any(best>E+.00001)
        targets=dict(miss=~on,early=on&(A<Y-20),late=on&(A>Y+20),mid=(E>5)&(E<=20),fine=E<=5)
        assert (torch.stack(list(targets.values())).sum(0)==1).all()
        layer=dict(missing=~on,conflict=on&(front>5),verified=on&(front<=5)&(ref['clean'][first]>0),
            partial=on&(front<=5)&(ref['clean'][first]==0)&(ref['near'][first]>0),hidden=on&ref['hidden'][first],
            other=on&(front<=5)&(ref['near'][first]==0)&~ref['hidden'][first])
        assert (torch.stack(list(layer.values())).sum(0)==1).all()
        by=dict(central=on&(src0<3),seam=on&(src0==3),extension=on&(src0==4),rim=on&(src0==5),miss=~on)
        count=dict(one=near==1,more=near>=2,missing=~on)
        for label,partition in [('depth',targets),('support',layer),('chart',by),('repeat',count)]:
            for k,flag in partition.items():
                for g,m in groups.items():
                    idx=flag&m
                    hist.append(dict(scan=n,arm=name,kind=label,category=k,part=g,count=int(idx.sum()),n=N,
                        mass=float(cap[idx].sum()/N),over20=int((idx&(E>20)).sum()),ideal=float((cap-best.clamp_max(200))[idx].sum()/N)))
        def action(label,new):
            nw=new.clamp_max(200)
            row=dict(scan=n,arm=name,op=label,n=N,base=float(cap.mean()),loss=float(nw.mean()),gain=float((cap-nw).mean()),
                  new=int(((E>20)&(new<=20)).sum()),harm=int(((E<=20)&(new>20)).sum()),lost=int((on&~torch.isfinite(new)).sum()),
                  weak_gain=float((cap-nw)[groups['weak']].mean()),hidden_gain=float((cap-nw)[groups['full_occ']].sum()/N))
            acts.append(row)
        action('null',E);action('ideal_layer',best)
        for tau in [5,10,20]:
            keep=gap<=tau
            C=red(J[keep],Z[keep],N)
            action(f'remove{tau}',(C-Y).abs())
            action(f'fallback{tau}',(torch.where(torch.isfinite(C),C,A)-Y).abs())
        for tau in [3,6,12]:
            action(f'move{tau}',(E-tau).clamp_min(0))
            action(f'joint{tau}',(best-tau).clamp_min(0))
        sources[name]=dict(mesh=b[name]['sha'],hits=len(z),first=int(on.sum()))
        table(d/'components.csv',hist);table(d/'actions.csv',acts)
        print('ATTR',n,name,len(z),round(float(cap.mean()),4),*[round(float(cap[g].sum()/N),4) for g in targets.values()],flush=True)
        print('REACH',n,name,*[round(w['gain'],4) for w in acts if w['arm']==name],flush=True)
        del mesh,S
    v=io.sha
    io.put(d/'sealed.json',dict(scan=n,bank=a['bank'],arrays=a['arrays'],rays=held,reference=checks,parents=sources,code=v(Path(__file__)),
       files={k:v(d/k) for k in ['components.csv','actions.csv']},peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(hist),len(acts),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    for n in a.parse_args().scan:run(n)
