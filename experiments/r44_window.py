"""Separate narrow spatial support from photometric quantization in controlled D2b.

Two phases, disjoint image readers. Lock all proposals without the check views.
Validate using the original locations only. A veto never enables an alternative.
"""
from pathlib import Path
import argparse,time,json
import numpy as np
from . import r44_stereo as M
NAMES=('Base','Vertical','Horizontal','WeakSquare','WeakV','WeakH')
SIZES=((5,5),(5,1),(1,5),(9,9),(9,1),(1,9))
ARMS=('Base','Vertical','Horizontal','Narrow','WeakSquare','Weak','PlusSquare','Combined','Neighbors')
def reducer(a,b):
    def reduce(x):
        v=np.pad(x,((0,0),(1,0),(1,0),(0,0))).cumsum(1).cumsum(2)
        return (v[:,a:,b:]-v[:,:-a,b:]-v[:,a:,:-b]+v[:,:-a,:-b])/(a*b)
    return reduce
def rich(A,B,fn):return M.evaluate(A,B,fn)
def weak(A,B,fn):
    def sd(i):return 255*np.sqrt(np.maximum(0.,(fn(i*i)-fn(i)**2).mean(-1)))
    a,b=sd(A),sd(B);rmse=255*np.sqrt(np.maximum(0.,fn((A-B)**2).mean(-1)))
    return rmse,np.maximum(a,b),np.minimum(a,b)
def block(x,h,w):
    sy,sx=(9-h)//2,(9-w)//2
    return x[:,sy:x.shape[1]-sy,sx:x.shape[2]-sx]
def proposal(A,B,j):
    h,w=SIZES[j];a,b=block(A,h,w),block(B,h,w)
    low=j>=3
    e,extra,std=(weak if low else rich)(a,b,reducer(h,w))
    qi,best,grid,z=M.refine(e)
    diff=np.abs(grid-M.Z[:,None,None])
    margin=np.min(np.where(diff>=12,e,np.inf),axis=0)-best
    at=lambda x:np.take_along_axis(x,qi[None],0)[0]
    upper=at(extra);floor=at(std)
    box=(z>=680)&(z<=820)
    quality=(best<=.32)&(margin>=.035)&(upper<5)&(floor>=.15) if low else (best<=.08)&(margin>=.01)&(floor>=.02)
    return dict(m=box&quality,box=box,grid=grid,z=z,cost=best,margin=margin,texture=floor,extra=upper)
def slate(m,cost):
    # All supports are chosen now, before any access to a validation camera.
    single=lambda j:np.where(m[j],j,-1)
    def choose(i,j):return np.where(m[i]&(~m[j]|(cost[i]<=cost[j])),i,single(j))
    take=lambda p,q:np.where(p>=0,p,q)
    base=single(0);narrow=take(base,choose(1,2));ws=single(3)
    weak_choice=take(ws,choose(4,5));combined=take(narrow,weak_choice)
    return np.stack([base,single(1),single(2),narrow,ws,weak_choice,take(narrow,ws),combined,combined]).astype('i1')
def fit(cam,first):
    y,x=np.mgrid[-40:41:2,-30:31:2]
    points=np.stack(np.broadcast_arrays(x,y,M.Z[:,None,None]),-1)
    a,b=M.pull(cam,points)
    bank=[proposal(a,b,j) for j in range(6)]
    data={k:np.stack([row[k] for row in bank]) for k in bank[0]}
    assert np.array_equal(first['unique'],data['m'][0])
    assert abs(first['z']-data['z'][0]).max()<1.e-7
    data['assignment']=slate(data['m'],data['cost'])
    return data
def select(vals,pick):
    return np.take_along_axis(vals,np.maximum(0,pick),axis=0)
def veto(cam,checking,s,j):
    a,b=SIZES[j];hy,hx=a-1,b-1
    yy,xx=np.mgrid[-hy:hy+1:2,-hx:hx+1:2]
    P=np.stack(np.broadcast_arrays(M.X[...,None,None]+xx,M.Y[...,None,None]+yy,s[...,None,None]),-1)
    h,k=M.pull(cam,P);f,g=M.pull(checking,P)
    score=rich if j<3 else weak
    d=np.stack([.5*(score(h,r,M.patch)[0]+score(k,r,M.patch)[0]) for r in (f,g)])
    return d
def neighbors(m,z):
    v=np.pad(m,1);u=np.pad(z,1);n=np.zeros_like(M.X)
    for i in range(3):
        for j in range(3):
            sl=np.s_[i:i+len(M.X),j:j+M.X.shape[1]]
            n+=v[sl]&(np.abs(z-u[sl])<=6)
    return m&(n>=3)
def check(cam,checking,f,old):
    z=f['z'];m=f['m'];pick=f['assignment'];assert np.array_equal(pick,slate(m,f['cost']))
    d=np.stack([veto(cam,checking,z[j],j) for j in range(6)])
    threshold=np.array([.08]*3+[.36]*3)[:,None,None]
    approved=m&(d.min(1)<=threshold)
    retained=(pick>=0)&select(approved,pick)
    pos=select(z,pick)
    retained[-1]=neighbors(retained[-1],pos[-1])
    assert np.array_equal(old['accept'],retained[0]) and np.all(~retained[-1]|retained[-2])
    return dict(accept=retained,ok=approved,cost=d)
def stamp():return [M.sha(Path(p)) for p in (__file__,M.__file__)]
def locked(root,h,phase):
    p=root/'index.json';assert len(h)==64 and M.sha(p)==h
    r=json.loads(p.read_text('utf8'))
    assert r['phase']==phase and r['code']==stamp() and len(r['cases'])==96
    assert r['arms']==list(ARMS)
    for k,v in r['cases'].items():
        assert k.isalnum() and len(k)==32 and M.sha(root/(k+'.npz'))==v['file']
    return r
def controls():
    rng=np.random.default_rng(76461)
    data=rng.random((3,41,31,3))
    for j,(a,b) in enumerate(SIZES):
        x=block(data,a,b);y=x[...,::-1]
        assert x.shape[1:3]==(33+a-1,23+b-1)
        metrics=rich if j<3 else weak
        for left,right in zip(metrics(x,y,reducer(a,b)),metrics(x[:,2:2+a,10:10+b],y[:,2:2+a,10:10+b],M.patch)):
            assert np.max(abs(left[:,2,10]-right))<1.e-8
    eligible=np.ones((6,*M.X.shape),bool);p=slate(eligible,np.zeros_like(eligible))
    assert np.all(p[7]==0) and np.all(p[5]==3)
    eligible[0]=False;assert np.all(slate(eligible,np.zeros_like(eligible))[7]==1)
    print('WINDOW_CHECK44',len(SIZES),len(ARMS),flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['fit','check'])
    for k in ('donor','check','first','out','prior'):p.add_argument('--'+k,type=Path)
    p.add_argument('--a',required=True);p.add_argument('--seal')
    o=p.parse_args();controls()
    dst=M.ensure(o.out.resolve(),False);src=M.ensure(o.donor.resolve());base=M.ensure(o.first.resolve())
    assert src.name=='donor' and dst.parent!=src
    old=M.locked(base,o.a,o.phase)
    if o.phase=='check':
        verify=M.ensure(o.check.resolve());assert verify.name=='check'
        first=M.ensure(o.prior.resolve());log=locked(first,o.seal,'fit');assert log['old']==old['fit']
    else:assert not any((o.check,o.prior,o.seal))
    dst.mkdir(parents=True)
    index=dict(code=stamp(),arms=ARMS,windows=SIZES,phase=o.phase,old=o.a,first=o.seal,cases={})
    for count,k in enumerate(sorted(old['cases']),1):
        start=time.monotonic();name=k+'.npz';donor=src/name
        assert M.sha(donor)==old['cases'][k]['donor']
        cam=M.source(donor)
        with np.load(base/name,allow_pickle=False) as hist:
            if o.phase=='fit':out=fit(cam,hist)
            else:
                assert M.sha(verify/name)==old['cases'][k]['check']
                with np.load(first/name,allow_pickle=False) as d:
                    out=check(cam,M.source(verify/name),d,hist)
        file=dst/name;np.savez_compressed(file,**out)
        index['cases'][k]=dict(file=M.sha(file),elapsed=time.monotonic()-start)
        if count%16==0:print('CASE44B',o.phase,count,flush=True)
    dest=dst/'index.json';M.put(dest,index);h=M.sha(dest)
    locked(dst,h,o.phase)
    print('LOCK44B',o.phase,len(index['cases']),h,flush=True)
if __name__=='__main__':main()
