"""R44 D2c. Disconnected fragments and a farther photometric explanation.
The fit phase only consumes sealed donor-side predictions and calibrated donors.
"""
from pathlib import Path
import argparse,time,json
import numpy as np
from . import r44_stereo as M,r44_window as W
BG=np.arange(824.,1081.,4.)
ARMS=('Neighbors','Connected','Farther','Joint')
def component(m,z):
    unseen=set(map(tuple,np.argwhere(m)))
    keep=np.zeros_like(m);sizes=np.zeros_like(m,dtype='i4')
    while unseen:
        block=[unseen.pop()]
        for y,x in block:
            for dst in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if dst in unseen and abs(z[dst]-z[y,x])<=6:
                    block.append(dst);unseen.remove(dst)
        ij=tuple(np.array(block).T);sizes[ij]=len(block)
        if len(block)>=10:keep[ij]=True
    return keep,sizes
def single(cam,i):
    C,R,K,I=cam
    return C[i:i+1],R[i:i+1],K,I[i:i+1]
def projected(cam,i,P,z,alt):
    # P [m,h,w,3], alt [k,m]. The original reference pixels do not move.
    C=cam[0][i]
    return C+(P[None]-C)*((alt-C[2])/(z[None]-C[2]))[...,None,None,None]
def points(j,mask,z):
    h,w=W.SIZES[j];a,b=h-1,w-1
    y,x=np.mgrid[-a:a+1:2,-b:b+1:2]
    return np.stack(np.broadcast_arrays(M.X[mask,None,None]+x,M.Y[mask,None,None]+y,z[mask,None,None]),-1)
def measure(j,A,B):
    fun=W.rich if j<3 else W.weak
    return fun(A,B,M.patch)[0]
def propose_one(cam,i,j,P,z):
    data=projected(cam,i,P,z,BG[:,None])
    rr=M.pull(single(cam,i),P)[0]
    dest=M.pull(single(cam,1-i),data)[0]
    cost=measure(j,rr[None],dest)
    select=cost.argmin(0)
    out=BG[select]
    alt=projected(cam,i,P,z,out[None])[0]
    same=M.pull(single(cam,i),alt)[0]
    assert np.max(np.abs(rr-same))<2.e-11
    return out,cost.min(0)
def confirm_one(cam,check,i,j,P,z,bg,prior):
    pp=projected(cam,i,P,z,bg[None])[0]
    a,b=M.pull(cam,pp);cx=M.pull(check,pp)
    loss=measure(j,a,b)
    assert np.max(abs(loss-prior))<2.e-7
    return np.minimum(*[.5*(measure(j,a,k)+measure(j,b,k)) for k in cx])
def propose(cam,src):
    sel=src['assignment'][-2];z=W.select(src['z'],sel[None])[0]
    db=np.zeros((2,*M.X.shape));loss=np.zeros_like(db)
    for j in range(6):
        mask=sel==j
        if not mask.any():continue
        p=points(j,mask,z)
        for i in [0,1]:
            d=[];e=[]
            for lo in range(0,len(p),32):
                a,b=propose_one(cam,i,j,p[lo:lo+32],z[mask][lo:lo+32]);d.append(a);e.append(b)
            db[i][mask]=np.concatenate(d);loss[i][mask]=np.concatenate(e)
    assert np.all(db[:,sel>=0]>=824) and np.isfinite(loss).all()
    return dict(depth=db,cost=loss)
def confirm(cam,check,src,prev,h):
    sel=src['assignment'][-2];z=W.select(src['z'],sel[None])[0]
    test=W.select(src['cost'],sel[None])[0];after=W.select(prev['cost'].min(1),sel[None])[0]
    orig=.5*(test+after);low=sel>2;gain=np.where(low,.035,.01)
    d=h['depth'];b=h['cost'];res=np.zeros_like(b)
    for j in range(6):
        mask=sel==j
        if not mask.any():continue
        p=points(j,mask,z)
        for i in [0,1]:res[i][mask]=confirm_one(cam,check,i,j,p,z[mask],d[i][mask],b[i][mask])
    compare=(b<=np.where(low,.32,.08))&(res<=np.where(low,.36,.08))
    challenge=compare&(.5*(b+res)<=orig+gain)&(sel>=0)
    base=prev['accept'][-1]
    assert np.array_equal(base,W.neighbors(prev['accept'][-2],z))
    joined,size=component(base,z)
    far=base&~challenge.any(0)
    joint,refined=component(far,z)
    accepted=np.stack([base,joined,far,joint])
    assert np.all(accepted<=base) and np.all(joint<=(joined&far))
    return dict(accept=accepted,check=res,challenge=challenge,size=size,trimmed=refined)
def source_hash():return [M.sha(Path(__file__)),*W.stamp()]
def locked(p,h,phase):
    f=p/'index.json';assert len(h)==64 and M.sha(f)==h
    data=json.loads(f.read_text('utf8'));assert data['phase']==phase and data['code']==source_hash()
    assert len(data['cases'])==96 and data['arms']==list(ARMS)
    for key,rec in data['cases'].items():
        assert key.isalnum() and len(key)==32 and M.sha(p/(key+'.npz'))==rec['file']
    return data
def test():
    m=np.zeros((8,12),bool);m[2,:10]=True;m[3,10]=True
    z=np.zeros_like(m,dtype=float)
    assert component(m,z)[0].sum()==10
    z[2,7:]=7;assert component(m,z)[0].sum()==0
    z[2,7:]=6;assert component(m,z)[0].sum()==10
    assert BG[0]==824 and BG[-1]==1080 and len(BG)==65
    print('DEEPER44',len(BG),'4-adjacent cutoff and depth OK',flush=True)
def read(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['fit','check'])
    for k in ['donor','fit','newfit','out','check','frozen','newcheck','prior']:p.add_argument('--'+k,type=Path)
    for k in ['first','fitsha','second','chksha','locked']:p.add_argument('--'+k)
    a=p.parse_args();test()
    for pp in [a.donor,a.fit,a.newfit]:M.ensure(pp.resolve())
    assert a.donor.name=='donor'
    root=M.ensure(a.out.resolve(),False)
    ref=M.locked(a.fit,a.first,'fit');old=W.locked(a.newfit,a.fitsha,'fit')
    assert old['old']==a.first and set(old['cases'])==set(ref['cases'])
    if a.phase=='check':
        assert a.check.name=='check'
        val=M.locked(a.frozen,a.second,'check')
        ind=W.locked(a.newcheck,a.chksha,'check');bank=locked(a.prior,a.locked,'fit')
        assert ind['old']==a.second and val['fit']==a.first and ind['first']==a.fitsha
        assert bank['base']==a.fitsha and set(bank['cases'])==set(old['cases'])
    else:assert not any((a.check,a.newcheck,a.frozen,a.prior,a.second,a.chksha,a.locked))
    data=dict(code=source_hash(),arms=ARMS,phase=a.phase,base=a.fitsha,validation=a.chksha,proposals=a.locked,cases={})
    root.mkdir(parents=True)
    for i,key in enumerate(sorted(old['cases']),1):
        begin=time.monotonic();name=key+'.npz'
        d=a.donor/name;assert M.sha(d)==ref['cases'][key]['donor']
        cam=M.source(d);src=read(a.newfit/name)
        if a.phase=='fit':result=propose(cam,src)
        else:
            file=a.check/name;assert M.sha(file)==val['cases'][key]['check']
            result=confirm(cam,M.source(file),src,read(a.newcheck/name),read(a.prior/name))
        export=root/name;np.savez_compressed(export,**result)
        data['cases'][key]=dict(file=M.sha(export),elapsed=time.monotonic()-begin)
        if i%16==0:print('CHALLENGE44',a.phase,i,flush=True)
    out=root/'index.json';M.put(out,data);h=M.sha(out);locked(root,h,a.phase)
    print('LOCK44C',a.phase,len(data['cases']),h,flush=True)
if __name__=='__main__':main()
