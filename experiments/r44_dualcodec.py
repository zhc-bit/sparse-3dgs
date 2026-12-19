"""A disk representation of a centered ridge SH3 solution on 3 or 5 fixed cameras.
The renderer still consumes a full SH3 field. No target or training pixels are stored.
Only the decoder and the basis convention in r43_points are needed to expand it.
"""
import itertools,struct,math
from pathlib import Path
import numpy as np,torch
from . import r43_points as sh
HEAD=struct.Struct('<8sBBHIf32s')
MAGIC=b'KDIFF03\x00'
RAW=255
EPS=1.e-5
CHUNK=24576
def groups(n):
    if n not in (3,5):raise ValueError('source count')
    out={0:()}
    for k in range(2,n+1):
        for ids in itertools.combinations(range(n),k):
            out[sum(1<<i for i in ids)]=ids
    out[RAW]=()
    return out
def size(c,n):
    return 15 if c==RAW else max(0,len(groups(n)[c])-1)
def directions(xyz,centers):
    assert centers.shape in ((3,3),(5,3)) and centers.dtype==xyz.dtype==torch.float32
    d=torch.stack([torch.nn.functional.normalize(c[None]-xyz,dim=1) for c in centers],dim=1)
    assert torch.isfinite(d).all() and (d.norm(dim=-1)-1).abs().max()<2.e-5
    return d
def blocks(n):
    for j in range(0,n,CHUNK):yield slice(j,min(j+CHUNK,n))
def design(d,rot=False):
    # Resolve common scaling into the channel coefficients themselves.
    if rot:d=torch.stack((-d[...,1],d[...,0],d[...,2]),-1)
    y=sh.design(d,3).double()
    return y*y.new_tensor([1.]*3+[1./3]*5+[1./6]*7)
def basis(y,choice):
    return (y[:,list(choice[:-1])]-y[:,choice[-1],None]).transpose(1,2).contiguous()
def bound(b):
    # Each band's normalized real harmonic vector has norm one on the unit sphere.
    return sum(torch.linalg.vector_norm(b[:,i:j].double(),dim=1) for i,j in ((0,3),(3,8),(8,15))).amax(1)
def fit(g,b):
    # Minimum residual in coefficient space. Singular or nearly singular systems
    # can be rejected safely because the decoder certificate is checked afterwards.
    t=g.transpose(1,2);h=t@g;v=t@b.double()
    if g.shape[2]==1:
        q=v/h.clamp_min(1.e-30)
    else:
        inv,err=torch.linalg.inv_ex(h,check_errors=False)
        q=inv@v
        q[err!=0]=float('nan')
    q=q.float();pred=(g@q.double()).float()
    return q,bound(b.double()-pred.double())
def choose(d,b,rot=False,tol=EPS):
    assert b.shape==(len(d),15,3) and b.dtype==d.dtype==torch.float32
    assert torch.isfinite(b).all() and len(d)>0
    n=d.shape[1];cls=groups(n)
    code=torch.full((len(d),),RAW,dtype=torch.uint8,device=b.device)
    coeff=b.new_zeros(len(b),n-1,3)
    err=b.new_zeros(len(b),dtype=torch.float64)
    for sl in blocks(len(d)):
        c=code[sl];x=coeff[sl];e=err[sl];ref=b[sl]
        test=bound(ref);dc=test<=tol;c[dc]=0;e[dc]=test[dc]
        y=design(d[sl],rot)
        for mode,choice in cls.items():
            if mode in (0,RAW):continue
            i=(c==RAW).nonzero().flatten()
            if not len(i):break
            candidate,loss=fit(basis(y[i],choice),ref[i])
            keep=(loss<=tol)&torch.isfinite(loss)
            j=i[keep];c[j]=mode;e[j]=loss[keep]
            x[j,:len(choice)-1]=candidate[keep]
    return code,coeff,err
def stats(code,n):
    count=sh.numpy(code)
    a=np.bincount(count,minlength=256)
    assert len(a)==256 and sum(a[k] for k in groups(n))==len(count)
    d=dict(flat=int(a[0]),literal=int(a[RAW]))
    for m in range(1,n):d['rank'+str(m)]=sum(int(a[k]) for k in groups(n) if size(k,n)==m)
    assert sum(d.values())==len(count)
    d['size']=int(HEAD.size+n*12+len(count)*13+sum(12*size(k,n)*int(a[k]) for k in groups(n)))
    return d
def fp(t):return sh.numpy(t).astype('<f4',copy=False)
def encode(f,xyz,centers,dc,b,geometry,rot=False):
    assert len(geometry)==64 and len(xyz)==len(dc)==len(b)
    n=len(centers);order=groups(n);d=directions(xyz,centers)
    code,coeff,error=choose(d,b,rot)
    stat=stats(code,n)
    f.write(HEAD.pack(MAGIC,n,int(rot),3,len(xyz),EPS,bytes.fromhex(geometry)))
    f.write(fp(centers).tobytes());f.write(sh.numpy(code).tobytes())
    f.write(fp(dc).tobytes())
    for k,choice in order.items():
        if k==0:continue
        z=b[code==k] if k==RAW else coeff[code==k,:size(k,n)]
        f.write(fp(z).tobytes())
    assert f.tell()==stat['size']
    return dict(**stat,worst=float(error.max()),mean=float(error.mean()),p99=float(torch.quantile(error,.99)))
def decode(f,xyz,geometry,rot=False):
    magic,n,r,L,m,t,h=HEAD.unpack(f.read(HEAD.size))
    assert magic==MAGIC and n in (3,5) and r==int(rot) and L==3 and m==len(xyz)
    assert abs(t-EPS)<1.e-11 and h.hex()==geometry
    tensor=lambda arr:torch.as_tensor(arr,device=xyz.device)
    def read(k):
        a=np.fromfile(f,dtype='<f4',count=k*3)
        assert len(a)==k*3 and np.isfinite(a).all()
        return tensor(a.reshape(k,3))
    centers=read(n);direc=directions(xyz,centers)
    code=tensor(np.fromfile(f,dtype='u1',count=m));assert len(code)==m
    st=stats(code,n);dc=read(m)
    B=xyz.new_zeros((m,15,3))
    for k,choice in groups(n).items():
        if not k:continue
        ids=(code==k).nonzero().flatten()
        if not len(ids):continue
        w=size(k,n);beta=read(len(ids)*w).reshape(len(ids),w,3)
        if k==RAW:
            B[ids]=beta
        else:
            for sl in blocks(len(ids)):
                i=ids[sl];g=basis(design(direc[i],rot),choice)
                B[i]=(g@beta[sl].double()).float()
    assert f.tell()==st['size'] and not f.read(1)
    assert torch.isfinite(B).all()
    return dict(color=dc,origin=xyz.new_zeros(m,15),coeff=B),st,centers
def certify(before,after):
    assert torch.equal(after['color'],before['color'])
    assert not torch.count_nonzero(before['origin']) and not torch.count_nonzero(after['origin'])
    n=len(before['color'])
    worst=0.;s=0.
    for sl in blocks(n):
        d=bound(before['coeff'][sl].double()-after['coeff'][sl].double())
        assert d.max()<=EPS and torch.isfinite(d).all(),float(d.max())
        worst=max(worst,float(d.max()));s+=float(d.sum())
    return worst,s/n
def test():
    torch.manual_seed(432601)
    for n in (3,5):
        N=240;d=torch.nn.functional.normalize(torch.randn(N,n,3),dim=-1)
        c=design(d);b=torch.zeros((N,15,3));labels=[]
        for j,ids in enumerate([(0,1),(0,1,2),tuple(range(n))]):
            sl=slice(40+j*40,80+j*40);w=basis(c[sl],ids)
            beta=torch.randn(40,len(ids)-1,3)
            b[sl]=(w@beta.double()).float()
        b[160:]=torch.randn(80,15,3)
        d[:40]=d[:40,:1].clone()
        code,q,e=choose(d,b)
        assert (code[:40]==0).all() and (code[40:80]==3).all() and (code[80:120]==7).all()
        assert (code[120:160]==(1<<n)-1).all() and (code[160:]==RAW).all()
        assert e.max()<EPS
        print('DIFF_CHECK',n,stats(code,n),float(e.max()),flush=True)
if __name__=='__main__':test()
