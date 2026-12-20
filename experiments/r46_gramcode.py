"""43G7. Streamed storage of a fixed three-ray appearance solution, with
a direction-uniform bound evaluated in the two-dimensional difference basis.
No photographs, training, evaluation cameras or dense coefficients are used.
"""
import struct
import numpy as np
HEADER=struct.Struct("<8sBBHId32s")
V0=struct.Struct("<8sBBHIf32s")
MAGIC=b"KERRG7A\0"
NAMES=(0,3,5,6,7)
LIMITS=(.01,.1,.5)
VARIANTS=("Half","Keep1","Move1","Keep10","Move10","Keep50","Move50")
TOL=dict(zip(VARIANTS,(-1,)+tuple(t/255. for t in LIMITS for _ in range(2))))
RANK=np.array([0,-1,-1,1,-1,1,1,2],dtype=np.int8)
# Bits 0..2 for support, 3 bottom-color precision, 4 directional precision.
def cost(label):
    r=RANK[label&7];assert (r>=0).all()
    return 7+6*((label&8)!=0)+6*r*(1+((label&16)!=0))
def parts(n,step=32768):
    for i in range(0,n,step):yield slice(i,min(i+step,n))
def read_array(f,kind,shape):
    v=np.frombuffer(f.read(int(np.prod(shape))*np.dtype(kind).itemsize),dtype=kind)
    x=v.reshape(shape).astype(np.float32,copy=False);assert np.isfinite(x).all()
    return x
def load(f,geom,n,kind):
    raw=kind=="Orig";fmt=V0 if raw else HEADER
    magic,k,res,L,N,t,h=fmt.unpack(f.read(fmt.size))
    assert magic==(b"KDIFF03\0" if raw else MAGIC)
    assert N==n and n>0 and k==L==3 and res==0 and h.hex()==geom
    assert abs(t-(1.e-5 if raw else TOL[kind]))<1.e-11
    centers=read_array(f,"<f4",(3,3))
    label=np.frombuffer(f.read(n),dtype="u1").copy()
    if raw:
        assert np.isin(label,NAMES).all();label|=8
        label[(label&7)!=0]|=16
    assert len(label)==n and (label<=31).all()
    code=label&7;assert np.isin(code,NAMES).all() and not (label[code==0]&16).any()
    dc=np.empty((n,3),"f4");b=np.zeros((n,2,3),"f4")
    for flag,dtype in ((0,"<f2"),(8,"<f4")):
        ids=np.flatnonzero((label&8)==flag)
        dc[ids]=read_array(f,dtype,(len(ids),3))
    for m in NAMES[1:]:
        r=int(RANK[m])
        for flag,dtype in ((0,"<f2"),(16,"<f4")):
            ids=np.flatnonzero((code==m)&((label&16)==flag))
            b[ids,:r]=read_array(f,dtype,(len(ids),r,3))
    assert not f.read(1) and f.tell()==fmt.size+36+int(cost(label).sum())
    return centers,label,dc,b
def store(f,geom,kind,centers,x):
    label,dc,b=x;code=label&7;n=len(label)
    f.write(HEADER.pack(MAGIC,3,0,3,n,TOL[kind],bytes.fromhex(geom)))
    f.write(centers.astype("<f4",copy=False).tobytes());f.write(label.tobytes())
    for flag,dtype in ((0,"<f2"),(8,"<f4")):
        f.write(dc[(label&8)==flag].astype(dtype,copy=False).tobytes())
    for m in NAMES[1:]:
        r=int(RANK[m])
        for flag,dtype in ((0,"<f2"),(16,"<f4")):
            f.write(b[(code==m)&((label&16)==flag),:r].astype(dtype,copy=False).tobytes())
    assert f.tell()==HEADER.size+36+int(cost(label).sum())
def expand(code,b):
    assert b.shape==(len(code),2,3) and code.max()<=7
    x=b.astype("f8",copy=True);i=code==3;j=code==6
    x[i,1]=-x[i,0];x[j,1]=x[j,0];x[j,0]=0.
    return x
def units(x,c):
    d=c.astype("f8")[None,:,:]-x.astype("f8")[:,None,:]
    m=np.linalg.norm(d,axis=-1,keepdims=True);assert (m>1.e-10).all()
    return d/m
def grams(d):
    # G for the pair (0-2, 1-2) stored as (00,01,11), P_l(t)-1 near t=1.
    u=-.5*((d[:,(0,0,1)]-d[:,(1,2,2)])**2).sum(-1)
    def pair(v):
        x,y,z=v.T
        return np.stack((-2*y,x-y-z,-2*z),axis=1)
    return (pair(u),pair(u*(3.+1.5*u)),pair(u*(6.+u*(7.5+2.5*u))))
def sphere(g):
    return g[0]/3.+g[1]/45.+g[2]/252.
def support_error(dw,g):
    # A small numerical guard is added before sqrt on the binary64 path.
    # The mathematical bound itself holds for exact Gram matrices.
    x=dw[:,0];y=dw[:,1]
    xx=x*x;xy=2.*x*y;yy=y*y
    pad=(512.*np.finfo(float).eps)*(xx+np.abs(xy)+yy)
    def norm(h):
        diag=h[:,0,None]*xx+h[:,2,None]*yy
        z=diag+h[:,1,None]*xy+pad
        assert (z>=0).all()
        return np.sqrt(z)
    return norm(g[0])+norm(g[1])/3.+norm(g[2])/6.
def project(w,h,code):
    # Best one-difference least squares for the uniform directional measure.
    a,b,c=h.T
    u,v={3:(1.,-1.),5:(1.,0.),6:(0.,1.)}[code]
    p=u*a+v*b;q=u*b+v*c
    strength=(p*u+q*v)[:,None]
    val=(p[:,None]*w[:,0]+q[:,None]*w[:,1])/np.maximum(strength,1.e-30)
    z=np.zeros_like(w,dtype="f4");z[:,0]=val
    return z
def half(x):
    assert np.max(np.abs(x))<65504.
    return x.astype("<f2").astype("<f4")
def candidates(code,b,w,g):
    n=len(code)
    yield code,b,np.ones(n,bool)
    yield np.zeros(n,"u1"),np.zeros_like(b),code!=0
    h=sphere(g)
    for c in (3,5,6):
        yield np.full(n,c,"u1"),project(w,h,c),code==7
def encode_chunk(x,centers,raw):
    label,c,b=raw;code=label&7;assert np.all(label==(code|8|((code>0).astype("u1")*16)))
    g=grams(units(x,centers));w=expand(code,b);hc,hb=half(c),half(b)
    results={"Half":(code,hc,hb)};dc=np.abs(c.astype("f8")-hc)
    origin=cost(label)
    def initialize():
        return [label.copy(),c.copy(),b.copy(),origin.copy(),np.zeros(len(label))]
    best=[initialize() for t in LIMITS]
    def save(pref):
        for name,current in zip((pref+"1",pref+"10",pref+"50"),best):
            results[name]=tuple(a.copy() for a in current[:3])
    for i,(cs,z,valid) in enumerate(candidates(code,b,w,g)):
        if i==1:save("Keep")
        for precision,bq in ((0,half(z)),(16,z)):
            if i==1 and precision:continue
            error=support_error(expand(cs,bq)-w,g)
            for color,cq in ((0,hc),(8,c)):
                if not i and precision and color:continue
                worst=(error if color else error+dc).max(1)
                proposal=cs|color|((cs>0).astype("u1")*precision)
                size=cost(proposal)
                for t,(labels,r,s,cur,bound) in zip(LIMITS,best):
                    ok=valid&(worst<=t/255.)&((size<cur)|((size==cur)&(worst<bound)))
                    labels[ok]=proposal[ok];r[ok]=cq[ok];s[ok]=bq[ok]
                    cur[ok]=size[ok];bound[ok]=worst[ok]
    save("Move");return results
def encode(x,c,raw):
    out={k:tuple(np.empty_like(z) for z in raw) for k in VARIANTS}
    for i in parts(len(x)):
        data=encode_chunk(x[i],c,tuple(t[i] for t in raw))
        for k in VARIANTS:
            for d,v in zip(out[k],data[k]):d[i]=v
    return out
def to_float_bank(x):
    label,c,b=x;code=label&7
    labels=code.astype("u4")<<24
    bank=[];offset=0
    for m in NAMES[1:]:
        r=int(RANK[m]);ix=np.flatnonzero(code==m)
        labels[ix]|=offset+np.arange(len(ix),dtype="u4")*r
        bank.append(b[ix,:r].reshape(-1,3))
        offset+=len(ix)*r
    assert offset<1<<24
    return c,np.concatenate(bank,axis=0),labels.view("i4")
