"""33D0. Source-photo depth challenges around a 3D chart, not a validation-view loss.
Compare interleaved local evidence and remove self-confirming and conflicting image pairs.
"""
from .r33_optical import *
from . import r32_native as native
from unittest.mock import patch
import cv2
def photos(n,w):
    base=home()/'33M'/f'scan{n}' if n in DEV else native.previous(n)
    with patch.object(native,'previous',lambda _:base):
        (k,e,f,h),checks=native.matched(n,SOURCES)
    assert receipt(n,source(n)[0])[1]['native_sha']==h
    np.testing.assert_allclose(w['E'],e,rtol=0,atol=1.e-6)
    np.testing.assert_allclose(w['K'],np.diag([672/1160,504/870,1.])@k,atol=.0004,rtol=1.e-6)
    im=np.stack([cv2.cvtColor(cv2.imread(str(scoped(Path(p)))),cv2.COLOR_BGR2RGB) for p in f])
    assert im.shape==(3,870,1160,3)
    return T(k),T(im)/255.,h
def cost(A,B,ok,Fold,width):
    # Two nonoverlapping subsets of reference lattice points. Their mapped intensities
    # can remain correlated (or bilinearly overlap) and are not independent cameras.
    u=ok.float()[None]*Fold[:,None]
    def pool(t):
        return F.avg_pool2d(t,width,1,width//2,count_include_pad=True)
    v=pool(u);den=v.clamp_min(.01)
    moment=lambda x:pool(x*u)/den
    r=moment(A);s=moment(B)
    a=(moment(A*A)-r*r).clamp_min(0.);b=(moment(B*B)-s*s).clamp_min(0.)
    corr=(moment(A*B)-r*s)/torch.sqrt((a+.000081)*(b+.000081))
    v1=1.-corr.clamp(-1.,1.)+.18*(r-s).abs().clamp_max(.3)
    return torch.where((v>=.275)&ok[None],v1,torch.full_like(v1,2.5))
def gather(m,i):return m.gather(0,i[None]).squeeze(0)
def choose(m,x):
    v,k=m.min(0);j=(k-1).clamp(0,len(x)-1);l=(k+1).clamp(0,len(x)-1)
    a,b=gather(m,j),gather(m,l)
    t=(.5*(a-b)/(a+b-2*v).clamp_min(1.e-5)).clamp(-.5,.5)
    edge=(k==0)|(k==len(x)-1)
    return torch.where(edge,x[k],x[k]+t*(x[1]-x[0])),k,v
def grid_33(w,k,z,i,j):
    h,b=z.shape[-2:];uv=uvgrid(h,b)
    e=T(w['E']);D=(uv@torch.linalg.inv(T(w['K'][i])).T)@e[i,:3,:3]
    L=(D@e[j,:3,:3].T)@k[j].T
    off=(-e[i,:3,3]@e[i,:3,:3]@e[j,:3,:3].T+e[j,:3,3])@k[j].T
    return L,off
def position(p,d):
    v=p[0]*d[...,None]+p[1]
    return v[...,:2]/v[...,2:].clamp_min(.05),v[...,2]
def sweep(n,w,K,im,z,i,j,steps,width):
    h,b=z.shape[-2:];uv=uvgrid(h,b)
    A=sample(im[i],(uv@torch.linalg.inv(T(w['K'][i])).T@K[i].T)[...,:2])
    channels=T([.299,.587,.114])
    lum=A@channels;right=im[j]@channels
    fold=((uv[...,0]+uv[...,1]).long()%2).float();fold=torch.stack([fold,1.-fold])
    P=grid_33(w,K,z,i,j);x=torch.linspace(-12,12,steps,device='cuda')
    rows=[];zero=steps//2
    for dt in x.split(6):
        co,t=position(P,z[i]+.001*dt[:,None,None])
        good=(co>=1).all(-1)&(co<T([1158,868])).all(-1)&(t>.15)
        B=sample(right,co)
        rows.append(cost(lum,B,good,fold,width))
    a,b0=torch.cat(rows,dim=1).unbind()
    d0,idx,y0=choose(a,x);d1,jdx,y1=choose(b0,x)
    C=.5*(a+b0);d,k,v=choose(C,x)
    alt=torch.where((x[:,None,None]-x[k]).abs()>=2.,C,3.).amin(0)
    gain=C[zero]-v;cross=(b0[zero]-gather(b0,idx));chk=gather(b0,idx)
    q,t=transfer(w['K'][i],w['E'][i],w['K'][j],w['E'][j],uv,z[i]+d*.001)
    visible=(q>=1.).all(-1)&(q<T([b-2,h-2])).all(-1)&(t>.15)
    gap=(t-sample(z[j],q))*1000.
    ok=visible&(v<1.20)
    valid=ok&(abs(d)<11.9)&(v<.32)&(alt-v>.04)&(gap.abs()<15.)
    folded=valid&(abs(d0-d1)<=1.)&(chk<.38)
    return dict(d=d,one=d0,other=d1,score=v,uniqueness=alt-v,gain=gain,held=cross,held_score=chk,
            gap=gap,ok=ok,valid=valid,folded=folded,q=q,t=t)
def cycle(z,bank,i,j):
    a,r=bank[i,j],bank[j,i];p=a['q']
    # Reverse candidate is recomputed independently around the reverse source shape.
    diff=abs(sample(z[j]+r['d']*.001,p)-a['t'])*1000.
    valid=sample(r['folded'].float(),p,'nearest')>.5
    a['cycle']=a['folded']&valid&(diff<1.5);a['fb']=diff
def down(n,i,bank):
    a,b=[bank[i,j] for j in range(3) if i!=j]
    def fuse(field,key='d',both=False):
        x,y=a[field],b[field]
        conflict=x&y&(abs(a[key]-b[key])>1.75)
        valid=(x&y if both else x|y)&~conflict
        return torch.where(valid,(a[key]*x+b[key]*y)/(x.float()+y.float()).clamp_min(1.),0.),valid
    def best(tag):
        m=(a['score']<b['score'])&a[tag]|~b[tag]
        return torch.where(m,a['d'],b['d']),a[tag]|b[tag]
    r={}
    for k,p in [('open',best('ok')),('raw',fuse('valid')),('odd',fuse('folded','one')),
                ('split',fuse('folded')),('cycle',fuse('cycle')),('both',fuse('folded',both=True)),
                ('triple',fuse('cycle',both=True))]:
        d,m=p;r[k]=torch.where(m,d,0.);r[k+'_valid']=m
    return r
def stack_33(w,bank):
    a=[down(0,i,bank) for i in range(3)]
    return {k:torch.stack([v[k] for v in a]) for k in a[0]}
@torch.no_grad()
def produce(n,tag,steps,width):
    precise();d=out(n,tag);files={};t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    s=source(n)[2];w,a,G=payload(n,s,'middle');z=T(a['z'])
    K,im,hs=photos(n,w);bank={};rows=[]
    assert width%2==1 and steps%2==1
    for i,j in permutations(range(3),2):
        bank[i,j]=sweep(n,w,K,im,z,i,j,steps,width)
        v=bank[i,j]
        print('MEASURE',n,i,j,int(v['ok'].sum()),int(v['folded'].sum()),round(time.monotonic()-t,2),flush=True)
    for i,j in bank:
        cycle(z,bank,i,j);p=bank[i,j]
        archive(d,files,f'pair{i}{j}',**{('dz' if k=='d' else k):arr(v) for k,v in p.items() if k not in ['q','t']})
    r=stack_33(w,bank)
    for k,v in r.items():
        if not k.endswith('_valid'):
            valid=r[k+'_valid']
            rows.append(dict(scan=n,arm=k,valid=int(valid.sum()),avg=float(v[valid].abs().mean()),
                             positive=int((v>.25).sum()),negative=int((v<-.25).sum())))
    archive(d,files,'panel',**{k:arr(v) for k,v in r.items()});table(d/'support.csv',rows)
    finish(n,tag,d,files,__file__,parent=s,reference=receipt(n,s)[2],source=hs,width=width,steps=steps,
        keys=[v['arm'] for v in rows],elapsed=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--width',type=int,default=7)
    p.add_argument('--steps',type=int,default=49)
    a=p.parse_args()
    for n in a.scan:produce(n,a.out,a.steps,a.width)