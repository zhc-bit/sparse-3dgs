"""30A2. Robust competing depth measurements. Axis variants are nested inside a warp;
warps inside an optical baseline. A second camera has a separate veto.
"""
from .r30_axis import *
from .r27_edges import reciprocity
from .r28_tracks import verified28

def one(n,i,j,s,h):
    with np.load(verified30(n,'30A1',group_name(i,j,s,h))) as f:
        return T(f['q']),T(f['v'],torch.bool)
def evidence(n,i,j,s,h,P):
    Q,V=one(n,i,j,s,h);R,W0=one(n,j,i,s,h)
    z=[];u=[];w=[];g=xy(H,W)
    for a,m,b,t in zip(Q,V,R,W0):
        d,ep,slope,v=line27(P,a)
        diff=reciprocity((a,m),(b,t),g)
        ok=v&(ep<=.75)&(diff<=1.)
        wt=1./(1.+(ep/.45)**2+(diff/.6)**2)
        z.append(torch.where(ok,d*1000.,0.));u.append(ok);w.append(torch.where(ok,wt,0.))
    return torch.stack(z),torch.stack(u),torch.stack(w),slope
def cluster(z,v,w,width,pix=None):
    # No more than one contribution per transform at a given stage.
    ok=v[:,None]&v[None]
    dist=(z[:,None]-z[None]).abs()
    same=ok&(dist<=width)
    count=same.sum(1);mass=(same*w[None]).sum(1)
    best=(count+mass*.01+.001*w).argmax(0,keepdim=True)
    mu=z.gather(0,best)
    mask=v&((z-mu).abs()<=width)
    num=mask.sum(0);ww=w*mask
    mean=(z*ww).sum(0)/ww.sum(0).clamp_min(1.e-7)
    spread=(((z-mean)**2*ww).sum(0)/ww.sum(0).clamp_min(1.e-7)).sqrt()
    return mean,num,ww.sum(0)/num.clamp_min(1),spread
def infervotes(X,Y,weight):
    z,n,w,s=cluster(torch.stack(X),torch.stack(Y),torch.stack(weight),5.)
    ok=(n>=2)
    return z,ok,w/(1.+(s/3.)**2)
def combine(edges,both):
    a,b=edges;u,v,w=a;x,y,z=b
    two=v&y&((u-x).abs()<=5.)
    one=v^y
    ok=two if both else (two|one)
    g=((u*w*v+x*z*y)/(w*v+z*y).clamp_min(1.e-7))
    return torch.where(ok,g,0.),torch.where(ok,(w*v+z*y)/(1.+two.float()),0.),two
@torch.no_grad()
def aggregate(n,out):
    precision();torch.set_num_threads(2);t=time.monotonic()
    d=out30(n,out);w=charts23(n,'full','23A2');K=T(w['K']);E=T(w['E'])
    a,b,seal=b30(n,'30A1');assert b['charts']==bundle23(n,'23A2')[2]
    with np.load(verified28(n,'28C7','full.npz')) as q:
        init=T(q['z_init'])*1000.
        np.testing.assert_array_equal(q['ids'],w['ids'])
    assert init.shape==(3,H,W)
    rows=[];files={};stats=[]
    for i in range(3):
        edges={}
        for j in [q for q in range(3) if q!=i]:
            P=transform(K[i],E[i],K[j],E[j],H,W)
            bins={}
            for s in LEVELS:
                for h in DEPTHS:
                    z,v,wt,slope=evidence(n,i,j,s,h,P)
                    z0,v0,w0=z[0],v[0],wt[0]
                    bins[s,h,'base']=(z0,v0,w0)
                    for scale,tol in [('tight',.35),('axis',.80)]:
                        zm,nm,wm,spread=cluster(z,v,wt,(tol/slope.clamp_min(.005)).clamp(.4,15.))
                        bins[s,h,scale]=zm,nm>=5,wm/(1.+(spread/3.)**2)
                    bins[s,h,'avg']=((z*v).sum(0)/v.sum(0).clamp_min(1),v.sum(0)>=5,wt.sum(0)/v.sum(0).clamp_min(1))
                    bins[s,h,'single']=(z0,v0&(nm>=5),w0)
                    bins[s,h,'mirror']=(z[1],v[1],wt[1])
                    stats.append(dict(scan=n,i=i,j=j,scale=s,h=h,native=int(v0.sum()),cluster=int((nm>=5).sum()),
                        discrep=int((v0&(nm>=5)&((z0-zm).abs()>5.)).sum()),new=int((~v0&(nm>=5)).sum())))
            for m in ['base','axis','tight','avg','single','mirror']:
                # Average two scales for a given plane only if within 5mm.
                group=[]
                for h in DEPTHS:
                    p,q=[bins[s,h,m] for s in LEVELS]
                    z,w,two=combine([p,q],False)
                    group.append((z,z>0,w*(.5+.5*two.float())))
                edges[j,m]=infervotes(*zip(*group))
                edges[j,m+'2']=infervotes(*zip(*(bins[2,h,m] for h in DEPTHS)))
                edges[j,m+'1']=infervotes(*zip(*(bins[1,h,m] for h in DEPTHS)))
            edges[j,'raw']=bins[2,0,'base']
            edges[j,'central']=bins[2,900,'base']
            edges[j,'rawaxis']=bins[2,0,'axis']
            edges[j,'centralaxis']=bins[2,900,'axis']
            print('EDGE',n,i,j,len(edges),round(time.monotonic()-t,1),flush=True)
        outdata={}
        for m in sorted(set(x[1] for x in edges)):
            Z,W1,V=combine([edges[j,m] for j in range(3) if i!=j],False)
            assert torch.isfinite(Z).all() and torch.isfinite(W1).all()
            outdata['z_'+m]=Z.cpu().numpy();outdata['w_'+m]=W1.cpu().numpy();outdata['both_'+m]=V.cpu().numpy()
            for a,r in [('both',V),('one',(Z>0)&~V),('any',Z>0)]:
                e=(Z-init[i]).abs()
                rows.append(dict(scan=n,origin=int(IDS[i]),method=m,mode=a,accepted=int(r.sum()),
                    within5=int((r&(e<=5.)).sum()),over20=int((r&(e>20.)).sum()),missing=int((r&(init[i]<=0)).sum()),
                    median=float(e[r].median()) if r.any() else None))
        f=f'camera{i}.npz';io.npz_atomic(d/f,**outdata);files[f]=io.sha(d/f)
        table(d/'coverage.csv',rows);table(d/'gates.csv',stats)
        io.put(d/'progress.json',dict(scan=n,files=files,stage=i,seconds=time.monotonic()-t))
        print('SEALED_CAMERA',n,i,len(rows),round(time.monotonic()-t,2),flush=True)
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,files=files,input=seal,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),len(stats),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    p.add_argument('--out',default='30A2');a=p.parse_args()
    for n in a.scan:aggregate(n,a.out)
