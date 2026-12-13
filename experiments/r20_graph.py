"""20C1. Exact contact motion, Jacobians and finite displacement support on real input charts."""
from .r20_move import *
from .r7_mesh import reproject
from .r17_arc import to
from .r18_exact import geometry
def dot(a,b):return (a*b).sum(-1)
def unit(x):return x/torch.linalg.norm(x,dim=-1,keepdim=True).clamp_min(1.e-20)
def normal(p):
    return unit(torch.linalg.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]))
def intersection(x,p,c):
    # All positions in mm. x is a point per source, p a world-space triangle on target.
    n=normal(p);d=x-c
    den=dot(n,d);safe=torch.where(den.abs()<1.e-9,torch.ones_like(den),den)
    u=dot(n,p[:,0]-c)/safe
    hit=c+u[:,None]*d
    a,b,t=p[:,1]-p[:,0],p[:,2]-p[:,0],hit-p[:,0]
    w=torch.linalg.cross(a,b);den2=dot(w,w)
    r=dot(torch.linalg.cross(t,b),w)/den2.clamp_min(1.e-20)
    s=dot(torch.linalg.cross(a,t),w)/den2.clamp_min(1.e-20)
    beta=torch.stack((1.-r-s,r,s),-1)
    valid=(den.abs()>1.e-8)&(den2>1.e-14)&(u>0)&(beta.amin(1)>-1.e-6)
    return hit,beta,valid
def terms(x,p,c,d,f):
    hit,w,valid=intersection(x,p,c)
    n=normal(p);n=torch.where((dot(n,x-c)<0)[:,None],-n,n)
    jac=torch.cat((dot(d,n)[:,None],-dot(f,n[:,None])*w),dim=1)
    r=dot(n,x-hit)
    return w,valid,n,jac,r
def exact(x,p,c,d,f,n,v):
    a=x+d*v[:,:1];b=p+f*v[:,1:,None]
    hit,w,ok=intersection(a,b,c)
    return dot(n,a-hit),ok
def test():
    c=torch.zeros(3,dtype=torch.float64,device='cuda')
    p=to(np.array([[[-2.,-1.,500.],[2.,-1.,500.],[0.,2.,500.]]]))
    x=to(np.array([[0.,0.,501.]]));d=to(np.array([[.1,0.,1.]]));f=p/500.
    w,ok,n,J,r=terms(x,p,c,d,f)
    assert bool(ok.all()) and float((w-1./3.).abs().max())<1.e-9 and abs(float(r)-1.)<1.e-10
    assert float((J-to(np.array([[1.,-1./3.,-1./3.,-1./3.]]))).abs().max())<1.e-9
    z,v=exact(x,p,c,d,f,n,to(np.ones((1,4))))
    assert bool(v.all()) and abs(float(z)-1.)<1.e-8
    return True
def assets(n,src):
    root=folder('R20');key=f'scan{n}';d=root/src/key
    sig=root/('6F'+src)/'frozen.json';a=io.read(d/'sealed.json')
    assert io.read(sig)[key]==a['bank']
    X,T=original(a['bank']['x_pair_mix'])
    L=0;M=0;charts=[];D=[];temps={s:[] for s in ['one','flat','slope','joint']}
    for j in IDS:
        v=readmap(n,j);x,f=grid_mesh(v,v['direct'])
        uv,_,ok=reproject(v,x);assert ok.all()
        i,k=uv.T
        C=(-v['w2c'][:3,:3].astype(float).T@v['w2c'][:3,3].astype(float))
        ray=np.c_[i,k,np.ones(len(i))]@np.linalg.inv(v['K'].astype(float)).T@v['w2c'][:3,:3].astype(float)
        end=L+len(x);stop=M+len(f)
        assert np.array_equal(T[M:stop]-L,f)
        np.testing.assert_allclose(np.cross(X[L:end]-C,ray),0.,atol=1.e-7)
        charts.append(dict(cam=j,begin=L,end=end,face=M,stop=stop,center=C,axis=v['w2c'][2,:3].astype(float)))
        name=f'cam{j}.npz'
        with np.load(io.verified(d/name,a['files'][name])) as w:
            for k0 in temps:temps[k0].append(w[k0][k,i])
        D.append(ray);L=end;M=stop
    assert T[M:].min()>=L
    fields={k:np.concatenate(v).astype('f8') for k,v in temps.items()};D=np.concatenate(D)
    for k in ['one','slope']:
        Y,F0=original(a['bank'][k]);assert np.array_equal(F0,T)
        np.testing.assert_allclose(X[:L]+D*fields[k][:,None]*.001,Y[:L],rtol=0.,atol=1.e-9)
    return X,T,L,M,D,fields,charts,io.sha(sig),io.sha(d/'sealed.json')
def to_target(source,center,axis,tree):
    u=source-center
    t=u@axis
    assert (t>0.).all()
    R=np.c_[np.broadcast_to(center,u.shape),u/t[:,None]].astype('f4')
    z,g,_=io.cast(tree,R,2)
    return z,g,(t-z)*1000.
def contact(n,s,t,X,T,P,D,prop,S,S1,rows):
    a,b=s['begin'],s['end'];C=t['center'];axis=t['axis'];o=t['face'];tag=s['cam'],t['cam']
    z,idx,ax=to_target(X[a:b],C,axis,S);valid=np.flatnonzero((abs(ax)<=6.)&(idx>=0))
    tri=T[o+idx[valid]]
    x=P[to(valid+a)];p=P[to(tri).long()];d=D[to(valid+a)];f=D[to(tri).long()];c=to(C*1000.)
    w,hit,N,J,r=terms(x,p,c,d,f)
    keep=hit&(dot(N,unit(d))>.25)&(dot(N,unit(x-c))>.25)
    ids=valid[keep.cpu().numpy()];ii=idx[ids]
    x,p,d,f,N,J,r,w=[a[keep] for a in (x,p,d,f,N,J,r,w)]
    assert len(x)>0 and torch.allclose(J[:,1:].sum(1),-dot(N,(f*w[:,:,None]).sum(1)))
    I=np.c_[a+ids,T[o+ii]].astype('i4');q=to(I).long()
    step=.0001
    err=[]
    for j in range(4):
        h=torch.zeros_like(J);h[:,j]=step
        g=(exact(x,p,c,d,f,N,h)[0]-exact(x,p,c,d,f,N,-h)[0])/(2*step)
        err.append(float((g-J[:,j]).abs().max()))
    assert max(err)<2.e-5,err
    for key in ['one','slope']:
        v=prop[key][q]
        for u in [.1,1.]:
            val,ok=exact(x,p,c,d,f,N,v*u)
            e=(val-r-u*dot(J,v)).abs()
            rec=dict(scan=n,source=tag[0],target=tag[1],arm=key,scale=u,count=b-a,hit=int((idx>=0).sum()),near=len(valid),
                 kept=len(ids),jacerror=max(err),original=float(r.abs().mean()),linear=float((r+u*dot(J,v)).abs().mean()),
                 same=int(ok.sum()),mean=float(e[ok].mean()),q95=float(torch.quantile(e[ok],.95)),bad=int((ok&(e>.1)).sum()),
                 rehit=None,lost=None,shifted=None,actual=None,far=None)
            if u==1.:
                y=(x+d*v[:,:1]).cpu().numpy()*.001
                fresh,fi,gap=to_target(y,C,axis,S1[key]);m=fi>=0
                rec.update(rehit=int((fi==ii).sum()),lost=int((~m).sum()),shifted=int((m&(fi!=ii)).sum()),
                     actual=float(np.mean(abs(gap[m]))),far=int((m&(abs(gap)>6.)).sum()))
            rows.append(rec)
    return dict(index=I,jac=J.cpu().numpy(),residual=r.cpu().numpy(),weight=w.cpu().numpy(),face=(o+ii).astype('i4'))
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);st=time.monotonic();d=folder('R20')/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    test();X,T,L,M,rays,field,charts,h,h0=assets(n,src)
    P=to(X[:L]*1000.);D=to(rays);prop={k:to(v) for k,v in field.items()}
    cells=to(T[:M]).long();a=cells.flatten();b=cells.roll(1,1).flatten()
    v=torch.unique(torch.minimum(a,b)*L+torch.maximum(a,b))
    edge=torch.stack((v//L,v%L),dim=1)
    assert not (edge[:,0]==edge[:,1]).any()
    arrays=dict(direction=rays,edge=edge.int().cpu().numpy(),**field)
    files={};rows=[];parts=[];off=0
    def save(name,**kw):
        io.npz_atomic(d/name,**kw);files[name]=io.sha(d/name);io.put(d/'progress.json',files)
    save('base.npz',**arrays)
    for t in charts:
        a,b=t['begin'],t['end'];f=T[t['face']:t['stop']]-a
        S=geometry(X[a:b],f);S1={k:geometry(X[a:b]+rays[a:b]*field[k][a:b,None]*.001,f) for k in ['one','slope']}
        for s in charts:
            if s['cam']==t['cam']:continue
            V=contact(n,s,t,X,T,P,D,prop,S,S1,rows)
            name=f"contact_{s['cam']}_{t['cam']}.npz"
            save(name,**V)
            parts.append(dict(source=s['cam'],target=t['cam'],file=name,begin=off,end=off+len(V['index'])))
            off=parts[-1]['end'];table(d/'audit.csv',rows)
            print('CONTACT',n,name,len(V['index']),rows[-1]['jacerror'],rows[-1]['rehit'],round(time.monotonic()-st,1),flush=True)
        del S,S1
    files['audit.csv']=io.sha(d/'audit.csv')
    info=[{k:z[k] for k in ['cam','begin','end','face','stop']} for z in charts]
    io.put(d/'sealed.json',dict(scan=n,bank=h,parent=h0,from_stage=src,tests=True,points=L,faces=M,charts=info,
         links=off,inner=len(edge),groups=parts,files=files,code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,L,M,off,len(edge),round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='20B');p.add_argument('--out',default='20C1')
    p.add_argument('--scan',nargs='+',required=True,type=int,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)
