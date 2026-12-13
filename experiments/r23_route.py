"""23C1. Lock matched-pair inquiries before any additional photograph is decoded.
A state is tested by rendering an RGB observation, executing the same inverse problem
as used for a real camera, and rendering the result from four other virtual cameras.
"""
from .r23_state import *
from .r23_select import minimum
from .r23_pool import PAIRS,TARGETS,geometry,calib
import hashlib
WORLDS=('unchanged','first','alternative')
PROB=(.5,.25,.25)
METHODS=('risk20','risk200','net5','optimistic','source','coverage','texture','parallax','color','depth','random')
def smooth(value,good,z):
    # Preserve no-evidence sites and suppress taps across discontinuities.
    a=good.float();x=a*value
    for i,j in ((1,0),(0,1),(-1,0),(0,-1)):
        h=good.roll((i,j),(-2,-1))&(abs(z-z.roll((i,j),(-2,-1)))<.004)
        if i:h[...,0 if i==1 else -1,:]=False
        if j:h[...,0 if j==1 else -1]=False
        x=x+.35*h*value.roll((i,j),(-2,-1));a=a+.35*h
    return torch.where(good,x/a.clamp_min(.01),0.)
def surfaces(n,Z,z0,zref,d,q):
    worlds={'unchanged':z0};first=[];second=[];rows=[]
    for i,a in enumerate(IDS):
        f=f'proposals{a}.npz'
        with np.load(io.verified(d/f,q['files'][f])) as p:
            b={x[4:]:T(p[x]) for x in p.files if x.startswith('raw_')}
        good=(b['valid']>0)&(b['cost']<.35)
        alt=good&(b['alt']>0)&(b['cost']+b['margin']<.40)
        assert ((b['second']-b['first']).abs()[alt]>=5.999).all()
        ref=(zref[i]-z0[i])*1000
        off=(Z[i]-z0[i])*1000
        u=torch.where(good,b['first']+off,ref).clamp(-12,12)
        v=torch.where(alt,b['second']+off,ref).clamp(-12,12)
        ok=torch.ones_like(good)
        u=smooth(u,ok,z0[i]);v=smooth(v,ok,z0[i])
        first.append(u);second.append(v)
        rows.append(dict(scan=n,view=a,first=int(good.sum()),alt=int(alt.sum()),final_sep6=int(((v-u).abs()>=6).sum()),
            first_mm=float(u.abs().mean()),alt_mm=float(v.abs().mean())))
    for k,x in zip(WORLDS[1:],(first,second)):
        m=torch.stack(x);assert m.abs().max()<12.001
        worlds[k]=z0+.001*m
    return worlds,rows
def build(w,z):
    rgb=T(w['rgb'])/255.
    G=fuse([form(z[i],w['K'][i],w['E'][i],rgb[i])[0] for i in range(3)])
    assert len(G[0])==3*H*W
    return G
def initial(n,src):
    w,Z,K,E,raw=source(n);s=charts23(n,'full',src)
    for k in ('K','E','ids','rgb'):np.testing.assert_array_equal(w[k],s[k])
    z0=T(s['Z']['half']);d,q,h=bundle23(n,src)
    G=build(w,z0);assert digest(G)==q['states']['full_half']['state']
    for i,v in enumerate(IDS):
        k,e=calib(n,v)
        np.testing.assert_allclose(k,w['K'][i],atol=.0002,rtol=.00001)
        np.testing.assert_allclose(e,w['E'][i],atol=.0002,rtol=.00001)
    a=[sampler(x,xy(H,W)/SCALE) for x in raw]
    return w,Z,K,E,a,z0,G,d,q,h
def proxies(w):
    r=[]
    for i,j in [(0,-1),(0,1),(1,-1),(1,1)]:
        e=w['E'][1].copy();e[i,3]-=.055*j
        r.append(calibration(w['K'][1],e,H,W))
    return r
def observer(w,K,E,z0,cam,o):
    k,e=cam
    P=[transform(K[i],E[i],T(k),T(e),H,W) for i in range(3)]
    m=[];sens=[]
    for i,p in enumerate(P):
        uv,t=warp(p,z0[i])
        gap=(sampler(o['depth'],uv)-t)*1000
        valid=(uv>=0).all(-1)&(uv<=T([W-1,H-1])).all(-1)&(t>.01)&(sampler(o['alpha'],uv)>=.5)&(gap.abs()<=12.)
        u2,_=warp(p,z0[i]+.006)
        sens.append(float(((u2-uv).norm(dim=-1)*valid).mean()))
        m.append(valid)
    return P,m,np.mean(sens)
def reader(a,b,z0,P,m):
    r=[];info=[]
    for i,pr in enumerate(P):
        c,_,_=volume(a[i],b,z0[i],pr,steps=STEPS[24:41],scale=1.)
        x=F.pad(c.float(),(0,0,0,0,24,24),value=255.)
        v,book=minimum(x/254.+.02*(T(STEPS)[:,None,None]/6.)**2,x<255.,12.)
        ok=m[i]&(x[32]<255)&book['valid']&book['alt']&(book['cost']<.3)&(book['improve']>.02)&(book['margin']>.025)
        u=.5*smooth(v,ok,z0[i])
        assert (u[~ok]==0).all() and u.abs().max()<6.001
        r.append(u)
        info.append(dict(view=int(IDS[i]),common=int(m[i].sum()),valid=int((m[i]&(x[32]<255)).sum()),
                accepted=int(ok.sum()),mean_move=float(u.abs().mean()),neg=int((u< -1.).sum()),pos=int((u>1.).sum())))
    return torch.stack(r),info
def view(G,r):
    o=render(r,*G);return o['depth'],(o['alpha']>=.5)&(o['depth']>.01)&o['depth'].isfinite()
def measure(A,Y):
    D=[]
    for (x,ok),(y,mask) in zip(A,Y):
        e=torch.where(ok,(x-y).abs()*1000.,200.)[mask]
        D.append(torch.stack((e.clamp_max(20).mean(),e.clamp_max(200).mean(),(e>5).float().mean())))
    return torch.stack(D).mean(0)
def gray(o):
    return (o['rgb']*T([.299,.587,.114])).sum(-1).clamp(0,1).contiguous()
def checksum(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()
def pick(n,rows):
    out=[]
    for j,(v,w) in enumerate(PAIRS):
        assert (rows[2*j]['cam'],rows[2*j+1]['cam'])==(v,w)
        for k in METHODS:
            a,b=[r[k] for r in rows[2*j:2*j+2]]
            assert np.isfinite(a) and np.isfinite(b)
            best=v if a>=b else w
            out.append(dict(scan=n,pair=j,u=v,v=w,method=k,score_u=a,score_v=b,choice=best,
                optional=(best if max(a,b)>0 else -1) if k in METHODS[:5] else best))
    return out
@torch.no_grad()
def run(n,out,src):
    precision();torch.set_num_threads(2);t=time.monotonic()
    d=output(n,out)
    w,Z,K,E,a,z0,G,s,q,h=initial(n,src)
    states,numbers=surfaces(n,Z,z0,T(w['Z']['c3']),s,q)
    table(d/'population.csv',numbers)
    Gs={k:(G if k=='unchanged' else build(w,z)) for k,z in states.items()}
    hashes={k:digest(g) for k,g in Gs.items()}
    R=proxies(w)
    Y={k:[view(g,r) for r in R] for k,g in Gs.items()}
    initial_risk={k:measure(Y['unchanged'],y) for k,y in Y.items()}
    assert initial_risk['unchanged'].abs().max()==0.
    rows=[];stats=[];reads=[];files=['population.csv']
    rng=np.random.default_rng(601+n)
    for j,v in enumerate(TARGETS):
        cam=calib(n,v);r=calibration(*cam,H,W)
        curr=render(r,*G)
        P,m,p=observer(w,K,E,z0,cam,curr)
        g0=gray(curr);ok=(curr['alpha']>=.5)&(curr['depth']>.01)
        gx,gy=torch.gradient(g0)
        variation=((gx.square()+gy.square()).sqrt()*ok).mean()
        rating=dict.fromkeys(METHODS,0.)
        rating.update(coverage=float(ok.float().mean()),texture=float(variation),parallax=float(p),random=float(rng.uniform()))
        moves={}
        for k,beta in zip(WORLDS,PROB):
            query=curr if k=='unchanged' else render(r,*Gs[k])
            b=gray(query)
            u,info=reader(a,b,z0,P,m)
            for row in info:reads.append(dict(scan=n,cam=v,world=k,**row))
            z=z0+.001*u
            moves[k]=u.cpu().numpy()
            candidate=build(w,z)
            update=measure([view(candidate,o) for o in R],Y[k])
            delta=initial_risk[k]-update
            effects=dict(zip(('risk20','risk200','net5'),delta.tolist()))
            effects['source']=float((((z0-states[k]).abs()-(z-states[k]).abs())*1000).mean())
            effects['optimistic']=effects['risk20'] if k!='unchanged' else 0.
            effects['color']=float((g0-b).abs().mean())
            same=ok&(query['alpha']>=.5)&(query['depth']>.01)
            effects['depth']=float(torch.where(same,((curr['depth']-query['depth']).abs()*1000).clamp_max(20),0.).mean())
            for key in effects:rating[key]+=beta*effects[key]
            stats.append(dict(scan=n,cam=v,world=k,weight=beta,before=float(initial_risk[k][0]),after=float(update[0]),
                 move=float(u.abs().mean()),accepted=sum(r1['accepted'] for r1 in info),image=checksum(b),action=checksum(u),**effects))
            del candidate
        f=f'actions{v}.npz';io.npz_atomic(d/f,**moves);files.append(f)
        rows.append(dict(scan=n,pair=j//2,cam=v,**rating))
        for tag,records in [('scores',rows),('trials',stats),('reads',reads)]:table(d/(tag+'.csv'),records)
        io.put(d/'progress.json',dict(scan=n,cam=v,world=hashes,src=h))
        print('LOCK',n,v,round(rating['risk20'],6),round(rating['source'],6),round(time.monotonic()-t,2),flush=True)
    choices=pick(n,rows);table(d/'choices.csv',choices)
    files+=['scores.csv','trials.csv','reads.csv','choices.csv']
    io.put(d/'sealed.json',dict(scan=n,source=src,base=h,states=hashes,code=io.sha(Path(__file__)),files={f:io.sha(d/f) for f in files},
        targets=list(TARGETS),seed=601+n,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(choices),[q['optional'] for q in choices if q['method']=='risk20'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',default='23A2');p.add_argument('--out',default='23C1')
    a=p.parse_args()
    for n in a.scan:run(n,a.out,a.src)
