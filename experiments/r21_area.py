"""21D2. Post-freeze surface-area diagnosis. No per-point labels exported."""
from .r21_decisions import *
from .r15_support import loadref,domain,Engine,cKDTree
FIELDS=['area','valid','good','bad','oldgood','oldbad','oldout','turned_bad','stayed_bad','unknown_bad',
        'became_good','valid_sum20','valid_bad10','bothvalid','went_out','origin_sum20','overlap_gain']
def proof(Z,d):
    assert abs(float((Z[:,1]-Z[:,2]-Z[:,3]).abs().max()))<1.e-4
    assert abs(float((Z[:,0]-Z[:,4:7].sum(1)).abs().max()))<1.e-4
    assert abs(float((Z[:,3]-Z[:,7:10].sum(1)).abs().max()))<1.e-4
    assert bool(((Z[:,1]-Z[:,0])<1.e-4).all())
def features(valid,D,k,m):
    V=valid.reshape(m,3,33);E=D.reshape(m,3,33)
    vx=V[:,:,0:1];dx=E[:,:,0:1];gx=vx&(dx<=5.);bx=vx&~gx
    r=slice(1+16*k,17+16*k)
    v=V[:,:,r];e=E[:,:,r];good=v&(e<=5.);bad=v&~good;both=v&vx
    coeff=to(np.array([5./18,4./9,5./18]))[None,:,None]
    scores=[torch.ones_like(v),v,good,bad,gx,bx,~vx,gx&bad,bx&bad,~vx&bad,bx&good,v*e.clamp_max(20),v&(e>10),
            both,vx&~v,vx*dx.clamp_max(20),both*(dx.clamp_max(20)-e.clamp_max(20))]
    assert len(FIELDS)==len(scores)
    return torch.stack([((b*coeff).sum(1)).expand(-1,16) for b in scores],dim=2)
def prepare(n,src,tag,p):
    arms={k:{name:np.full(len(p['ids']),w) for name,(kind,w) in STATIC.items() if k==kind and w>0} for k in KINDS}
    source={}
    for lab in src:
        w,a,info=decisions(n,lab);assert a['pool']==tag
        for key,kind in a['arms'].items():
            assert key not in arms[kind]
            arms[kind][key]=w[key]
        source[lab]=info
    return arms,source
def run(n,src,out,chunk):
    torch.set_num_threads(2);st=time.monotonic()
    d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    (X,F),p,tag,h=load21(n);arms,source=prepare(n,src,h,p)
    obs,plane,cloud,_,sig=loadref(n);gpu=Engine('cuda',d).fit(cloud);cpu=cKDTree(cloud)
    weights=[5/18,4/9,5/18];fractions=np.array([1.-np.sqrt(3./5.),1.,1.+np.sqrt(3./5.)])*.5
    assert all(abs((fractions**i@np.asarray(weights))-1./(i+1))<1.e-12 for i in range(6))
    offsets=(np.arange(16)+.5)*.25;starts=to(np.arange(16)*.25)
    totals={k:torch.zeros((3,len(a),len(FIELDS)),dtype=torch.float64,device='cuda') for k,a in arms.items()}
    width={k:np.stack(list(a.values())) for k,a in arms.items()}
    count=0;worst=0.;slabs=[];up=0
    for start in range(0,len(p['ids']),chunk):
        s=slice(start,start+chunk);ij=p['ids'][s];a=X[ij[:,0]]*1000.;b=X[ij[:,1]]*1000.;m=len(a)
        v=a[:,None,:]+(b-a)[:,None,:]*fractions[None,:,None]
        y=np.empty((m,3,33,3),np.float64);y[:,:,0,:]=v
        for i,k in enumerate(KINDS):
            y[:,:,1+16*i:17+16*i,:]=v[:,:,None,:]+p[k][s,None,None,:]*offsets[None,None,:,None]
        pts=y.reshape(-1,3);count+=len(pts)
        dist=gpu.kneighbors(pts,1,True)[0][:,0]
        sub=np.arange(0,len(pts),1997);err=float(abs(cpu.query(pts[sub])[0]-dist[sub]).max())
        assert err<1.e-7;worst=max(worst,err)
        valid=np.concatenate([np.logical_and(*domain(pts[u:u+262144],obs,plane)) for u in range(0,len(pts),262144)])
        vv=to(valid);dd=to(dist)
        ids=to(p['source'][s]);length=to(p['length'][s])
        for j,k in enumerate(KINDS):
            features_k=features(vv,dd,j,m)
            for i in range(3):
                keep=(ids==i)
                if not bool(keep.any()):continue
                w=to(np.ascontiguousarray(width[k][:,s]))[:,keep].double()
                area=length[keep][None,:,None]*(w[:,:,None]-starts[None,None,:]).clamp(0.,.25)
                local=features_k[keep].reshape(-1,len(FIELDS))
                z=area.reshape(len(w),-1)@local
                proof(z,d);totals[k][i]+=z
                slab=(features_k[keep]*length[keep,None,None]*.25).sum(0)
                slabs.append((k,i,slab.cpu().numpy()))
        outrows=[]
        for k,r in totals.items():
            for i,row in enumerate(r.cpu().numpy()):
                for key,values in zip(arms[k],row):
                    outrows.append(dict(scan=n,kind=k,arm=key,source=i,**dict(zip(FIELDS,values.tolist()))))
        table(d/'area.csv',outrows)
        profile=[]
        for k in KINDS:
            for i in range(3):
                values=[v for kind,o,v in slabs if k==kind and o==i]
                if not values:continue
                for pos,z in zip(offsets,np.stack(values).sum(0)):
                    profile.append(dict(scan=n,kind=k,position=pos,source=i,**dict(zip(FIELDS,z.tolist()))))
        table(d/'profile.csv',profile)
        up+=m;io.put(d/'progress.json',dict(points=count,scanned=up,edges=len(p['ids']),seconds=time.monotonic()-st))
        print('SLAB',n,up,len(p['ids']),err,round(time.monotonic()-st,2),flush=True)
        del pts,y,dist,vv,dd,features_k
    assert count==99*len(p['ids'])
    for k in KINDS:
        expected=width[k]@p['length']
        np.testing.assert_allclose(totals[k][:,:,0].sum(0).cpu().numpy(),expected,atol=1.e-4,rtol=1.e-9)
    io.put(d/'sealed.json',dict(scan=n,source=source,pool=h,code=io.sha(Path(__file__)),truth=sig,
        fraction=fractions.tolist(),weights=weights,position=offsets.tolist(),queries=count,cpu_error=worst,
        files={f:io.sha(d/f) for f in ['area.csv','profile.csv','knn-cost.json']},seconds=time.monotonic()-st))
    print('DONE',n,len(outrows),len(profile),count,worst,round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--out',default='21D2');q.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    q.add_argument('--src',nargs='+',default=['21C3b','21C2b']);q.add_argument('--chunk',default=65536,type=int)
    a=q.parse_args()
    for n in a.scan:run(n,a.src,a.out,a.chunk)
