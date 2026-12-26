"""Attribute the exact seed-23 DTU Accuracy numerator back to observed
held ray error categories. Weight each mesh sample once. Report every
unattributed sample and tail, in particular no-GT and obscured points.
"""
from r51_read import *
from experiments import r39_formal as F
from experiments.dtueval_chunked import fingerprint
import r51_read as A
from unittest.mock import patch
VERSION=sha(Path(__file__).resolve())
OUT=J/'results/51Accuracy'
def ground(n,group,pin,pack):
    d=OUT/f'scan{n}/raw'
    master=J/f'results/48B-score/{group}/111/fixed23/scan{n}/K5'
    score=E.A.prove(master)
    tr=R.read(master/'output/dtueval-trace.json')
    assert score['mesh']==pack[n][0]['mesh']
    req=dict(scan=n,pin=pin,source=sha(master/'proof.json'),distance=tr['dist_d2s'])
    if not (d/'verified.json').exists():
        dst=OUT/f'replay-{group}'
        E.A.route(dst,pack,pin)
        saved=[];source=F.Engine.kneighbors
        def observed(engine,query,n_neighbors,return_distance):
            z=source(engine,query,n_neighbors,return_distance)
            y=np.asarray(z[0]);metric=tr['dist_d2s']
            if y.size==int(np.prod(metric['shape'])) and fingerprint(y.reshape(metric['shape']))==metric:
                assert len(query)==y.size
                saved.append((np.ascontiguousarray(query,dtype=np.float64).copy(),y.ravel().copy()))
            return z
        # If the machine stopped between the previous replay and the local seal,
        # re-issue only this scene under a fresh verified replay root.
        if (dst/f'fixed23/scan{n}/K5/proof.json').exists():
            dst=OUT/f'retry-{group}-{os.getpid()}'
            E.A.route(dst,pack,pin)
        with patch.object(F.Engine,'kneighbors',observed):
            s=E.measured(dst,n,pin)
        print('D2S_MATCH',n,len(saved),s['d2s_keep'],score['d2s_keep'],flush=True)
        assert saved and abs(s['d2s_keep']-score['d2s_keep'])<1e-12
        x,dist=saved[0]
        assert x.shape==(len(dist),3) and np.isfinite(x).all()
        # Second check in case multiple consumers requested the same samples.
        assert all(np.array_equal(xx,x) and np.array_equal(ee,dist) for xx,ee in saved)
        with R.produce(d/'queries.npz') as f:np.savez_compressed(f,xyz=x,distance=dist)
        R.seal(d,req,[d/'queries.npz'],accuracy=s['d2s_keep'],samples=len(x))
    proof=R.verify(d,req)
    with np.load(d/'queries.npz') as f:
        x=f['xyz'];dist=f['distance']
    assert fingerprint(dist.reshape(tr['dist_d2s']['shape']))==tr['dist_d2s']
    assert abs(np.mean(dist[dist<20])-proof['accuracy'])<1e-10
    return k.T(x,torch.float64),k.T(dist,torch.float64),sha(d/'verified.json')
def project(x,K,pose):
    K=k.T(K,torch.float64);pose=k.T(pose,torch.float64)
    p=x@pose[:3,:3].T+1000.*pose[:3,3];z=p[:,2]
    uv=((p@K.T)[:,:2]/z.clamp_min(.0001)[:,None]).round().long()
    u,v=uv.T
    ok=(z>0)&(u>=0)&(v>=0)&(u<1600)&(v<1200)
    return ok,(1600*v+u).clamp(0,1919999),z
def decompose(n,group,x,dist,source,src):
    reg=read(ROOT/(group+'-sealed.json'))
    entry=read(ROOT/f'scan{n}/index.json',reg[str(n)])
    req=dict(program=VERSION,source=source,labels=reg[str(n)],field=entry['request']['field'],scan=n,
        protocol='project each exact D2S sample to nearest integer pixel. Give one unit split over views with valid reference and mesh depth agreement <=1mm; sensitivity <=5mm. Unknowns retained. Accuracy keeps distances <20 mm. No tuning.',
        axes=TOLS,association=[1,5])
    d=OUT/f'scan{n}/attribution'
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    assert len(entry['cameras'])==25
    _,w,_=B.inputs(n);scene=Mesh.build(src,w)
    nv=len(x);keys=KEYS+['no_projection','no_truth','not_associated']
    # 25 observations fit into uint8; keep all 3 x 2 tolerance combinations.
    counts=torch.zeros((2,3,len(KEYS),nv),device='cuda',dtype=torch.uint8)
    projected=torch.zeros(nv,device='cuda',dtype=torch.bool);gtok=projected.clone()
    tic=time.monotonic()
    for it,v in enumerate(entry['cameras']):
        data=folder(n,v)
        R.match(data/'verified.json',entry['hashes'][str(v)]);R.verify(data)
        with np.load(data/'camera.npz') as q:
            ok,uv,z=project(x,q['K'],q['E'])
            pix=torch.as_tensor(np.flatnonzero(np.unpackbits(q['valid'])),device='cuda')
            zm=mesh_depth(scene,q['K'],q['E'],pix)
        with np.load(data/'audit.npz') as b:classes=k.T(b['code'],torch.uint8)
        assert len(zm)==classes.shape[1]
        index=torch.full((1920000,),-1,device='cuda',dtype=torch.long);index[pix]=torch.arange(len(pix),device='cuda')
        loc=index[uv];valid=ok&(loc>=0)
        projected|=ok;gtok|=valid
        dz=(z-zm[loc.clamp_min(0)]).abs()
        for j,cutoff in enumerate((1,5)):
            ids=(valid&(dz<=cutoff)).nonzero().flatten()
            for t in range(3):
                az=classes[t,loc[ids]].long()
                counts[j,t,az,ids]+=1
        if not it or (it+1)%10==0:print('PROJECT',n,v,it+1,nv,round(time.monotonic()-tic,1),flush=True)
    good=dist<20;kept=int(good.sum());acc=float(dist[good].mean());rows=[]
    for j,radius in enumerate((1,5)):
        for t,tol in enumerate(TOLS):
            cc=counts[j,t].double()
            den=cc.sum(0);assert den.max()<=25 and (den[~gtok]==0).all()
            assoc=cc/den.clamp_min(1.)
            attrib=torch.cat([assoc,torch.stack([~projected,projected&~gtok,gtok&(den==0)]).double()])
            assert (attrib.sum(0)-1).abs().max()<1.e-12
            stats=attrib@torch.stack([torch.ones_like(dist),good.double(),dist*good,dist,dist.clamp_max(20)]).T
            assert abs(float(stats[:,2].sum()/kept)-acc)<1e-10
            for key,p in zip(keys,stats.cpu().tolist()):
                rows.append(dict(scan=n,tol=tol,radius=radius,cause=key,samples=nv,kept=kept,accuracy=acc,mass=p[0],kept_mass=p[1],share=p[1]/kept,
                        contribution=p[2]/kept,rawContribution=p[3]/nv,cap20Contribution=p[4]/nv))
            if tol==5 and radius==1:
                print('ATTR',n,round(acc,7),round(float(stats[:8,1].sum()/kept),6),*[round(a/kept,7) for a in stats[:,2].tolist()],flush=True)
    R.table(d/'accuracy.csv',rows);R.seal(d,req,[d/'accuracy.csv']);R.verify(d,req)
@torch.no_grad()
def main(group):
    eng.setup();torch.set_num_threads(2)
    pin,pack=E.records(J/'results/48B',group,['111'])
    allrows=[];hashes={}
    for n in sets[group]:
        x,dist,h=ground(n,group,pin,pack['111'])
        decompose(n,group,x,dist,h,pack['111'][n][1])
        d=OUT/f'scan{n}/attribution';R.verify(d);hashes[str(n)]=sha(d/'verified.json')
        allrows+=D.table(d/'accuracy.csv');del x,dist;gc.collect();torch.cuda.empty_cache()
    r=J/f'reports/51Accuracy-{group}'
    R.table(r/'scene.csv',allrows);acc=defaultdict(list);rows=[]
    for p in allrows:acc[(p['tol'],p['radius'],p['cause'])].append(p)
    for (t,rad,key),aa in acc.items():
        assert len(aa)==len(sets[group])
        z=dict(tol=t,radius=rad,cause=key,**{k:mean(float(p[k]) for p in aa) for k in ('accuracy','share','contribution','rawContribution','cap20Contribution')})
        rows.append(z)
        if t=='5' and rad=='1':print('D2S',group,key,*[round(z[k],7) for k in ('accuracy','share','contribution','rawContribution')],flush=True)
    R.table(r/'means.csv',rows);R.seal(r,dict(program=VERSION,scenes=hashes),[r/'means.csv',r/'scene.csv']);R.verify(r)
    print('ACCURACY_COMPLETE',group,sha(r/'verified.json'),flush=True)
if __name__=='__main__':main(sys.argv[1])
