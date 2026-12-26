"""56C. Common scanner support across solver, opacity and export.
Post-seal only. These fixed-point, vertex-only diagnostics are NOT DTU CD.
"""
import sys,gc,torch,numpy as np
from pathlib import Path
from scipy.io import loadmat
import r52_ms_rays as Y
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,parent,load,PIN
from experiments.r6_dtu_nvrtc import Engine
from experiments import r7_mesh as grid
P=sha(Path(__file__).resolve());OUT=J/'reports/56Stage'/P[:12]
CA='9755300d15e22d058ab23073f5a324adcf2c7c4a11f1fe6206a99832f0f23714'
MULT='87714596569a8f42289cf95e5113c64d08c22885c14f5d50599ef7b728e8d7ff'
def parts(pts,zone,w,lab,chart):
    masks=[];hits=[];edges=[]
    for i,(K,ext,y) in enumerate(zip(zone.K,zone.E,zone.refs)):
        mat=k.T(w['K'][i],torch.float64)
        x=pts@ext[:3,:3].double().T+1000.*ext[:3,3].double()
        z=x[:,2]
        def pix(m,width,height):
            uv=(x@m.T)[:,:2]/z[:,None].clamp_min(.001)
            inside=(z>0)&(uv.amin(1)>=0)&(uv[:,0]<width-1)&(uv[:,1]<height-1)
            u,v=uv.round().long().T
            return inside,v.clamp(0,height-1),u.clamp(0,width-1)
        ok,r,c=pix(K.double(),1600,1200)
        full=y[r,c]
        inside,v,u=pix(mat,672,504)
        small=chart[i,v,u]
        visible=inside & ok & (full>0) & ((z-full).abs()<=5)
        valid=visible & (small>0)&((z-small).abs()<=5)
        hits.append(valid)
        masks.append(torch.stack([t[i,v,u]&valid for t in [lab['reliable'],lab['weak']]]))
        edges.append(lab['edge'][i,v,u]&valid)
    r,w=torch.stack(masks).any(0);a=torch.stack(hits).any(0);edge=torch.stack(edges).any(0)
    q=dict(whole=torch.ones_like(r),reliable=r&~w,weak=w&~r,both=r&w,other=a&~(r|w),no_match=~a)
    assert torch.stack(list(q.values())[1:]).int().sum(0).eq(1).all()
    return dict(**q,weak_edge=q['weak']&edge,weak_smooth=q['weak']&~edge,any_reliable=r,any_weak=w)

def scan(n,p,req,engine):
    if (p/'verified.json').exists():R.verify(p,req);return
    R.put(p/'request.json',req)
    _,w,h=B.inputs(n);lab=Y.labels(n,w);zone=X.geo.Zones(n)
    truth,dirs,c,hashes=X.profiles(n,w)
    fs=[X.E.dataset(n)/t for t in X.E.gtlist(n)]
    ground=X.E.ground(n);assert all(sha(f)==ground[t] for f,t in zip(fs,X.E.gtlist(n)))
    plane=loadmat(fs[1])['P'].reshape(4)
    pts=np.asarray(X.o.io.read_point_cloud(str(fs[2])).points).copy()
    idx=np.flatnonzero(pts@plane[:3]+plane[3]>0.)
    take=np.random.default_rng(56000+n).choice(idx,min(len(idx),200000),replace=False)
    q=pts[take];del pts
    masks=parts(T(q,torch.float64),zone,w,lab,T(truth,torch.float64))
    masks={a:k.arr(b).astype(bool) for a,b in masks.items()}
    assert masks['whole'].sum()==len(q)
    vis=truth>0
    charts=dict(whole=np.ones_like(truth[vis],dtype=bool))
    charts.update({a:k.arr(b)[vis].astype(bool) for a,b in lab.items()})
    R.put(p/'reference.json',dict(ground=ground,source=hashes,chosen=k.rawsha(take),n=len(q),above=len(idx)))
    tags=[(J/'results/R56B',MULT,['Bare','Mass','Shape','Exact']),(A.ROOT,PIN,['C','U70']),(J/'results/R56A',CA,['CA'])]
    bank={};rows=[];locks={};log=[]
    def measure(stage,t,dist,groups,size):
        if t=='Bare':bank[stage]=dist.copy()
        assert np.min(dist)>=0.
        for key,mask in groups.items():
            if not mask.any():continue
            x=dist[mask];b=bank[stage][mask];keep=(x<20.)
            avg=lambda a:float(a.mean())
            rows.append(dict(scan=n,stage=stage,tag=t,part=key,count=len(x),size=size,rate=avg(mask),
                L20=avg(np.minimum(x,20)),retained=avg(x[keep]) if keep.any() else 20.,over=100*avg(~keep),
                hit1=100*avg(x<=1),hit5=100*avg(x<=5),gain=avg(np.minimum(b,20)-np.minimum(x,20)),
                save1=100*avg((x<=1)&(b>1)),hurt1=100*avg((x>1)&(b<=1)),
                save5=100*avg((x<=5)&(b>5)),hurt5=100*avg((x>5)&(b<=5))))
    for root,pin,names in tags:
        d=root/f'scan{n}';proof=read(d/'sealed.json',read(root/'dev-sealed.json',pin)[str(n)])
        assert proof['request']['front']==h
        for t in names:
            path=d/t;locks[t]=proof['cells'][t]
            R.match(path/'verified.json',locks[t]);R.verify(path)
            if root==A.ROOT:
                z0=d/('stereo-'+t);R.match(z0/'verified.json',proof['stereo'][t]);R.verify(z0)
                data=load(z0/'update.npz')
            else:
                f=t+'-state.npz';data=load(R.match(d/f,proof['tables'][f]))
            assert B.sig(data)==R.verify(path)['request']['data']
            for stage in ['solver','median','vertex']:
                if stage!='vertex':
                    a=data if stage=='solver' else load(path/'median.npz')
                    z=a['z'].astype('f8')*1000.;ok=(z>10)&np.isfinite(z)
                    assert z.shape==truth.shape
                    xyz=(z[...,None]*dirs+c)[ok]
                    measure(stage+'Z',t,np.where(ok,abs(z-truth),np.inf)[vis],charts,len(xyz))
                else:
                    mesh=X.o.io.read_triangle_mesh(str(path/'surface.ply'))
                    expected,faces=grid.merge(k.grid(w,a['z']))
                    assert np.array_equal(np.asarray(mesh.vertices),expected)
                    assert np.array_equal(np.asarray(mesh.triangles),faces)
                    xyz=expected.astype('f8')*1000.
                    assert len(xyz)>0 and np.isfinite(xyz).all()
                dist=engine.device.query(np.ascontiguousarray(xyz,dtype=np.float64),q,cutoff=float('inf')).reshape(-1)
                assert np.isfinite(dist).all() and len(dist)==len(q)
                assert np.median(dist)<20.,(n,t,stage,np.median(dist))
                check=X.cKDTree(xyz).query(q[:512],workers=3)[0]
                error=float(abs(check-dist[:512]).max());assert error<1.e-6
                log.append(dict(scan=n,stage=stage,tag=t,size=len(xyz),error=error,hash=k.rawsha(dist)))
                measure(stage,t,dist,masks,len(xyz))
            print('STAGE',n,t,[(r['stage'],round(r['L20'],5)) for r in rows if r['tag']==t and r['part']=='whole'],flush=True)
    R.table(p/'stages.csv',rows);R.table(p/'checks.csv',log);R.put(p/'locks.json',locks)
    R.seal(p,req,B.allfiles(p));R.verify(p,req)
@torch.no_grad()
def main():
    assert __debug__ and sys.argv[1:]==['audit']
    eng.setup();k.precise();torch.set_num_threads(2)
    out=J/'cache'/('56stage-'+P[:12]);out.mkdir(parents=True,exist_ok=True)
    engine=Engine('cuda',out)
    locks={};rows=[]
    for n in S.DEV:
        p=OUT/f'scan{n}'
        scan(n,p,dict(scan=n,code=P,dev=PIN,swap=CA,split=MULT,ray=Y.PROG),engine)
        locks[str(n)]=sha(p/'verified.json');rows+=S.A.table(p/'stages.csv')
        gc.collect();torch.cuda.empty_cache()
    fields=[k for k in rows[0] if k not in ['stage','tag','part','scan']]
    avg=S.summaries(rows,['stage','tag','part'],fields);d=OUT/'summary'
    for name,cols in [('avg','L20 retained over hit1 hit5 gain'),('events','rate size save1 hurt1 save5 hurt5')]:
        S.compact(d/'short',name,('stage tag part '+cols).split(),avg,7)
    S.record(d,dict(code=P,source=locks,metric='Z stages on valid source truth. Others fixed plane-positive scanner to unsampled predictions. Gains vs Bare. Equal scene.'),dict(avg=avg,scans=rows))
if __name__=='__main__':main()
