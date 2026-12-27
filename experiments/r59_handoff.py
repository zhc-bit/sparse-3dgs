"""59A. Common scanner support across solver, opacity and export.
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
P=sha(Path(__file__).resolve());OUT=J/'reports/59Stage'/P[:12]
FINE='01d820c5f90a2f23d58bc28938b7df4c8a812a0b54e18e9c1beb38de12c033b4'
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
    q=pts[take]
    masks={a:k.arr(t).astype(bool) for a,t in parts(T(q,torch.float64),zone,w,lab,T(truth,torch.float64)).items()}
    assert masks['whole'].sum()==len(q)
    data=loadmat(fs[0]);mask=data['ObsMask'].astype(bool)
    lower=np.array(data['BB'],dtype=np.float64).reshape(2,3)[0]
    step=float(np.asarray(data['Res']).reshape(-1)[0]);assert step>0
    R.put(p/'reference.json',dict(ground=ground,source=hashes,chosen=k.rawsha(take),n=len(q),above=len(idx),step=step,lower=lower.tolist()))
    def inside(x):
        ij=np.rint((x-lower)/step).astype('i8')
        ok=((ij>=0)&(ij<np.array(mask.shape))).all(1)&(x@plane[:3]+plane[3]>0.)
        ok[ok]=mask[tuple(ij[ok].T)]
        return np.ascontiguousarray(x[ok],dtype='f8')
    def query(ref,v,tree=None):
        dist=engine.device.query(ref,v,cutoff=float('inf')).reshape(-1)
        assert np.isfinite(dist).all() and len(dist)==len(v)
        ix=np.linspace(0,len(v)-1,512).astype(int)
        if tree is None:tree=X.cKDTree(ref)
        error=float(abs(tree.query(v[ix],workers=2)[0]-dist[ix]).max())
        assert error<1.e-6
        return dist,error
    def stats(x):
        return dict(n=len(x),l20=float(np.minimum(20.,x).mean()),hit1=100.*float((x<=1.).mean()),hit5=100.*float((x<=5.).mean()))
    src,u,c0,v=parent(n,w,h)
    tags=[(A.ROOT,PIN,['C','U70']),(J/'results/R54C',FINE,['Fine','Small'])]
    forward={};series=[];logs=[];events=[];backref={};cache={}
    def visit(t,stage,xyz,alias=None):
        xyz=np.ascontiguousarray(xyz,dtype='f8');ident=k.rawsha(xyz)
        if ident not in cache:
            dst,e=query(xyz,q)
            assert np.median(dst)<20.,(t,stage,np.median(dst))
            cache[ident]=dst;backref[ident]=inside(xyz)
            assert len(backref[ident])>1000
            logs.append(dict(stage=stage,tag=t,ident=ident,err=e,digest=k.rawsha(dst),size=len(xyz)))
        dst=cache[ident]
        forward[t,stage]=dst
        for key,m in masks.items():
            if m.any():series.append(dict(direction='coverage',tag=t,stage=stage,part=key,**stats(dst[m])))
        return ident
    def xyz(z):
        z=z.astype('f8')*1000.
        ok=(z>10.)&np.isfinite(z)
        return (z[...,None]*dirs+c)[ok]
    usage={}
    for root,pin,names in tags:
        d=root/f'scan{n}';proof=read(d/'sealed.json',read(root/'dev-sealed.json',pin)[str(n)])
        assert proof['request']['front']==h
        for t in names:
            cell=d/t;R.match(cell/'verified.json',proof['cells'][t]);cert=R.verify(cell)
            if root==A.ROOT:
                z0=d/('stereo-'+t);R.match(z0/'verified.json',proof['stereo'][t]);R.verify(z0)
                out=load(z0/'update.npz')
            else:
                f=t+'-state.npz';out=load(R.match(d/f,proof['tables'][f]))
            assert B.sig(out)==cert['request']['data']
            med=load(cell/'median.npz')['z']
            mesh=X.o.io.read_triangle_mesh(str(cell/'surface.ply'))
            vertices,faces=grid.merge(k.grid(w,med))
            assert np.array_equal(np.asarray(mesh.vertices),vertices) and np.array_equal(np.asarray(mesh.triangles),faces)
            for name,z in [('initial',w['center']),('proposal',c0['z'] if t=='C' else u['z']),('solver',out['z']),('median',med)]:
                usage[t,name]=visit(t,name,xyz(z))
            usage[t,'vertex']=visit(t,'vertex',vertices.astype('f8')*1000.)
            for tol in [1,5]:
                i,f,a,b,x=[forward[t,j]<=tol for j in ['initial','proposal','solver','median','vertex']]
                sets={'bin'+str(j):((4*a+2*b+x)==j) for j in range(8)}
                assert (sum(sets.values())==1).all()
                sets.update(before=(i|f)&~a,original=i&~f&~a,unavailable=~(i|f|a|b|x),recoverable=(i|f|a|b)&~x,
                    initonly=i&~(a|b|x),medloss=a&~b,meshloss=b&~x,medgain=~a&b,meshgain=~b&x)
                for name,r in masks.items():
                    if r.any():events.append(dict(tag=t,threshold=tol,part=name,n=int(r.sum()),**{j:float(val[r].mean()*100.) for j,val in sets.items()}))
            print('STAGE',n,t,len(cache),flush=True)
    entire=np.concatenate(list(backref.values()),axis=0)
    print('REVERSE',n,len(pts),len(entire),flush=True)
    dist,e=query(pts,entire)
    logs.append(dict(stage='precision',tag='all',ident=k.rawsha(entire),err=e,digest=k.rawsha(dist),size=len(entire)))
    offset=0;prec={}
    for ident,col in backref.items():
        prec[ident]=stats(dist[offset:offset+len(col)]);offset+=len(col)
    assert offset==len(dist)
    for (t,name),ident in usage.items():series.append(dict(direction='precision',tag=t,stage=name,part='whole',**prec[ident]))
    R.table(p/'stages.csv',series);R.table(p/'events.csv',events);R.table(p/'checks.csv',logs)
    R.seal(p,req,B.allfiles(p));R.verify(p,req)
    print('PAIR',n,e,flush=True)
@torch.no_grad()
def main():
    assert __debug__ and sys.argv[1:]==['audit']
    eng.setup();k.precise();torch.set_num_threads(2)
    out=J/'cache'/('59stage-'+P[:12]);out.mkdir(parents=True,exist_ok=True)
    engine=Engine('cuda',out)
    locks={};rows=[];ev=[]
    for n in S.DEV:
        p=OUT/f'scan{n}'
        scan(n,p,dict(scan=n,code=P,dev=PIN,fine=FINE,ray=Y.PROG),engine)
        locks[str(n)]=sha(p/'verified.json')
        for collection,name in [(rows,'stages'),(ev,'events')]:
            collection.extend([dict(scan=n,**l) for l in S.A.table(p/(name+'.csv'))])
        gc.collect();torch.cuda.empty_cache()
    def agg(rows,keys):return S.summaries(rows,keys,[l for l in rows[0] if l not in keys+['scan']])
    avg=agg(rows,['direction','tag','stage','part']);changes=agg(ev,['tag','threshold','part'])
    d=OUT/'summary'
    for key,table in [('avg',avg),('events',changes)]:S.compact(d/'short',key,list(table[0]),table,6)
    S.record(d,dict(code=P,source=locks,metric='Scanner coverage distances to point sets, reverse precision from valid predicted samples. No predicted mesh resampling or hiding large errors.'),
            dict(avg=avg,changes=changes,series=rows,events=ev))
if __name__=='__main__':main()
