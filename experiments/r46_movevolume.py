"""Transfer evaluation using exactly the same 72 measurement cameras and
representative-ray selection as R44B. This is separate from 3-source extraction.
"""
from . import r46_moveviews as X,r44_virtualgrid as V
from .r46_moveviews import G,S,R,A,B,rec,rk,P,sh,L,np,cv2,torch,SIX,ARMS
from .r44_virtualgrid import F,geo,gpu,fast,ad,cpu
from unittest.mock import patch
from pathlib import Path
import time,gc
BASE='c72db99bf44cb8c7aeb3263c62c030aa57445d70395aa04085b7a8f586ddeb86'
GRID=['1c','1h','2c','2h']
METHODS=['Parent',*ARMS]
def truth(n):
    assert n in SIX
    d=A.root('mechanism1')/f'scan{n}'/'K11'
    ok=rec.read(d/'ok.json');assert ok['lock']==BASE and ok['scan']==n
    def read(f):return rec.read(d/f,ok['files'][f])
    tr=read('output/dtueval-trace.json')
    assert tr['inputs']['scan']==n and tr['inputs']['seed']==23
    proof=tr['inputs']['truth'];region=read('region.json')
    path=geo.formal.dataset(n)
    m=path/f'ObsMask/ObsMask{n}_10.mat';p=path/f'ObsMask/Plane{n}.mat'
    stl=path/f'Points/stl/stl{n:03d}_total.ply'
    for f in (m,p,stl):rec.match(rec.checked(f),proof[f.name])
    obs=F.loadmat(m);plane=F.loadmat(p)['P'].reshape(1,4)
    a=np.asarray(F.cache.o.io.read_point_cloud(str(stl)).points).copy()
    assert a.dtype==np.float64 and len(a)>1000 and np.isfinite(a).all()
    keep=(a[:,0]*plane[0,0]+a[:,1]*plane[0,1]+a[:,2]*plane[0,2]+plane[0,3])>0
    cnt,=[r['s_n'] for r in region['rows'] if r['zone']=='all']
    assert int(keep.sum())==cnt
    return a,keep,obs,dict(truth=proof,ref=ok['files']['region.json'],trace=ok['files']['output/dtueval-trace.json'])
def reduce(dist,lab):
    assert np.isfinite(dist).all() and dist.min()>=0 and lab.min()>=0 and lab.max()<6
    rows={}
    for key,m in [('all',lab>=0),('seen',lab>=4),('other',(lab<2)|(lab==3))]+[(k,lab==i) for i,k in enumerate(geo.ZONES)]:
        a=dist[m];v=a<20.
        rows[key]=dict(n=len(a),kept=int(v.sum()),sum20=float(a[v].sum()),total=float(a.sum()),
            F1=int((a<=1.).sum()),F5=int((a<=5.).sum()),tailN=int((~v).sum()),tailSum=float(a[~v].sum()))
    assert sum(rows[k]['n'] for k in geo.ZONES)==len(dist)
    return rows
def rays(base,models,fan):
    common=[];deltas={k:[] for k in METHODS};log=[]
    def chunk(dest,idx,zz,v,j):
        u=np.column_stack((idx%v.width,idx//v.width));x=P.unproject(u,zz.astype('f8'),v.k,v.e)*1000.
        dest.append((ad(x),ad((idx+j*V.SIZE).astype('i4'))))
    for j,v in enumerate(fan):
        assert (v.height,v.width)==(504,672)
        ref=cpu(R.render(base,v)['z']).ravel()
        states={'Parent':ref}
        for k,a in models.items():states[k]=cpu(X.live(base,v,a,k)['z']).ravel()
        changed=np.any(np.stack([v0!=ref for v0 in states.values()]),axis=0)
        fixed=np.flatnonzero((ref>.01)&~changed);chunk(common,fixed,ref[fixed],v,j)
        for k,z in states.items():
            idx=np.flatnonzero((z>.01)&changed)
            chunk(deltas[k],idx,z[idx],v,j)
            log.append(dict(arm=k,camera=j,group=v.role,depth=L.digest(dict(z=z)),hit=int((z>.01).sum()),common=len(fixed),
                added=int(((ref<=.01)&(z>.01)).sum()),lost=int(((ref>.01)&(z<=.01)).sum()),changed=int((z!=ref).sum())))
    def cat(items):return tuple(torch.cat(a) for a in zip(*items))
    return cat(common),{k:cat(d) for k,d in deltas.items()},log
@torch.no_grad()
def run(n,arm,t,h):
    d=X.dst(arm,t,n,'volume')
    st=R.now();torch.cuda.reset_peak_memory_stats()
    scene,base,models,ids,links,K,E,Z=X.resources(n,arm,t,h)
    fan=list(P.virtual(K,E,Z));assert len(fan)==72
    camera=L.digest(dict(K=K,E=E,paths=np.stack([v.e for v in fan])))
    with patch.object(F,'read',truth),patch.object(geo,'Zones',A.Zones):
        engine=V.Score(n,d)
    req=dict(scan=n,aperture=arm,tag=t,keys=METHODS,grid=GRID,cameras=camera,ref=engine.proof,lock=h,
        **G.protocol(__file__,X.__file__,S.__file__,V.__file__,F.__file__,A.__file__,geo.__file__,fast.__file__,gpu.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    V.test()
    (orig,rays0),delta,log=rays(base,models,fan);rec.table(d/'cameras.csv',log)
    print('GEOBASE46A',arm,n,len(orig),[len(delta[k][0]) for k in METHODS],flush=True)
    costs=[];metrics=[];files=[d/x for x in ('request.json','cameras.csv')]
    for label in GRID:
        pitch=int(label[0]);off=.5 if label.endswith('h') else 0.
        u,r=V.collapse(orig,rays0,pitch,off)
        for method in METHODS:
            p=d/label/method
            z,i=delta[method]
            pts,index=V.collapse(torch.cat([u,z]),torch.cat([r,i]),pitch,off)
            values=cpu(pts);ix=cpu(index)
            assert len(ix)==len(values)>0 and ix.dtype==np.int32 and ix.min()>=0 and ix.max()<72*V.SIZE
            sig=L.digest(dict(xyz=values))
            ident=dict(scan=n,aperture=arm,arm=method,cameras=camera,lock=h,grid=label,signature=sig,commit=req['commit'],code=req['code'])
            if (p/'verified.json').exists():
                v=rec.verify(p,ident);assert np.array_equal(rk.arr(p/'rays.npz')['ray'],ix)
            else:
                tic=R.now()
                with patch.object(V,'reduce',reduce):parts,direct,reverse=engine.measure(values)
                rows=geo.regional(parts,dict(scan=n,aperture=arm,arm=method,grid=label,pitch=pitch,offset=off))
                rk.pack(p/'rays.npz',ray=ix);assert np.array_equal(rk.arr(p/'rays.npz')['ray'],ix)
                rec.table(p/'metrics.csv',rows)
                rec.seal(p,ident,[p/'metrics.csv',p/'rays.npz'],seconds=R.now()-tic,points=len(ix),samples=[direct,reverse],rows=rows)
                v=rec.verify(p,ident)
            costs.append(dict(scan=n,aperture=arm,arm=method,grid=label,points=v['points'],signature=sig,seconds=v['seconds'],
                checkD=v['samples'][0],checkS=v['samples'][1],receipt=rec.sha(p/'verified.json')))
            files.append(p/'verified.json');metrics+=v['rows']
            a,=[f for f in v['rows'] if f['zone']=='all'];b,=[f for f in v['rows'] if f['zone']=='blocked']
            print('VOL46',arm,n,label,method,a['cd'],b['F5'],round(R.now()-st,1),flush=True)
            del pts,index,values,ix
    rec.table(d/'summary.csv',metrics);rec.table(d/'cost.csv',costs)
    rec.seal(d,req,files+[d/'summary.csv',d/'cost.csv'],seconds=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('VG46_DONE',arm,n,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':X.main(run)
