"""61. Bidirectional scan check with explicit extraction instead of the renderer median.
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
P=sha(Path(__file__).resolve())
TASK=sys.argv[1];assert TASK.startswith('R') and TASK.isalnum()
OUT=J/'reports/61Grid'/P[:12]/TASK
LOCK=None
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
    task=J/'results'/TASK;fine=J/'results/R54C';cell=fine/f'scan{n}/Fine'
    sig=read(fine/f'scan{n}/sealed.json',read(fine/'dev-sealed.json',FINE)[str(n)])
    R.match(cell/'verified.json',sig['cells']['Fine']);original=R.verify(cell)
    med=load(cell/'median.npz')['z']
    scan=task/f'scan{n}';proof=read(scan/'sealed.json',read(task/'dev-sealed.json',LOCK)[str(n)])
    assert proof['request']['front']==h
    old=J/'results/R60B';high=old/f'scan{n}/High'
    seal=read(high.parent/'sealed.json',read(old/'dev-sealed.json','9d36d8a9cd64cfb448333276c178aa88e27964b354b11a80c7d12b7d295cf351')[str(n)])
    R.match(high/'verified.json',seal['cells']['High']);vf=R.verify(high)
    assert vf['positions']==original['positions']
    names=['Fine','High']+read(task/'dev.json')['tags']
    assert len(set(names))==len(names)
    rows=[];checks=[];rev=[];optics=[];vs=[]
    for tag in names:
        if tag=='Fine':d=cell;y=med
        elif tag=='High':d=high;y=load(d/'median.npz')['z']
        else:
            d=scan/tag;R.match(d/'verified.json',proof['cells'][tag]);info=R.verify(d)
            y=load(d/'extraction.npz')['z']
            assert k.rawsha(y)==info['request']['extraction'] and info['positions']==original['positions']
            for f0 in ['field.json','geometry.npz','angles.bin','median.npz']:assert original['files'][f0]==info['files'][f0]
            sel=y>.01;both=sel&(med>.01)
            assert np.isfinite(y).all()
            optics.append(dict(scan=n,tag=tag,position=int(info['positions']==original['positions']),
                near=int((both&(y<med)).sum()),far=int((both&(y>med)).sum()),
                delta=1000.*float(abs(y[both]-med[both]).mean()),moved=float((abs(y[both]-med[both])>.001).mean()),
                holes=int((~sel&(med>.01)).sum()),found=int((sel&(med<=.01)).sum()),valid=int(sel.sum())))
        verts,tris=grid.merge(k.grid(w,y));mesh=X.o.io.read_triangle_mesh(str(d/'surface.ply'))
        assert np.array_equal(np.asarray(mesh.vertices),verts) and np.array_equal(np.asarray(mesh.triangles),tris)
        xyz=verts.astype('f8')*1000.
        full=(y.astype('f8')[...,None]*1000.*dirs+c)[y>.01]
        assert np.isfinite(full).all() and np.isfinite(xyz).all()
        rev.extend([inside(xyz),inside(full)])
        fwd,e=query(xyz,q);allpoints,f=query(full,q)
        if tag=='Fine':ref=fwd;refgrid=allpoints;reftri=tris
        checks.append(dict(scan=n,tag=tag,err=e,grid=f,digest=k.rawsha(fwd),before=k.rawsha(allpoints)))
        for name,reg in masks.items():
            if not reg.any():continue
            def comp(a,b):return float((np.minimum(b[reg],20.)-np.minimum(a[reg],20.)).mean())
            def rate(a):return 100.*float(a[reg].mean())
            rows.append(dict(scan=n,tag=tag,part=name,n=int(reg.sum()),gain=comp(fwd,ref),grid=comp(allpoints,refgrid),
                net1=rate(fwd<=1)-rate(ref<=1),net5=rate(fwd<=5)-rate(ref<=5),
                plus1=rate((fwd<=1)&(ref>1)),minus1=rate((fwd>1)&(ref<=1)),grid1=rate(allpoints<=1)-rate(refgrid<=1)))
        print('DESIGN',n,tag,rows[-1]['gain'],flush=True)
    # Compare fixed source pixel IDs before dropping unused grid nodes,
    # plus the vertices admitted by triangulation, to isolate resampling.
    arr=np.concatenate(rev,axis=0)
    dis,err=query(pts,arr);ofs=0
    for tag in names:
        for stage in ['vertex','grid']:
            x=rev[len(vs)];sub=dis[ofs:ofs+len(x)];ofs+=len(x)
            vs.append(dict(scan=n,tag=tag,stage=stage,err=err,**stats(sub)))
    assert ofs==len(dis)
    R.table(p/'optics.csv',optics);R.table(p/'delta.csv',rows);R.table(p/'reverse.csv',vs);R.table(p/'checks.csv',checks)
    R.seal(p,req,B.allfiles(p));R.verify(p,req)
    print('PAIR',n,err,flush=True)
@torch.no_grad()
def main():
    global LOCK
    assert __debug__ and sys.argv[1:]==[TASK]
    LOCK=sha(J/'results'/TASK/'dev-sealed.json')
    eng.setup();k.precise();torch.set_num_threads(2)
    out=J/'cache'/('61grid-'+TASK+'-'+P[:12]);out.mkdir(parents=True,exist_ok=True)
    engine=Engine('cuda',out)
    locks={};rows=[];ev=[];op=[]
    for n in S.DEV:
        p=OUT/f'scan{n}';scan(n,p,dict(scan=n,code=P,dev=PIN,fine=FINE,lock=LOCK,ray=Y.PROG),engine)
        locks[str(n)]=sha(p/'verified.json')
        rows+=S.A.table(p/'delta.csv');ev+=S.A.table(p/'reverse.csv');op+=S.A.table(p/'optics.csv')
        gc.collect();torch.cuda.empty_cache()
    def agg(rows,keys):return S.summaries(rows,keys,[l for l in rows[0] if l not in keys+['scan']])
    avg=agg(rows,['tag','part']);v=agg(ev,['tag','stage']);d=OUT/'summary'
    for key,table in [('avg',avg),('reverse',v),('optics',agg(op,['tag']))]:S.compact(d/'short',key,list(table[0]),table,7)
    S.record(d,dict(code=P,source=locks,metric='Fixed scan samples above plane. Reverse on each stage in ObsMask above plane. Gains versus Fine.'),
            dict(avg=avg,rev=v,optics=op,series=rows,reverse=ev))
if __name__=='__main__':main()
