"""59B. Fixed-field extraction experiment. The renderer output remains in
median.npz; only the depth grid supplied to triangulation can be replaced."""
from pathlib import Path
import sys,os,gc,numpy as np,torch
from experiments import r33_refit as Q
from r58_exchange import FINE,baseline,stereo
from r53_build import A,B,J,R,k,T,sha,read,parent,load,save,PIN
P=sha(Path(__file__).resolve());TAGS=['Coupled','Diagonal','Budget','Centers']
def exercise(w,u,b,trip,n):
    K,_,imgs,_=trip;K=T(K);im=T(np.stack(imgs))/255.;z=T(u['z'])
    stereo(w,K,im,z,b)
    return baseline(n,w,K,im,u,z,b)['Fine']['cycle_valid']
def extract(w,u,b,trip,n,data,med):
    m=exercise(w,u,b,trip,n)
    z=T(u['z']);s=T(data['z']).double();a=T(med['z']).double()
    valid=(a>.01)&((a-s).abs()<=.0025)
    r=torch.where(valid,1000.*(a-s),0.)
    graph=Q.coeff32(T(w['rgb']).permute(0,3,1,2)/255.,z,1,False)
    diag=1.004+m.double();D=diag.clone();edge=[]
    for ax,g,_ in graph:
        x=1.5*g.double()*(valid&valid.roll(1,ax));y=x.roll(-1,ax)
        D+=x+y;edge.append((ax,x,y))
    def nearby(v):return sum(g*v.roll(1,ax)+h*v.roll(-1,ax) for ax,g,h in edge)
    v=r/diag
    for it in range(192):
        v=(r+nearby(v))/D
        if it%16==15:
            error=float((D*v-nearby(v)-r).abs().max())
            if error<1.e-8:break
    assert error<1.e-8 and float(abs(v).max())<=2.50001
    norm=lambda x:torch.linalg.vector_norm(x,dim=(1,2),keepdim=True)
    rho=norm(v-r)/norm(r)
    assert rho.isfinite().all() and rho.max()<=1. and rho.min()>=0.
    delta=dict(Coupled=v,Diagonal=r/diag,Budget=(1.-rho)*r,Centers=0.*r)
    assert torch.allclose(norm(delta['Budget']-r),norm(v-r),atol=1.e-8,rtol=1.e-9)
    grids={};stats={}
    for tag,inc in delta.items():
        y=torch.where(valid,s+.001*inc,a).float()
        assert torch.equal(y[~valid],a.float()[~valid]) and torch.equal(y>0,a>0)
        q=1000.*(y.double()-a)
        grids[tag]=k.arr(y);stats[tag]=dict(active=int(valid.sum()),anchored=int((m&valid).sum()),residual=error,
            iterations=it+1,rms=float(q.square().mean().sqrt()),l1=float(q.abs().mean()),atol=float(abs(q).max()),
            moved=int((q!=0).sum()),scale=rho.flatten().tolist(),energy=norm(q).flatten().tolist())
    return grids,stats
def used(d):
    return sum(f.stat().st_size for f in d.rglob('*') if f.is_file() and f.stat().st_nlink==1)
def scene(n,task,meta,labels,builder,cap):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    base=J/'results/R54C';r=base/f'scan{n}';raw=r/'Fine'
    proof=read(r/'sealed.json',read(base/'dev-sealed.json',FINE)[str(n)])
    assert proof['request']['front']==h
    R.match(raw/'verified.json',proof['cells']['Fine']);vf=R.verify(raw)
    data=load(R.match(r/'Fine-state.npz',proof['tables']['Fine-state.npz']))
    assert B.sig(data)==vf['request']['data']
    med=load(raw/'median.npz')
    d=task/f'scan{n}';req=dict(scan=n,front=h,parent=proof['cells']['Fine'],policy=meta)
    if (d/'sealed.json').exists():
        check=read(d/'sealed.json');assert check['request']==req
        for tag in labels:R.match(d/tag/'verified.json',check['cells'][tag]);R.verify(d/tag)
        return
    R.put(d/'request.json',req)
    b=load(src/'stereo-U70/measurement.npz')
    t=A.N.sync();grids,stats=builder(w,u,b,trip,n,data,med);dt=A.N.sync()-t
    assert list(grids)==labels
    R.put(d/'method.json',stats);locks={};rows=[]
    for tag,y in grids.items():
        dst=d/tag;R.checked(dst).mkdir(parents=True,exist_ok=True)
        rq=dict(req,tag=tag,data=B.sig(data),extraction=k.rawsha(y))
        if not (dst/'verified.json').exists():
            for name in ['field.json','geometry.npz','angles.bin','median.npz','profile.json','camera0.npz','camera1.npz','camera2.npz']:
                if name not in vf['files']:continue
                f=R.match(raw/name,vf['files'][name])
                if not (dst/name).exists():os.link(f,dst/name)
                assert os.path.samefile(f,dst/name);R.match(dst/name,vf['files'][name])
            assert {'field.json','geometry.npz','angles.bin','median.npz'}<=set(vf['files'])
            save(dst/'extraction.npz',z=y)
            begin=A.N.sync();mesh=k.write_mesh(dst/'surface.ply',k.grid(w,y));mesh_s=A.N.sync()-begin
            assert mesh['sha']==sha(dst/'surface.ply') and mesh['vertices']>0
            R.seal(dst,rq,B.allfiles(dst),mesh=mesh,field=vf['field'],positions=vf['positions'],geometry=vf['geometry'],
                   time=dict(extract_all=dt,mesh=mesh_s),peak=torch.cuda.max_memory_allocated())
        q=R.verify(dst,rq);locks[tag]=sha(dst/'verified.json')
        assert np.array_equal(load(dst/'extraction.npz')['z'],y) and sha(dst/'median.npz')==vf['files']['median.npz']
        rows.append(dict(scan=n,tag=tag,vertices=q['mesh']['vertices'],faces=q['mesh']['faces'],seconds=q['time']['mesh']))
        print('EXTRACT',n,tag,rows[-1],stats[tag],flush=True)
        assert used(task)<cap
    R.table(d/'details.csv',rows)
    R.put(d/'sealed.json',dict(request=req,cells=locks,tables={f:sha(d/f) for f in ['method.json','details.csv']}))
@torch.no_grad()
def run(name,version,labels,builder,limit,cap,rule):
    prior=int((J/f'logs/{limit}.log').read_text().split()[0])
    assert (J/f'logs/{limit}.rc').read_text().strip()=='0' and prior+cap+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    task=J/'results'/name
    cfg=task/'dev.json';R.put(cfg,dict(program=version,core=P,tags=labels,base=PIN,fine=FINE,scenes=list(A.DEV),rule=rule,
          prior=prior,cap=cap,seed=601,eval_seed=23,delta_mm=.005))
    for n in A.DEV:
        scene(n,task,sha(cfg),labels,builder,cap)
        gc.collect();torch.cuda.empty_cache()
    p=task/'dev-sealed.json';R.put(p,{str(n):sha(task/f'scan{n}/sealed.json') for n in A.DEV})
    assert used(task)<cap
    print('SEALED',name,len(labels)*4,sha(p),used(task),flush=True)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    run('R59B',P,TAGS,extract,'59limitB',1500000000,'Use the S precision matrix to read out one visible layer of the fixed Fine field. No changes to the renderer or its true median. Compare pointwise, per-camera matched L2, and center extraction.')
