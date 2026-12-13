"""Post-freeze attribution of gains inside the scan domain. Never export target labels."""
from .r17_direct import *
from .r15_support import loadref,Engine,domain,cKDTree

def measure(n,TARGET,meshes,out,compared='x_pair_mix'):
    obs,plane,cloud,_,sig=loadref(n)
    engine=Engine('cuda',out).fit(cloud)
    test,Y,weak,_,held=rays(n)
    Y=Y.astype(float);A=meshes[compared];old=abs(A-Y)
    parent=np.minimum(old,200);miss=~np.isfinite(A);N=len(Y)
    sets,checks=score_groups(n,test,Y,weak,A)
    def project(idx,t):return test[idx,:3].astype(float)*1000.+test[idx,3:].astype(float)*t[:,None]
    X=project(np.arange(N),Y)
    valid,above=domain(X,obs,plane)
    D=engine.kneighbors(X,1,True)[0][:,0]
    runidx=np.arange(0,N,101)
    cpu=cKDTree(cloud)
    cpu_err=float(np.max(abs(cpu.query(X[runidx])[0]-D[runidx])))
    assert cpu_err<1.e-7
    dom=valid&above;near=dom&(D<=5)
    regions=dict(all=sets['all'],low=~above,out=above&~valid,off=dom&(D>5),object=near)
    assert np.all(np.stack(list(regions.values())[1:]).sum(0)==1)
    regions.update(domain=dom,object10=dom&(D<=10),hidden=sets['full_occ'],robust=sets['robust_all3'],weak=weak)
    for nm in ('full_occ','robust_all3','crop_visible','new_visible','full_out','missed','late','weak'):
        regions['obj_'+nm]=near&sets[nm]
    rows=[]
    for key,Z in meshes.items():
        act=np.isfinite(Z)&(miss|(abs(Z-A)>.0001))
        ok=np.flatnonzero(act)
        scan=np.zeros(N,bool);hit=np.zeros(N,bool)
        if len(ok):
            q=project(ok,Z[ok])
            scan[ok]=np.logical_and(*domain(q,obs,plane))
            d=engine.kneighbors(q,1,True)[0][:,0]
            hit[ok]=scan[ok]&(d<=5)
            sub=np.arange(0,len(d),127)
            cpu_err=max(cpu_err,float(abs(cpu.query(q[sub])[0]-d[sub]).max()))
        err=abs(Z-Y);gain=parent-np.minimum(err,200);harm=(old<=20)&(err>20);rescue=(old>20)&(err<=20)
        for lab,mask in regions.items():
            k=int(mask.sum())
            def count(f):return int((mask&f).sum())
            def local(v):return float(v[mask].mean()) if k else None
            r=dict(scan=n,arm=key,part=lab,n=N,m=k,area_share=float(mask.mean()),
               before=local(parent),cost=local(np.minimum(err,200)),gain=local(gain),mass=float(gain[mask].sum()/N),
               gain5=local(np.minimum(old,5)-np.minimum(err,5)),gain20=local(np.minimum(old,20)-np.minimum(err,20)),
               gross=float(gain[mask].clip(0).sum()/N),loss=float((-gain[mask]).clip(0).sum()/N),
               miss=count(miss),changed=count(act),hurt=count(harm),rescue=count(rescue),fill=count(act&miss),
               filled20=count(act&miss&(err<=20)),filled5=count(act&miss&(err<=5)),filled_valid=count(miss&scan),
               filled_hit=count(miss&hit),filled_both=count(miss&hit&(err<=5)),changed_hit=count(act&hit),
               H=float(count(harm)/k) if k else None)
            rows.append(r)
        table(out/'regions.csv',rows)
        obj=next(q for q in rows if q['arm']==key and q['part']=='object')
        print('DOMAIN',n,key,obj['m'],*[round(obj[k],6) for k in ('before','cost','gain','mass')],*[obj[k] for k in ('hurt','rescue','fill','filled_both')],flush=True)
    assert cpu_err<1.e-7
    io.put(out/'sealed.json',dict(scan=n,truth=sig,source=TARGET,checks=checks,held=held,reference=compared,
        cpu_error=cpu_err,code=io.sha(Path(__file__)),files={k:io.sha(out/k) for k in ['regions.csv','knn-cost.json']}))
def run(n,env,stage,out):
    t=time.monotonic();torch.set_num_threads(2);r=folder(env);d=r/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    actual=r/stage/d.name/'actual'
    p=io.read(actual/'verified.json')
    assert p['bank']==io.sha(r/('6F'+stage)/'frozen.json')
    old,sha=cleanref(n,None)
    assert sha==p['reference']
    meshes={'x_pair_mix':old['x_pair_mix'],'x_raw_one':old['x_raw_one']}
    with np.load(io.verified(actual/'hits.npz',p['files']['hits.npz'])) as x:meshes.update({k:x[k] for k in x.files})
    measure(n,io.sha(actual/'verified.json'),meshes,d)
    print('DONE',n,len(meshes),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',nargs='+',required=True,type=int,choices=NS)
    a.add_argument('--env',default='R17');a.add_argument('--stage',default='17D3');a.add_argument('--out',default='17E')
    args=a.parse_args()
    for n in args.scan:run(n,args.env,args.stage,args.out)
