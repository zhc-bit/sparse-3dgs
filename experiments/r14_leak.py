"""14D1. Locate leaks by parent residuals and test equal-count controls under exact replay."""
from .r13_scale import *
from scipy.spatial import cKDTree
def isolated(n):
    p=folder('R14')/'14C1'/f'scan{n}'
    meta=io.read(p/'sealed.json');tasks=[]
    for r in meta['rows']:
        if all(r['guard']) or set(k for g in r['fail'] for k in g)-{'ideal','G_virtual','prefix','rendered_change'}:continue
        i=r['ix'];q=p/f'task{i}'
        z=io.read(io.verified(q/'joint.json',meta['files'][str(i)]))
        tasks.append((i,z['task'],q,z['checks']))
    return tasks,io.sha(p/'sealed.json')
def leaking(s,edit):
    p=edit['_xyz'];hom=np.column_stack([p,np.ones(len(p))])
    sigma=np.exp(edit['_scaling']).max(1)
    active=np.zeros(len(p),dtype=bool)
    s.G.swap(edit)
    try:
        for camdict,old,native in [(s.G.cal,s.G.parent,False),(s.G.native,s.G.native_parent,True)]:
            for c,cam in camdict.items():
                a=old[c];b=s.G.one(cam)
                leak=(np.abs(a['rgb']-b['rgb']).max(0)>(.15 if native else 1./255.))
                if native:leak|=np.abs(a['alpha']-b['alpha'])>.10
                else:leak|=(np.isfinite(a['z'])!=np.isfinite(b['z']))|(abs(a['z']-b['z'])>.0002)
                if not leak.any():continue
                H,W=leak.shape
                proj=hom@cam.full_proj_transform.detach().cpu().numpy()
                uv=((proj[:,:2]/proj[:,3:4]+1)*[W,H]-1)*.5
                f=max(.5*W/np.tan(cam.FoVx/2),.5*H/np.tan(cam.FoVy/2))
                radius=1.+3.*f*sigma/np.maximum(.01,proj[:,3])
                distance=cKDTree(np.argwhere(leak)[:,::-1]).query(uv)[0]
                active|=distance<=radius
    finally:s.G.reset()
    return active
def check(n,rank):
    start=time.monotonic()
    d=folder('R14')/'14D1'/f'scan{n}'/f'rank{rank}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    tasks,src=isolated(n);tasks=tasks[rank::2]
    v.write(d/'planned.json',dict(ids=[t[0] for t in tasks],source=src,code=io.sha(Path(__file__))))
    if tasks:s=load(n,d)
    files={};data=[]
    for ident,task,q,proof in tasks:
        p=d/f'task{ident}';p.mkdir(exist_ok=True)
        if (p/'verified.json').exists():
            rec=io.read(p/'verified.json')
            assert rec['source']==io.sha(q/'joint.json') and rec['code']==io.sha(Path(__file__))
            for k,h in rec['files'].items():io.verified(p/k,h)
            files[str(ident)]=io.sha(p/'verified.json');data+=rec['summary'];continue
        P,objs,edits,guards=bind(task,q,proof)
        assert not all(safe(g) for g in guards)
        c=task['camera'];C=np.array(task['center'])
        props,_=plan.estimate(s.scene,P,s.views,c,task)
        g=[x for x in props if not x['family'].startswith('long')]
        assert len(g)==50
        table(p/'proposals.csv',g)
        paths=[(name,path) for name,group,path in plan.paths(s.views,c,C) if not group.startswith('long')]
        xyz=P.reshape(2,-1,3)
        upper=None;reports=[];stored={}
        rng=np.random.default_rng(n*10000000+ident)
        masks=[leaking(s,edit) for edit in edits]
        options={'base':[np.zeros_like(m) for m in masks],'half':[np.ones_like(m) for m in masks],
                 'perm':[rng.permutation(m) for m in masks],'local':masks}
        io.npz_atomic(p/'masks.npz',**{t:np.stack(r) for t,r in options.items()})
        for tag,mask in options.items():
            altered=[];tests=[]
            for k,edit in enumerate(edits):
                act={key:x.copy() for key,x in edit.items()}
                act['_scaling'][mask[k]]+=np.log(.5)
                if tag=='base':guard=guards[k]
                else:
                    guard,_=s.G.replay(act,p/(tag+'-'+str(k)+'.npz'))
                    assert guard['rollback_rows_shared']
                altered.append(act);tests.append(guard)
            stored[tag]=tests
            protect=all(safe(z) for z in tests)
            execute=upper is None or (upper>=64 and protect)
            if execute:
                survey=routes(s,task,xyz,objs,altered,paths)
                exact=[dict(**g0,**measure(g0,survey[g0['name']])) for g0 in g]
                top=max(x['exact_area'] for x in exact)
                if upper is None:upper=top
                assert upper==top
                table(p/('tested-'+tag+'.csv'),exact);v.write(p/('traces-'+tag+'.json'),survey)
                best=max(exact,key=lambda x:x['score'])
            rec=dict(scan=n,ident=ident,root_id=task.get('root_id',task['ix']),offset_mm=task.get('offset_mm',0),factor=tag,reduced=float(np.mean(mask)),area_keep=float(sum(np.exp(t0["_scaling"].sum(1)).sum() for t0 in altered)/sum(np.exp(t0["_scaling"].sum(1)).sum() for t0 in edits)),
                E=safe(tests[0]),B=safe(tests[1]),both=protect,measured=execute,
                pred=max(x['min_second'] for x in g),upper=upper,possible=sum(int(x['n0'])>0 for x in exact) if execute else 0,
                separated=sum(int(x['n1'])>0 for x in exact) if execute else 0,
                chosen=best['chosen0'] if execute else 0,chosen1=best['chosen1'] if execute else 0)
            reports.append(rec)
        v.write(p/'guards.json',stored)
        v.write(p/'verified.json',dict(code=io.sha(Path(__file__)),source=io.sha(q/'joint.json'),task=task,summary=reports,
            files={item.name:io.sha(item) for item in sorted(p.iterdir()) if item.is_file() and item.name!='verified.json'}))
        files[str(ident)]=io.sha(p/'verified.json');data+=reports
        print('SCALE',n,ident,len(files),upper,[r['both'] for r in reports],[r['possible'] for r in reports],flush=True)
    if data:table(d/'summary.csv',data)
    v.write(d/'sealed.json',dict(files=files,code=io.sha(Path(__file__)),source=src,plan=io.sha(d/'planned.json'),
        table=io.sha(d/'summary.csv') if data else None,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,rank,len(tasks),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rank',choices=[0,1],required=True,type=int)
    p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    torch.set_num_threads(2);a=p.parse_args()
    for n in a.scan:check(n,a.rank)
