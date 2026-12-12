"""R13C1. Separate image footprint failures from lack of any observable motion."""
from .r13_curve import *
from .r12_exact import table,measure
from . import r12_plan as plan
from .r11_pair import routes
def isolated(n):
    allowed={'ideal','G_virtual','prefix','rendered_change'}
    D=[folder('R12')/'12C2'/f'scan{n}']+[folder('R13')/'13A'/f'scan{n}'/f'rank{i}' for i in [0,1]]
    tasks=[];src=[]
    for j,p in enumerate(D):
        meta=io.read(p/'sealed.json');src.append(io.sha(p/'sealed.json'))
        for r in meta['rows']:
            if all(r['guard']) or set(k for g in r['fail'] for k in g)-allowed:continue
            i=r['ix'];q=p/f'task{i}'
            z=io.read(io.verified(q/'joint.json',meta['files'][str(i)]))
            ident=(10*i if j==0 else i)
            tasks.append((ident,z['task'],q,z['checks']))
    assert len(set(a[0] for a in tasks))==len(tasks)
    return sorted(tasks,key=lambda a:a[0]),src
def bind(task,q,proof):
    objects=[];edits=[];xyz=[];guards=[]
    for k in ['E','B']:
        d=q/k;rec=io.read(io.verified(d/'audit.json',proof[k]))
        assert rec['task']==task
        m,b=io.mesh_scene(io.verified(d/'patch.ply',rec['patch']),2)
        xyz.append(np.asarray(m.vertices).copy().reshape(task['w']+1,task['L']+1,3));objects.append(b)
        with np.load(io.verified(d/'delta.npz',rec['gaussian']['delta_sha256'])) as z:
            edits.append({a:z[a] for a in z.files})
        guards.append(rec['gaussian'])
    return np.stack(xyz),objects,edits,guards
def safe(g):return bool(g['pass_work_prefix'] and g['native']['passes'] and not g['rgb_changed'] and not g['depth_changed'])
def check(n,rank):
    start=time.monotonic()
    d=folder('R13')/'13C1'/f'scan{n}'/f'rank{rank}';d.mkdir(parents=True,exist_ok=True)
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
        for factor in (1.,.75,.5):
            tag=str(int(100*factor));altered=[];tests=[]
            for k,edit in enumerate(edits):
                act={key:x.copy() for key,x in edit.items()}
                act['_scaling']+=np.log(factor)
                if factor==1.:guard=guards[k]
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
            rec=dict(scan=n,ident=ident,root_id=task.get('root_id',task['ix']),offset_mm=task.get('offset_mm',0),factor=factor,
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
