"""A new storage format ONLY for future single-field readouts.
The sealed product is the exact float grid plus camera matrices and the
byte digest of the deterministic Open3D export. The PLY is a temporary
scoring cache. Never modify a legacy task or its original assets.
"""
from pathlib import Path
import torch,numpy as np,os,sys,gc,tempfile,stat,re,csv
from r53_build import A,B,J,R,k,T,sha,read,parent,load,save,PIN
from r58_exchange import FINE
P=sha(Path(__file__).resolve())
LABEL='grid-cameras-v1'
def permitted(task):
    assert __debug__ and task.resolve()==task and task.parent==J/'results'
    assert re.fullmatch('R(62[B-Z]|6[3-9][A-Z]|[7-9][0-9][A-Z]|[1-9][0-9]{2,}[A-Z])[0-9]*',task.name)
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
            save(dst/'extraction.npz',z=y,K=w['K'],E=w['E'])
            assert not (dst/'surface.ply').exists()
            begin=A.N.sync();mesh=k.write_mesh(dst/'surface.ply',k.grid(w,y));mesh_s=A.N.sync()-begin
            assert mesh['sha']==sha(dst/'surface.ply') and mesh['vertices']>0
            R.seal(dst,rq,[f for f in B.allfiles(dst) if f.name!='surface.ply'],format=LABEL,core=P,mesh=mesh,field=vf['field'],positions=vf['positions'],geometry=vf['geometry'],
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
    task=J/'results'/name;permitted(task)
    cfg=task/'dev.json';R.put(cfg,dict(program=version,core=P,format=LABEL,tags=labels,base=PIN,fine=FINE,scenes=list(A.DEV),rule=rule,
          prior=prior,cap=cap,seed=601,eval_seed=23,delta_mm=.005))
    for n in A.DEV:
        scene(n,task,sha(cfg),labels,builder,cap)
        gc.collect();torch.cuda.empty_cache()
    p=task/'dev-sealed.json';R.put(p,{str(n):sha(task/f'scan{n}/sealed.json') for n in A.DEV})
    assert used(task)<cap
    print('SEALED',name,len(labels)*4,sha(p),used(task),flush=True)
def snapshot(p):
    q=p.lstat()
    assert p.resolve(strict=True)==p and J in p.parents and stat.S_ISREG(q.st_mode)
    assert q.st_nlink==1 and q.st_uid==os.getuid()
    return (q.st_ino,q.st_dev,q.st_mtime_ns,q.st_size)
def runstore(mode,task):
    assert mode in ('cache-check','save-space','rebuild')
    root=J/'results'/task;permitted(root)
    cfg=read(root/'dev.json');lock=read(root/'dev-sealed.json')
    assert cfg['format']==LABEL and cfg['core']==P
    assert cfg['scenes']==list(A.DEV) and set(lock)==set(map(str,A.DEV))
    order=cfg['tags'];assert all(t.isalnum() for t in order)
    if mode=='save-space':
        book=root.with_name(task+'-score')/'dev'
        assert read(book/'both-plan.json')['source']==sha(root/'dev-sealed.json')
        with (book/'both.csv').open() as f:records=list(csv.DictReader(f))
        assert len(records)==4*len(order)
        score={(int(t['scan']),t['tag']):t['mesh'] for t in records}
        assert len(score)==len(records)
    todo=[];sizes=0
    for n in A.DEV:
        d=root/f'scan{n}';doc=read(d/'sealed.json',lock[str(n)])
        assert doc['request']['policy']==sha(root/'dev.json') and set(doc['cells'])==set(order)
        for tag in order:
            p=d/tag
            R.match(p/'verified.json',doc['cells'][tag]);v=R.verify(p)
            assert v['format']==LABEL and v['core']==P and 'surface.ply' not in v['files']
            a=load(p/'extraction.npz')
            assert set(a)=={'K','E','z'} and k.rawsha(a['z'])==v['request']['extraction']
            want=v['mesh']['sha'];file=p/'surface.ply'
            if mode=='save-space':assert score[n,tag]==want
            if not file.exists():
                assert not file.is_symlink()
                if mode!='rebuild':
                    assert mode=='save-space';continue
            else:
                before=snapshot(file);assert sha(file)==want
            # Re-export from the sealed product in isolated scratch and
            # check the entire byte string against the scoring cache.
            with tempfile.TemporaryDirectory(prefix='grid-export-',dir=J/'tmp') as tmp:
                q=Path(tmp)/'check.ply'
                assert q.parent.resolve().parent==J/'tmp'
                result=k.write_mesh(q,k.grid(a,a['z']))
                assert result['sha']==want and sha(q)==want
                assert all(result[f]==v['mesh'][f] for f in ['faces','vertices'])
                if file.exists():
                    assert file.read_bytes()==q.read_bytes() and snapshot(file)==before
                    if mode=='save-space':todo.append((file,before,want))
                else:
                    assert mode=='rebuild'
                    os.link(q,file)
            R.match(file,want)
            print('RECOVERED',task,n,tag,want,flush=True)
    # Only caches explicitly marked by THIS writer, and only after all
    # exact original grids, scores and regenerated files passed verification.
    for file,before,want in todo:
        assert mode=='save-space' and file.name=='surface.ply' and file.parents[2]==root
        assert sha(file)==want and snapshot(file)==before
        file.unlink();sizes+=before[-1]
        print('CACHE_RELEASE',file.relative_to(J),before[-1],want,flush=True)
    print('COMPLETE',mode,task,len(todo),sizes,used(root),flush=True)
if __name__=='__main__':
    assert len(sys.argv)==3
    runstore(*sys.argv[1:])
