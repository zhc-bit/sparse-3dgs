"""R14C2. Exact 50-route preflight and controlled paired image measurements for all protected proposals."""
from .r13_policy import *
from .r13_active import build_record,process,menu
from .r14_fans import geometry
def source(n):
    base=folder('R14')/'14C1'/f'scan{n}'
    h=io.read(base/'sealed.json')
    choices=io.read(io.verified(base/'planned.json',h['plan']))
    assert [t['ix'] for t in choices['cases']]==[a['ix'] for a in h['rows']]
    prev=folder('R14')/'14B2'/f'scan{n}'
    b=io.read(io.verified(prev/'sealed.json',choices['parent']))
    roots=io.read(io.verified(prev/'roots.json',b['files']['roots.json']))
    pool=[]
    for a in h['rows']:
        if not all(a['guard']):continue
        j=a['ix'];p=base/f'task{j}';r=io.read(io.verified(p/'joint.json',h['files'][str(j)]))
        pool.append((r['task'],r['checks'],p))
    return pool,io.sha(base/'sealed.json'),roots
def solve2(n,rank):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    t=time.monotonic()
    d=folder('R14')/'14C2'/f'scan{n}'/f'rank{rank}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    pool,h,roots=source(n);pool=pool[rank::2];files={}
    v.write(d/'planned.json',dict(ids=[task['ix'] for task,_,_ in pool],sources=h,code=io.sha(Path(__file__))))
    if pool:
        s=load(n,d)
        ref=prior10(n,'10B',['direct','flat_short']);ref['flat']=ref['flat_short']
        lab=end_table(n,ref,s.mesh,s.maps)
    for task,checks,src in pool:
        c=task['camera'];ix=task['ix']
        dest=d/f'task{ix}';dest.mkdir(exist_ok=True)
        if (dest/'verified.json').exists():
            rec=io.read(dest/'verified.json')
            assert rec['code']==io.sha(Path(__file__)) and rec['source']==io.sha(src/'joint.json')
            for k,sig in rec['files'].items():io.verified(dest/k,sig)
            files[str(ix)]=io.sha(dest/'verified.json')
            continue
        xyz,objects,edits=pack_modes(task,checks,src)
        k=np.array(roots[task['root_id']]['k'])
        a=item(lab,k,0,s.verts,s.maps)
        z=geometry(a,s.maps,task['L'],task['width'],task['skew'],task['offset_mm'])
        P=np.stack([z['E'],z['B']])
        np.testing.assert_allclose(P.reshape(2,-1,3),xyz,atol=2.e-8)
        props,data=plan.estimate(s.scene,P,s.views,c,task)
        g=[x for x in props if not x['family'].startswith('long')]
        assert len(g)==50 and all(x['cost']<=x['old_B']+.00001 for x in g)
        pred=max(g,key=lambda q:q['score'])
        table(dest/'proposals.csv',g)
        io.npz_atomic(dest/'prediction.npz',**data)
        v.write(dest/'chosen.json',dict(path=pred,sha=io.sha(dest/'proposals.csv'),array=io.sha(dest/'prediction.npz')))
        cand=[(name,path) for name,group,path in plan.paths(s.views,c,np.array(task['center'])) if not group.startswith('long')]
        assert [x['name'] for x in g]==[name for name,_ in cand]
        truth=routes(s,task,xyz,objects,edits,cand)
        tested=[dict(scan=n,**x,**measure(x,truth[x['name']])) for x in g]
        best=next(x for x in tested if x['name']==pred['name'])
        assert all(x['score']<=best['score'] for x in tested)
        table(dest/'tested.csv',tested)
        v.write(dest/'traces.json',truth)
        keys0=['proposals.csv','prediction.npz','chosen.json','tested.csv','traces.json']

        choices=menu(truth,tested)
        v.write(dest/'preflight.json',dict(menu=choices,trace=io.sha(dest/'traces.json'),scores=io.sha(dest/'tested.csv')))
        keys0.append('preflight.json')
        possible='motion' in choices
        paths={};links={}
        if possible:
            for mode,row in choices.items():
                tag=row['name'],int(row['first']),int(row['last'])
                if not row['chosen0'] or not row['score']:continue
                if tag not in paths:
                    out=dest/mode;rd=out/'read';rd.mkdir(parents=True,exist_ok=True)
                    build_record(n,s,task,checks,src,z,rd,dict(score=row),True,(xyz,objects,edits))
                    rec=io.read(rd/'verified.json')
                    keys0+=[mode+'/read/'+a0 for a0 in ['verified.json','images.npz','results.csv']]
                    if rec['verified']:
                        cal=out/'cal';cal.mkdir(exist_ok=True)
                        process(s,task,checks,src,rec,rd,cal,(xyz,objects,edits))
                        keys0+=[mode+'/cal/'+a0 for a0 in ['verified.json','calibration.npz','results.csv']]
                    paths[tag]=mode
                links[mode]=paths[tag]
        v.write(dest/'verified.json',dict(files={k:io.sha(dest/k) for k in keys0},source=io.sha(src/'joint.json'),
                task=task,selected=best,possible=possible,links=links,code=io.sha(Path(__file__))))
        files[str(ix)]=io.sha(dest/'verified.json')
        print('TEST',n,ix,len(files),int(possible),max(x['exact_area'] for x in tested),best['name'],best['chosen0'],best['chosen1'],
              max(r['n1'] for r in tested),round(time.monotonic()-t,1),flush=True)
    v.write(d/'sealed.json',dict(scan=n,rank=rank,plan=io.sha(d/'planned.json'),files=files,source=h,code=io.sha(Path(__file__)),
          seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,rank,len(files),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--rank',required=True,choices=[0,1],type=int)
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:solve2(n,a.rank)
