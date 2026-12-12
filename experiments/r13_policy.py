"""R13B. A paired one-query policy on curved candidate profiles with archived full-image tests."""
from .r13_curve import *
from . import r12_plan as plan, r12_reader as reader, r12_unmix as phot
from .r12_exact import measure,table,pack_modes
from .r11_pair import routes
import cv2,csv
def source(n,stage='13A'):
    root=folder('R13')/stage/f'scan{n}';pool=[];parents={}
    for rank in (0,1):
        p=root/f'rank{rank}'
        sig=io.read(p/'sealed.json');parents[str(rank)]=io.sha(p/'sealed.json')
        assert [x['ix'] for x in sig['rows']]==io.read(io.verified(p/'planned.json',sig['plan']))['ids']
        for row in sig['rows']:
            if not all(row['guard']):continue
            j=row['ix'];q=p/f'task{j}'
            x=io.read(io.verified(q/'joint.json',sig['files'][str(j)]))
            pool.append((x['task'],x['checks'],q))
    return sorted(pool,key=lambda t:t[0]['ix']),parents
def solve2(n,rank):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    t=time.monotonic()
    d=folder('R13')/'13B'/f'scan{n}'/f'rank{rank}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    pool,h=source(n);pool=pool[rank::2];files={}
    v.write(d/'planned.json',dict(ids=[task['ix'] for task,_,_ in pool],sources=h,code=io.sha(Path(__file__))))
    if pool:
        s=load(n,d)
        ref=prior10(n,'10B',['direct','flat_short']);ref['flat']=ref['flat_short']
        lab=end_table(n,ref,s.mesh,s.maps)
        keys={(w,int(k[0])):k for w,L in SIZES for k in chunks(lab,w)}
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
        w,L=task['w'],task['L'];k=keys[w,task['first']]
        a=item(lab,k,L,s.verts,s.maps)
        z,_=curved(a,s.maps,task['offset_mm'],L)
        z['faces']=topology(w,L,z['i'])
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
        possible=any(int(x['n0']) for x in tested)
        passed=False
        if possible:
            tgt=dest/'read';tgt.mkdir(exist_ok=True)
            reader.build_record(n,s,task,checks,src,z,tgt,{'score':best},possible)
            keys0+=['read/verified.json','read/images.npz','read/results.csv']
            rec=io.read(tgt/'verified.json')
            passed=bool(rec['verified'])
            if passed and rec['eligible'] and rec['pred']>0:
                clr=dest/'cal';clr.mkdir(exist_ok=True)
                phot.process(s,task,checks,src,rec,tgt,clr)
                keys0+=['cal/verified.json','cal/calibration.npz','cal/results.csv']
        v.write(dest/'verified.json',dict(files={k:io.sha(dest/k) for k in keys0},source=io.sha(src/'joint.json'),
                task=task,selected=best,possible=possible,exported=passed,code=io.sha(Path(__file__))))
        files[str(ix)]=io.sha(dest/'verified.json')
        print('TEST',n,ix,len(files),int(possible),int(passed),best['name'],best['chosen0'],best['chosen1'],round(time.monotonic()-t,1),flush=True)
    v.write(d/'sealed.json',dict(scan=n,rank=rank,plan=io.sha(d/'planned.json'),files=files,source=h,code=io.sha(Path(__file__)),
          seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,rank,len(files),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--rank',required=True,choices=[0,1],type=int)
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:solve2(n,a.rank)
