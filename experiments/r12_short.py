"""R12C3. Apply the exact same trajectory search and full renderer to 12C2 only.
Recheck the 4-pixel strip parent. No scores or visibility masks transfer from R11.
"""
import argparse,csv,time
from pathlib import Path
import numpy as np
import torch
from . import real_anchor_surface as io,r6_candidate_volume as v
from .r12_plan import estimate,inputs,prior10,tri,table,modes,paths,folder,NS,IDS
from .r12_exact import measure,pack_modes
from .r12_verify import load
from .r11_pair import routes
def task_list(n):
    d=folder('R12')/'12C2'/f'scan{n}'
    a=io.read(d/'sealed.json')
    result=[]
    for row in a['rows']:
        if not all(row['guard']):continue
        j=row['ix'];p=d/f'task{j}'
        q=io.read(io.verified(p/'joint.json',a['files'][str(j)]))
        assert row['reused'] is None
        result.append((q['task'],q['checks'],p))
    return result,io.sha(d/'sealed.json')
def plan(n):
    t=time.monotonic()
    d=folder('R12')/'12C3P'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    tasks,h=task_list(n)
    views,obs,box,data,source=inputs(n)
    parent=prior10(n,'10B',['flat_short'])['flat_short']
    mesh,S=tri(parent);files={};rows=[]
    for task,checks,path in tasks:
        xyz=modes(task,checks,path)
        for c in IDS:
            r,z=estimate(S,xyz,views,c,task)
            p=d/('task%d-v%d.npz'%(task['ix'],c));io.npz_atomic(p,**z)
            files[p.name]=io.sha(p);rows+=r
            print('PER',n,task['ix'],task['camera'],c,round(r[0]['old_B'],4),len(r),*[round(max(t['score'] for t in r if gate(t)),2) for gate in
                 [lambda t:t['family']=='legacy',lambda t:not t['family'].startswith('long'),lambda t:True]],flush=True)
    if rows:table(d/'proposals.csv',rows);files['proposals.csv']=io.sha(d/'proposals.csv')
    v.write(d/'sealed.json',dict(scan=n,code=io.sha(Path(__file__)),rows=len(rows),tasks=len(tasks),parent=parent,
        files=files,inputs=source,source=h,peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('COMPLETE',n,len(rows),time.monotonic()-t,flush=True)
def read_rows(n):
    base=folder('R12')/'12C3P'/f'scan{n}';p=io.read(base/'sealed.json')
    tasks,h=task_list(n);assert p['source']==h and len(tasks)==p['tasks']
    if not tasks:return {},io.sha(base/'sealed.json')
    r=list(csv.DictReader(io.verified(base/'proposals.csv',p['files']['proposals.csv']).open()))
    index={(int(q['ix']),int(q['start']),q['name']):q for q in r}
    assert len(index)==len(r)==p['rows']
    return index,io.sha(base/'sealed.json')
def run(n,rank):
    torch.set_num_threads(2)
    t=time.monotonic();d=folder('R12')/'12C3R'/f'scan{n}'/f'rank{rank}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    pool,_=task_list(n);pool=pool[rank::2];rows,h=read_rows(n)
    signatures={};s=None
    if pool:s=load(n,d)
    print('PLAN',n,rank,len(pool),flush=True)
    allrows=[]
    for task,checks,pp in pool:
        ix=task['ix']
        start=time.monotonic()
        tgt=d/f'task{ix}';tgt.mkdir(exist_ok=True)
        if (tgt/'verified.json').exists():
            rec=io.read(tgt/'verified.json')
            assert rec['source']==h and rec['code']==io.sha(Path(__file__))
            io.verified(tgt/'traces.json',rec['trace'])
            with io.verified(tgt/'tested.csv',rec['scores']).open() as f:allrows+=list(csv.DictReader(f))
            signatures[str(ix)]=io.sha(tgt/'verified.json')
            continue
        first=pack_modes(task,checks,pp);trace={};scores=[]
        cameras=[task['camera']]+[i for i in IDS if i!=task['camera']]
        for c in cameras:
            paths0=list(paths(s.views,c,np.array(task['center'])))
            candidates=[(name,path) for name,group,path in paths0]
            trial=routes(s,task,*first,candidates)
            for name,family,path in paths0:
                rec=trial[name];value=rows[ix,c,name]
                assert value['family']==family and int(value['source'])==task['camera']
                result=measure(value,rec)
                scores.append(dict(scan=n,**value,**result))
                trace[str(c)+'/'+name]=rec
            print('EXACT',n,ix,c,len(trial),max(a['exact_area'] for a in scores if int(a['start'])==c),
                sum(a['n0']>0 for a in scores if int(a['start'])==c),round(time.monotonic()-start,1),flush=True)
        assert len(scores)==sum(i==ix for i,c,name in rows)
        v.write(tgt/'traces.json',trace);table(tgt/'tested.csv',scores)
        v.write(tgt/'verified.json',dict(ix=ix,source=h,code=io.sha(Path(__file__)),scores=io.sha(tgt/'tested.csv'),
           trace=io.sha(tgt/'traces.json'),actions=checks,seconds=time.monotonic()-start))
        allrows+=scores;signatures[str(ix)]=io.sha(tgt/'verified.json')
    v.write(d/'sealed.json',dict(scan=n,rank=rank,code=io.sha(Path(__file__)),files=signatures,elapsed=time.monotonic()-t,
         parent=h,rows=len(allrows),peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,rank,len(allrows),time.monotonic()-t,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--rank',type=int,choices=(0,1))
    a.add_argument('--scan',nargs='+',choices=NS,type=int,required=True)
    p=a.parse_args()
    for n in p.scan:
        if p.rank is None:plan(n)
        else:run(n,p.rank)

