"""R12B: evaluate every preregistered trajectory under both surface actions.
Distinct ray-accurate masks, full calibrated Gaussian renders and common motion.
Each paired verdict and frame trace is sealed before summary.
"""
from pathlib import Path
import torch,time,csv,argparse,collections
import numpy as np
from . import real_anchor_surface as io,r6_candidate_volume as v
from .r11_probe import load
from .r11_pair import routes
from .r7_mesh import NS,IDS,folder
from .r6_weak_fast import table
from .r12_plan import task_list,modes,paths

def read_rows(n):
    base=folder('R12')/'12A'/f'scan{n}';p=io.read(base/'sealed.json')
    tasks,h=task_list(n);assert p['source']==h and len(tasks)==p['tasks']
    if not tasks:return {},io.sha(base/'sealed.json')
    r=list(csv.DictReader(io.verified(base/'proposals.csv',p['files']['proposals.csv']).open()))
    index={(int(q['ix']),int(q['start']),q['name']):q for q in r}
    assert len(index)==len(r)==p['rows']
    return index,io.sha(base/'sealed.json')
def pack_modes(task,checks,pp):
    objects=[];edits=[]
    for mode in ['E','B']:
        rec=io.read(io.verified(pp/mode/'audit.json',checks[mode]))
        assert rec['isolated'] and rec['task']==task and rec['gaussian']['rollback_rows_shared']
        objects.append(io.mesh_scene(io.verified(pp/mode/'patch.ply',rec['patch']),2)[1])
        with np.load(io.verified(pp/mode/'delta.npz',rec['gaussian']['delta_sha256'])) as z:
            edits.append({k:z[k] for k in z.files})
    xyz=modes(task,checks,pp).reshape(2,-1,3)
    return xyz,objects,edits
def measure(q,rec):
    wanted=[int(float(q['first'])),int(float(q['last']))]
    pairs=rec['pairs'];areas=np.array(rec['areas'])
    x=next((p for p in pairs if p['frames']==wanted),None)
    out=dict(exact_area=int(np.sort(areas.min(1))[-2]),ready_frames=int((areas.min(1)>=64).sum()),
             same_frame_pairs=len(pairs),G_pairs=sum(bool(p['counts'][0]) for p in pairs),
             chosen0=0 if x is None else x['counts'][0],chosen1=0 if x is None else x['counts'][2],
             chosen2=0 if x is None else x['counts'][3],chosen_motion=0. if x is None or not x['counts'][0] else x['median_motion'])
    for k,key in enumerate(['n0','n05','n1','n2','n4']):out[key]=max([0]+[p['counts'][k] for p in pairs])
    out['best_median']=max([0.]+[p['median_motion'] for p in pairs if p['counts'][0]])
    out['max_point']=max([0.]+[p['max_motion'] for p in pairs if p['counts'][0]])
    return out
def run(n,rank):
    torch.set_num_threads(2)
    t=time.monotonic();d=folder('R12')/'12B'/f'scan{n}'/f'rank{rank}';d.mkdir(parents=True,exist_ok=True)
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
    a=argparse.ArgumentParser();a.add_argument('--rank',type=int,choices=(0,1),required=True)
    a.add_argument('--scan',nargs='+',choices=NS,type=int,required=True)
    p=a.parse_args()
    for n in p.scan:run(n,p.rank)

