"""Post-freeze 48B/C and later. Identical pinned DTU metric and tail analysis.
A second lookup of the same source/query arrays may reuse the exact distances
only after rehashing both operands. Cache is in RAM and limited to one mesh.
"""
import csv,time,gc,os,sys,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import r48_score as A
from experiments import r43_record as R,r39_formal as F
from experiments.r46_fifteen import DEV,SIX,NEW
from experiments.dtueval_chunked import fingerprint
J=A.J;HERE=Path(__file__).resolve()
sets=dict(dev=DEV,six=SIX,rest=NEW,all=DEV+SIX+NEW)
def norm(x):return fingerprint(np.ascontiguousarray(x,dtype=np.float64))['sha256']
def measured(root,n,pin,reuse=True):
    dest=root/f'fixed23/scan{n}/K5'
    if (dest/'proof.json').exists():return A.metrics(root,n,pin)
    lookup={};detail=[];fn=F.Engine.kneighbors
    def checked(self,query,n_neighbors,return_distance):
        assert n_neighbors==1 and return_distance and self.mode=='cuda'
        key=norm(self.ref),norm(query)
        if key in lookup and reuse:
            x,g=lookup[key]
            assert fingerprint(x[0])==g
            hit=True
        else:
            x=fn(self,query,n_neighbors,return_distance);g=fingerprint(x[0])
            assert x[1] is None
            lookup[key]=(x,g);hit=False
        detail.append(dict(ref=key[0],query=key[1],out=g,reused=hit))
        return x
    with patch.object(F.Engine,'kneighbors',checked):
        result=A.metrics(root,n,pin)
    R.put(dest/'distance-audit.json',dict(reuse=reuse,events=detail,program=R.sha(HERE)))
    print('DISTANCES',n,len(detail),sum(v['reused'] for v in detail),flush=True)
    return result
def records(src,group,tags):
    marker=R.checked(src/(group+'-sealed.json'))
    lock=R.read(marker)
    assert set(lock)==set(map(str,sets[group]))
    pack={a:{} for a in tags}
    for n in sets[group]:
        x=src/f'scan{n}';seal=R.read(x/'sealed.json',lock[str(n)])
        for tag in tags:
            d=x/tag
            v=R.read(d/'verified.json',seal['cells'][tag])
            assert v['request']['scan']==n
            a=dict(scan=n,model=v['field']['sha'],geometry=v['field']['geometry'],mesh=v['mesh']['sha'])
            A.verify(d,a);assert v['files']['median.npz']==R.sha(d/'median.npz')
            pack[tag][n]=(a,d)
    return R.sha(marker),pack
def run(task,group,tags,mode):
    assert task.replace('-','').isalnum() and all(t.replace('-','').isalnum() for t in tags)
    assert mode in ('geo','views','both','fullgeo')
    assert len(tags)==len(set(tags))
    src=J/'results'/task
    pin,pack=records(src,group,tags)
    base=J/'results'/(task+'-score')/group
    note=dict(source=pin,tags=list(tags),program=R.sha(HERE),score=R.sha(Path(A.__file__)),seed=23,runner=R.sha(Path(A.E.__file__)),mode=mode)
    R.put(base/(mode+'-plan.json'),note)
    print('BEGIN',task,group,pin,len(tags),flush=True)
    rows=[]
    for n in sets[group]:
        for tag in tags:
            t=time.monotonic()
            root=base/tag
            A.route(root,pack[tag],pin)
            row=dict(scan=n,tag=tag)
            if mode!='views':
                p=measured(root,n,pin,mode!='fullgeo')
                row.update({k:v for k,v in p.items() if k not in ('arm','source')})
            if mode in ('both','views'):
                A.E.views(n,pin)
                summary=root/f'views/scan{n}/summary.csv'
                x,=list(csv.DictReader(summary.open()))
                row.update({k:float(v) for k,v in x.items() if k not in ('arm','scan')})
            rows.append(row);gc.collect()
            print('DONE',n,tag,round(time.monotonic()-t,2),flush=True)
        R.table(base/f'{mode}-{n}.csv',[r for r in rows if r['scan']==n])
        print('GROUP',n,*[format(r['keep' if mode!='views' else 'fg_psnr'],'.7f') for r in rows if r['scan']==n],flush=True)
    R.table(base/(mode+'.csv'),rows)
    print('COMPLETE',task,mode,group,len(rows),R.sha(base/(mode+'.csv')),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3].split(','),sys.argv[4])
