"""Stream post-seal DTU evaluation into mutually disjoint subdirectories.
Join invokes the unmodified full evaluator which rechecks every existing artifact.
No changes to samplers, cameras, seeds or metric code.
"""
import csv,sys,time,gc
from pathlib import Path
import r48_eval as E
from r48_eval import R,A,J,sets
VERSION=R.sha(Path(__file__).resolve())
def chunk(task,group,part,total):
    src=J/'results'/task;assert task.isalnum() and group in sets and 0<=part<total<=4
    tags=R.read(src/(group+'.json'))['arms']
    assert tags and all(t.isalnum() for t in tags)
    assert len(set(tags))==len(tags)
    lock,data=E.records(src,group,tags)
    base=J/'results'/(task+'-score')/group
    job=dict(source=lock,runner=R.sha(E.HERE),version=VERSION,part=part,total=total,tags=tags,scenes=list(sets[group]))
    root=base/'shards'/str(part);R.put(root/'request.json',job)
    evidence={};todo=[(n,t) for n in sets[group] for t in tags][part::total]
    for n,t in todo:
        tic=time.monotonic();q=base/t
        A.route(q,data[t],lock);row=E.measured(q,n,lock)
        A.E.views(n,lock);x=q/f'views/scan{n}'
        R.verify(x);m=q/f'fixed23/scan{n}/K5'
        evidence[f'{n}-{t}']=dict(geometry=R.sha(m/'proof.json'),rgb=R.sha(x/'verified.json'))
        print('SCORED',n,t,round(row['keep'],7),round(time.monotonic()-tic,2),flush=True);gc.collect()
    R.put(root/'sealed.json',dict(job=job,outputs=evidence))
    print('END',part,len(todo),flush=True)
def join(task,group,total):
    src=J/'results'/task;tags=R.read(src/(group+'.json'))['arms']
    base=J/'results'/(task+'-score')/group
    sealed=R.sha(src/(group+'-sealed.json'));alljobs=set()
    for j in range(total):
        v=R.read(base/f'shards/{j}/sealed.json');req=v['job']
        assert req['source']==sealed and req['version']==VERSION and req['total']==total and req['part']==j
        for t,d in v['outputs'].items():
            n,tag=t.split('-',1)
            R.match(base/tag/f'fixed23/scan{n}/K5/proof.json',d['geometry'])
            R.match(base/tag/f'views/scan{n}/verified.json',d['rgb'])
            assert t not in alljobs;alljobs.add(t)
    assert alljobs=={f'{n}-{t}' for n in sets[group] for t in tags}
    E.run(task,group,tags,'both')
if __name__=='__main__':
    task,group,mode,n=sys.argv[1:];n=int(n)
    if mode=='join':join(task,group,n)
    else:chunk(task,group,int(mode),n)
