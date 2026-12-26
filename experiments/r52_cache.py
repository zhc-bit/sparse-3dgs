"""52C timing appendix, after a node change. No reference access, quality measurements or selection.
Same K5 downstream, isolated new process per (scene,condition), one setup pass
and three measured repeats. Paired order fixed by registration, not quality.
"""
import sys,os,copy,statistics as st
from pathlib import Path
from unittest.mock import patch
import r52_resident as X
from r52_resident import A,F,W,K,J,sha,read,R,SIX,Q
import r52_paired as T
HERE=Path(__file__).resolve()
assert sha(Path(X.__file__).resolve())=='aecda7728ccb4052d3f6891ecf9674a364407eff24166c7ee625a08bc74749a4'
LABELS=('weights','cache')
ROOT=J/'results/52/cost'/('reuse-'+sha(HERE)[:12])
def plan():
    A.confirm()
    closed=read(J/'results/52/build/closed.json')
    assert closed['lock']==sha(A.LOCK) and closed['gate']=='cb41d38c04a0b1e3d4409604792f775a9003a83c40ba07b2d8879da1711c7dc8'
    hardware=W.query('gpu','name,uuid,driver_version,memory.total')
    assert 'A100' in hardware and '81920' in hardware
    order=[[n,t] for i,n in enumerate(SIX) for t in LABELS[::1 if i%2==0 else -1]]
    return dict(program=sha(HERE),timer=sha(Path(X.__file__).resolve()),supplement=F.verify(),lock=closed,order=order,
        device=hardware,caching='Identical photos, original camera load and field checks retained. weights recomputes D7 every time. cache clones all pre-deformation numpy arrays in system RAM from its own excluded setup pass. No trained field reused. Memory held by weights in both.',
        readout='Time only, fresh process and one cold setup excluded per cell, 3 repeats each. No reuse of input cache across camera sets. All measured repeats rebuild and verify field and mesh. Paired scene means, not pooled wall times. No use for first-run quality.')
def worker(n,tag,start,t):
    from experiments import r46_kclock as Z
    import numpy as np
    assert t in LABELS and n in SIX
    spec=read(ROOT/'plan.json')
    assert spec['program']==sha(HERE) and [n,t] in spec['order']
    original=Z.native.estimate
    saved={};events=[]
    names=('sensors.csv','matches.csv','intrinsics.json')
    def take(trip,api,model,net,m,d):
        assert m is None and len(events)<4
        hit=(t=='cache' and len(events)>0)
        if not hit:
            value=original(trip,api,model,net,m,d)
            if t=='cache':
                w,s,_=value
                assert not saved and w['z'].size==1016064
                assert all(isinstance(v,np.ndarray) and not v.dtype.hasobject for v in w.values())
                saved.update(data=copy.deepcopy(w),summary=copy.deepcopy(s),files={k:(d/k).read_bytes() for k in names},
                    size=sum(v.nbytes for v in w.values())+sum((d/k).stat().st_size for k in names))
        else:
            for key,b in saved['files'].items():
                with (d/key).open('xb') as f:f.write(b)
            value=copy.deepcopy(saved['data']),copy.deepcopy(saved['summary']),Z.torch.cuda.max_memory_allocated()
        events.append(dict(hit=hit,stored_host_payload=saved.get('size',0)))
        print('REUSE52_PASS',n,t,len(events)-1,hit,events[-1]['stored_host_payload'],flush=True)
        return value
    with patch.object(X,'OUT',ROOT/t),patch.object(Z.native,'estimate',take):
        X.worker(n,tag,start)
    assert [z['hit'] for z in events]==[False]+[t=='cache']*3
    R.put(ROOT/t/tag/'reuse.json',dict(plan=sha(ROOT/'plan.json'),n=n,tag=t,events=events))
def once(n,t):
    d=ROOT/t/f'resident-{n}-c3'
    with patch.object(X,'OUT',ROOT/t),patch.object(X,'HERE',HERE),patch.dict(os.environ,{'CACHE52_MODE':t}):
        rows=X.run(n)
    q=read(d/'reuse.json');assert q['plan']==sha(ROOT/'plan.json') and q['n']==n and q['tag']==t
    assert [z['hit'] for z in q['events']]==[False]+[t=='cache']*3
    assert len(rows)==4
    logs=[d/('warm'+str(j) if j else 'cold')/'verified.json' for j in range(4)]
    src=[read(p)['result']['source'] for p in logs]
    ref=read(J/f'results/52/build/K5/r1/fixed-{n}-c1/cold/verified.json')['result']['source']
    assert all(v==ref for v in src)
    for j,r in enumerate(rows):
        assert r['repeat']==j and r['receipt']==sha(logs[j])
        r.update(tag=t,host_bytes=q['events'][j]['stored_host_payload'],cache_hit=q['events'][j]['hit'],input_checks=len(ref),reuse=sha(d/'reuse.json'))
    z=rows[1:];avg=lambda k:st.mean(a[k] for a in z)
    item=dict(scan=n,tag=t,seconds=avg('seconds'),field=avg('field'),front=avg('t_depth_flow')-avg('t_load_native'),
        setup=rows[0]['seconds'],span=max(a['seconds'] for a in z)-min(a['seconds'] for a in z),
        peak=max(a['peak_b'] for a in z),host=z[0]['host_bytes'],bytes=avg('model_bytes'))
    print('REUSE52_CELL',n,t,round(item['seconds'],5),round(item['front'],5),item['host'],flush=True)
    return rows,item
def main():
    from r52_portable import pack
    spec=plan();R.put(ROOT/'plan.json',spec)
    assert not W.pids()
    data=[];stats=[]
    for n,t in spec['order']:
        rows,item=once(n,t)
        data+=rows;stats.append(item)
    assert len(data)==48 and len({(v['tag'],v['scan'],v['repeat']) for v in data})==48
    results={(r['scan'],r['tag']):r for r in stats}
    rows=[];cases=[]
    for n in SIX:
        w,c=[results[n,k] for k in LABELS]
        assert w['host']==0 and c['host']>0
        rows.append([n]+[format(x,'.6f') for k in ('seconds','field','front') for x in (w[k],c[k])]+[c['host']])
    for k in ('seconds','field','front','setup','span'):
        a,b=[[results[n,t][k] for n in SIX] for t in ('cache','weights')]
        y=T.dist(SIX,a,b,-1,True);cases.append(dict(metric=k,**y))
        print('REUSE52_PAIR',k,*[round(y[i],7) for i in ('mean_x','mean_y','ratio','ratio_lo95','ratio_hi95','p_exact','wins')],flush=True)
    R.table(ROOT/'all.csv',data);R.table(ROOT/'scene.csv',stats);R.table(ROOT/'pairs.csv',cases)
    R.put(ROOT/'values.json',dict(detail=data,scenes=stats,comparisons=cases))
    R.seal(ROOT,spec,[ROOT/k for k in ('all.csv','scene.csv','plan.json','values.json','pairs.csv')]+[ROOT/t/f'resident-{n}-c3/{k}.json' for n,t in spec['order'] for k in ('monitor','reuse')])
    R.verify(ROOT,spec)
    pack('reuse',['n','w','cache','wf','cf','wfront','cfront','host_B'],rows)
    print('REUSE52_DONE',len(data),sha(ROOT/'verified.json'),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]),sys.argv[3],float(sys.argv[4]),os.environ['CACHE52_MODE'])
    else:
        assert sys.argv[1:]==['time']
        main()
