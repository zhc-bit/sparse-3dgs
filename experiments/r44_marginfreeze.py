"""Register the existing read-only R44C2 action sets. A level already contains its scan field."""
from pathlib import Path
import numpy as np
from .r44_marginrun import task,rec,ARMS,code,rk,f,L,describe,registry,PIN,ind,book,validate
def close(name,source):
    allrows=[];arms={};commits=set()
    for tag in ARMS:
        rows=[];refs={}
        for n in rec.DEV:
            d=task.folder(n,tag);s=rec.verify(d);r=s['request'];h=rk.arr(d/'actions.npz')
            assert r['code']==code()['code'] and r['reference']==source['book'][str(n)] and r['previous']==PIN
            assert r['tag']==tag and r['scan']==n and s['hash']==L.digest(h)
            assert f.verify(h,h['task'],h['centres'],h['chosen']) and task.describe(n,h)==s['levels']
            assert s['proxy']==rec.read(d/'tokens.json') and describe(h)==rec.read(d/'tasks.json')['tasks']
            assert np.array_equal(f.exclusions(h['id'],h['task'],h['kind']),h['exclusions'])
            assert h['overlap'].shape==(84,len(h['centres']),len(h['centres']))
            assert s['proxy']['surfels']==int(h['chosen'].sum())<=r['cap']
            rows.extend(s['levels']);commits.add(r['commit'])
            refs[str(n)]=dict(reference=rec.sha(d/'verified.json'),pool=r['receipt'],digest=s['hash'],counts=s['levels'][-1])
            item=dict(s['levels'][-1],tag=tag,cap=r['cap'])
            for a,t in [('',s['proxy']),('base_',s['proxy']['base']),('matched_',s['proxy']['matched'])]:
                item.update({a+('proxy_'+k):t[k] for k in ('surfels','rays','cells','total')})
            allrows.append(item)
        assert commits=={'ea60d36396fe6d291dff685a8f50df1073a7bb09'}
        req=dict(tag=tag,pool='ind1',cap=f.CAP,scans=list(rec.DEV),anchor=ind.ORIGIN,book=refs,commit=next(iter(commits)))
        p=task.path(tag);rec.table(p/'summary.csv',rows);rec.seal(p,req,[p/'summary.csv']);rec.verify(p,req)
        arms[tag]=rec.sha(p/'verified.json')
    out=registry(name);req=dict(arms=arms,source=PIN,assembler=rec.sha(Path(__file__).resolve()),generation=next(iter(commits)),**code())
    rec.table(out/'totals.csv',allrows);rec.seal(out,req,[out/'totals.csv']);rec.verify(out,req)
    print('MARGINPIN44',name,len(allrows),rec.sha(out/'verified.json'),flush=True)

if __name__=='__main__':
    d=registry('compare2')
    close('compare2',book())
    assert len(validate('compare2',rec.sha(d/'verified.json')))==3
