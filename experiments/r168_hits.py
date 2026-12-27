"""Verify exact view depths, separate gains and losses including missed rays; no prediction changes."""
import csv,sys,os,gc
from pathlib import Path
from unittest.mock import patch
from experiments import r43_record as R,r33_full as V
import torch
import r48_eval as E
from experiments.r46_kviews import M,R as engine,Q
J=E.J;D=J/'reports/168';P=R.sha(Path(__file__))
S=D/'c955a419a7c7'
G=R.read(J/'results/52/build/all-sealed.json','cb41d38c04a0b1e3d4409604792f775a9003a83c40ba07b2d8879da1711c7dc8')
a,h=E.records(J/'results/R168A','all',['Pile','MeanPile'])
assert a=='552d9dbe63667d2cfe0739ff37195beae27ee27a05df82671258eea62d5f76e9'
def load(n,tag):
    if tag=='K5':
        z=G['dtu'][str(n)]['fields'][tag];f=R.ROOT/z['path'];m=z['sha']
        d=J/f'results/52/score/views/K5/scan{n}/details'
    else:
        z,p=h[tag][n];f=p/'field.json';m=z['model'];d=S/tag/f'views/scan{n}'
    R.match(f,m);R.verify(d)
    hashes={int(x['camera']):x['z'] for x in csv.DictReader((d/'hash.csv').open())}
    checks={(int(x['camera']),x['part']):x for x in csv.DictReader((d/'metrics.csv').open())}
    assert len(hashes)==25 and len(checks)==50
    return M.fetched(f.parent,m),hashes,checks
@torch.no_grad()
def scene(n):
    engine.setup()
    with patch.object(E.A.E.L,'BASE',E.A.E.TRUTH.parent):
        data,_=E.A.E.bank(n)
    models={t:load(n,t) for t in ['K5','Pile','MeanPile']}
    rows=[]
    for v,k,e,im,y,sub in data:
        view=engine.P.View('score',k,e,1200,1600,'readout',-1)
        c=Q.center(view);err={}
        for t,(obj,hashes,checks) in models.items():
            with M.strict():r=engine.render(Q.uniform(obj.geo,obj.run(c)),view)
            assert V.msha(r['z'])==hashes[v]
            err[t]=(V.depths(r['z'].squeeze())-y.double()).abs()
        for part,(mask,_) in sub.items():
            ok=mask&(y>0);count=int(ok.sum())
            for t,(obj,hashes,checks) in models.items():
                q=checks[v,part]
                assert count==int(q['n']) and all(int(((err[t]<=u)&ok).sum())==int(q['within'+str(u)]) for u in (1,5))
            for t,b in [('Pile','K5'),('MeanPile','K5'),('Pile','MeanPile')]:
                row=dict(scan=n,camera=v,part=part,tag=t,base=b,n=count)
                for u in (1,5):
                    x=err[t]<=u;z=err[b]<=u
                    row['h'+str(u)]=int((x&ok).sum());row['gain'+str(u)]=int((x&~z&ok).sum());row['lost'+str(u)]=int((z&~x&ok).sum())
                rows.append(row)
    assert len(rows)==150
    f=D/P[:12]/f'hits{n}.csv';R.table(f,rows)
    print('HITS',n,R.sha(f),flush=True)
    return R.sha(f)
if __name__=='__main__':
    i=int(sys.argv[1]);assert i in (0,1)
    seals={}
    for n in E.sets['all'][i::2]:
        seals[str(n)]=scene(n);gc.collect();torch.cuda.empty_cache()
    R.put(D/P[:12]/f'side{i}.json',dict(code=P,scans=seals))
    print('HITDONE',i,R.sha(D/P[:12]/f'side{i}.json'),flush=True)
