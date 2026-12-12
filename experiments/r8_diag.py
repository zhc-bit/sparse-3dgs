"""Post-freeze analysis. Decompose attainable gains without feeding them back to the optimizer."""
from pathlib import Path
import numpy as np
import argparse
from .r8_blocks import hits
from .r7_mesh import folder,NS,scoped
from .r7_score import rays,measures,summarise
from .r6_weak_fast import table
from . import real_anchor_surface as io

METHODS=['closure','independent','greedy','single','first','union','no_guard']
def counts():
    r=folder('R8');f=r/'6F8B/frozen.json'
    bank=io.read(f)
    out=r/'8B'/'chains'
    out.mkdir(exist_ok=True)
    stat=[];rows=[]
    for n in NS:
        key=f'scan{n}';d=r/'8B'/key;v=io.read(d/'sealed.json')
        assert v['bank']==bank[key]
        for prefix,base in [('con','connected'),('ov','overlay')]:
            a=v['stats'][prefix]
            z=dict(scan=n,parent=base)
            for k,val in a.items():
                if type(val)==list:
                    for i,num in zip(['weak','multi','photo'],val):z[k+'_'+i]=num
                if type(val)==int:z[k]=val
            stat.append(z)
            masks=[]
            for name in METHODS:
                t=prefix+'_'+name;p=a['solvers'][name]
                assert bank[key][t]['sha']==p['mesh']
                with np.load(io.verified(d/(t+'-selection.npz'),p['selection'])) as q:
                    pick=q['removed']
                masks.append(pick)
                rows.append(dict(scan=n,parent=base,method=name,changed=int(len(pick)>0),
                    symdiff=len(np.setxor1d(masks[0],pick)),**{k:p[k] for k in
                     ('eligible','selected','done','multi_done','objective','price','reward','holes','moved','agree_lost',
                      'true5','true20','at_witness','confirmed','missed','incidental')}))
                if name!='no_guard':assert p['objective']<=a['solvers']['closure']['objective']
    table(out/'inputs.csv',stat);table(out/'solver.csv',rows)
    summary=[]
    for parent in ['connected','overlay']:
        ss=[q for q in stat if q['parent']==parent]
        print(parent,*[k+'='+str(sum(q[k] for q in ss)) for k in
              ('all_possible','all_eligible','all_multi','active_faces','multiray_faces','eligible_weak','eligible_multi','eligible_photo')])
        for method in METHODS:
            group=[q for q in rows if q['parent']==parent and q['method']==method]
            row=dict(parent=parent,method=method,**{k:sum(q[k] for q in group) for k in list(group[0])[3:]})
            summary.append(row)
            print(method,*[row[k] for k in ('selected','symdiff','done','multi_done','objective','confirmed','missed','holes','agree_lost')])
    table(out/'solver_total.csv',summary)
    io.put(out/'verified.json',dict(code=io.sha(Path(__file__)),bank=io.sha(f),stats=io.sha(out/'inputs.csv'),totals=io.sha(out/'solver_total.csv')))
def bound(n):
    r=folder('R8');d=r/'8B'/f'scan{n}';out=d/'limits';out.mkdir(exist_ok=True)
    if (out/'verified.json').exists():raise FileExistsError(out)
    bank=r/'6F8B/frozen.json';k=f'scan{n}';items=io.read(bank)[k]
    rec=io.read(d/'sealed.json');assert rec['bank']==items
    ray,y,weak,mask,checks=rays(n)
    rows=[]
    for base,prefix in [('connected','con'),('overlay','ov')]:
        m,scene=io.mesh_scene(io.verified(scoped(items[base]['path']),items[base]['sha']),2)
        rix,idx,z=hits(scene,ray)
        # Independent best remaining hit after a removable prefix. May ignore coupling.
        fz=io.cast(scene,ray,2)[0]*1000.
        e=measures(y,fz);L=np.minimum(e,200);near=fz<y-20
        first=np.r_[0,1+np.flatnonzero(np.diff(rix))]
        prior=np.full(len(y),np.inf)
        prior[rix[first]]=z[first]
        match=(np.isfinite(fz)==np.isfinite(prior))&(~np.isfinite(fz)|(np.abs(fz-prior)<.1))
        all0=np.full(len(m.triangles),False)
        with np.load(io.verified(d/f'{prefix}-chains.npz',rec['stats'][prefix]['file'])) as q:
            ids=q['candidates']; unlocked=ids[~q['locks']];free=ids[~q['immutable']]
        actions={'allhits':None,'candidate':ids,'fixed':free,'unlocked':unlocked}
        for sub in ['closure','independent','union','no_guard']:
            t=prefix+'_'+sub
            with np.load(io.verified(d/f'{t}-selection.npz',rec['stats'][prefix]['solvers'][sub]['selection'])) as h:
                actions[sub]=h['removed']
        for name,opt in actions.items():
            xx=all0.copy()
            if opt is None:xx[:]=True
            else:xx[opt]=True
            # Nearest immutable hit bounds the deepest reachable position.
            barrier=np.full(len(y),np.inf)
            ii=~xx[idx]
            np.minimum.at(barrier,rix[ii],z[ii])
            ii=z<=barrier[rix]+1.e-4
            best=L.copy();np.minimum.at(best,rix[ii],np.abs(y[rix[ii]]-z[ii]))
            best[~match]=L[~match]
            available=L-best
            j=xx[idx[first]]
            address=np.zeros(len(y),bool);address[rix[first]]=j
            sample=dict(scan=n,parent=base,mode=name,n=len(y),mismatch=int((~match).sum()),
              affected=int(address.sum()),covered_near=int((address&near).sum()),total_near=int(near.sum()),
              near_cost=float(L[near].sum()/len(y)),covered_cost=float(L[address&near].sum()/len(y)),
              best=float(available.mean()),best_near=float(available[near].sum()/len(y)),
              recover20=int(((L>20)&(best<=20)).sum()),L200=float(L.mean()))
            rows.append(sample)
        del scene,m
    table(out/'limits.csv',rows)
    io.put(out/'verified.json',dict(code=io.sha(Path(__file__)),bank=io.sha(bank),table=io.sha(out/'limits.csv'),gt=checks))
    print('bound',n,'ok',flush=True)
def finish():
    r=folder('R8');rows=[]
    import csv
    for n in NS:
        d=r/'8B'/f'scan{n}/limits'
        p=io.read(d/'verified.json')
        assert p['bank']==io.sha(r/'6F8B/frozen.json')
        for q in csv.DictReader(io.verified(d/'limits.csv',p['table']).open()):
            rows.append({k:v if k in ['mode','parent'] else float(v) for k,v in q.items()})
    out=r/'8B/chains';table(out/'limits_all.csv',rows)
    for q in summarise(out/'limits_mean.csv',['parent','mode'],rows,list(rows[0])[3:]):
        print(q['parent'],q['mode'],*[round(q[k],4) for k in ['mismatch','covered_near','total_near','near_cost','covered_cost','best','best_near','recover20']])
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['counts','bound','finish'])
    a.add_argument('--scan',type=int,choices=NS);p=a.parse_args()
    if p.mode=='counts':counts()
    if p.mode=='bound':bound(p.scan)
    if p.mode=='finish':finish()

