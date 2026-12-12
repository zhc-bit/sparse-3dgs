"""Scoring-only R11A. Characterize the frozen front, alternatives and shared errors.
Do not emit oracle masks or corrected coordinates. Independently replay cast rays.
"""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from . import real_anchor_surface as io
from .r7_mesh import NS,IDS,folder,grid_mesh
from .r7_score import rays,table,summarise,measures
from .r8_blocks import hits
from .r8_recheck import tri,cast
from .r9_direct import readmap
from .r10_strata import classify
ARMS={'direct':'10B','allcombined':'10B2','cross_flat':'10C2'}
def by_source(n,arm,bank):
    v=[readmap(n,c) for c in IDS]
    counts=[len(grid_mesh(a,a['direct'])[1]) for a in v]
    assert sum(counts)==bank['direct']['faces']
    if arm=='allcombined':
        counts+=[bank['donly']['faces']-sum(counts),bank['allcombined']['faces']-bank['donly']['faces']]
    if arm=='cross_flat':
        src=folder('R10')/f'10C2/scan{n}'
        r=io.read(src/'sealed.json')
        with np.load(io.verified(src/'selection.npz',r['selection'])) as q:
            counts+=[int(q[k].sum()) for k in ('donly','flat','main')]
    assert sum(counts)==bank[arm]['faces']
    return np.cumsum(counts)
@torch.no_grad()
def analyze(rid,fac,z,end,gt,first,face,regions):
    dev='cuda';ten=lambda a:torch.as_tensor(a,device=dev)
    r=ten(rid);q=ten(z);Y=ten(gt);N=len(Y)
    A=ten(first);use=torch.isfinite(A)
    def reduce(idx,arr,size):
        out=torch.full((size,),torch.inf,device=dev,dtype=torch.float64)
        return out.scatter_reduce_(0,idx,arr,'amin',include_self=True)
    # One closest depth per original view, or appended source, and all alternatives.
    col=ten(np.searchsorted(end,fac,side='right'))
    source=reduce(r*6+col,q,N*6).reshape(N,6)
    D=source[:,:3]
    minimum=source.min(1).values;check=torch.isfinite(minimum)&use
    delta=(minimum-A).abs()
    mismatch=(check&(delta>.1))|(torch.isfinite(minimum)!=use)
    best=reduce(r,(q-Y[r]).abs(),N)
    e=torch.where(use,(A-Y).abs(),torch.inf)
    best=torch.minimum(e,best)
    E=e.clamp_max(200)
    fsrc=ten(np.searchsorted(end,face,side='right'))
    rows={}
    def inspect(gap):
        near=torch.isfinite(D)&((D-A[:,None]).abs()<=gap)
        total=near.long().sum(1)
        vals=torch.where(near,D,torch.inf).sort(1).values
        mean=torch.where(near,D,0.).sum(1)/total.clamp_min(1)
        med=torch.where(total==3,vals[:,1],mean)
        active=(total>=2)&(fsrc<3)&use
        new=torch.where(active,med,A)
        f=torch.where(use,(new-Y).abs(),torch.inf)
        return total,active,E-f.clamp_max(200),f
    ct,active,g5,five=inspect(5.)
    num,live,g20,twenty=inspect(20.)
    alt=torch.minimum(e,best)
    base={'all':torch.ones_like(use),'miss':~use,'near20':A<Y-20.,'far20':A>Y+20.,
           'good5':e<=5.,'mid5_20':(e>5.)&(e<=20.),'close5':active,'close20':live,
           'three5':(ct==3)&(fsrc<3)&use,'three20':(num==3)&(fsrc<3)&use,
           'single':(num==1)&use&(fsrc<3),'wrong_source':(fsrc<3)&(e>20.)&use,
           'center':(fsrc<3)&use,'bridge':(fsrc==3)&use,'flap':(fsrc==4)&use,'ring':(fsrc==5)&use,'mismatch':mismatch}
    for key0 in ('crop_visible','new_visible','full_occ','full_out','uncertain','robust_all3'):
        base[key0]=ten(regions[key0])
    base['visible_wrong']=base['crop_visible']&(e>20.)&use
    base['visible_miss']=base['crop_visible']&~use
    shifts=[-5.,-2.,-1.,1.,2.,5.]
    diff=torch.where(use,A-Y,0.)
    for key,m in base.items():
        valid=m&use;on=int(valid.sum())
        def count(mask):return int((m&mask).sum())
        def part(x):return float(x[m].sum()/N)
        record=dict(n=int(m.sum()),hit=on,too_near=count(A<Y-5),too_far=count(A>Y+5),
            before20=count(A<Y-20),after20=count(A>Y+20),within5=count(e<=5.),within20=count(e<=20.),
            L=part(E),oracle=part(E-alt.clamp_max(200)),rescue=count((e>20)&(alt<=20)),
            net5=part(g5),net20=part(g20),hurt20=count((e<=20.)&(twenty>20.)),
            improve20=count((e>20.)&(twenty<=20)),offset=float(diff[valid].median()) if on else None,
            mean_signed=float(diff[valid].clamp(-20,20).mean()) if on else None)
        for b in shifts:
            change=torch.where(use,E-(diff+b).abs().clamp_max(200),0.)
            record['shift%+d'%b]=part(change)
        rows[key]=record
    return rows
def scene(n):
    t=time.monotonic();key=f'scan{n}';d=folder('R11')/'11A'/key;d.mkdir(parents=True,exist_ok=True)
    if (d/'verified.json').exists():raise FileExistsError(d)
    ray,y,_,_,held=rays(n)
    groups,checks=classify(n,ray[:,:3]+ray[:,3:]*y[:,None]*.001)
    rows=[];trace={}
    for arm,stage in ARMS.items():
        root=folder('R10');lock=root/('6F'+stage)/'frozen.json'
        b=io.read(lock)[key];e=root/stage/key/'eval';rec=io.read(e/'complete.json');assert rec['bank']==io.sha(lock)
        with np.load(io.verified(e/'all.npz',rec['arrays'])) as q:
            np.testing.assert_array_equal(q['gt'],y);expected=q[arm]
        mesh,S=tri(b[arm]);v,face=cast(S,ray)
        np.testing.assert_allclose(v,expected,atol=.001,rtol=0,equal_nan=True)
        r,f,z=hits(S,ray)
        end=by_source(n,arm,b)
        result=analyze(r,f,z,end,y,v,face,groups)
        trace[arm]=dict(mesh=b[arm]['sha'],lock=rec['bank'],hits=len(r),faces=end.tolist(),reference=rec['arrays'])
        for part,row in result.items():rows.append(dict(scan=n,arm=arm,part=part,**row))
        print('LAYER',n,arm,len(r),result['mismatch']['n'],*[round(result['all'][k],5) for k in ('L','oracle','net5','net20')])
        del mesh,S,r,f,z
    table(d/'groups.csv',rows)
    io.put(d/'verified.json',dict(code=io.sha(Path(__file__)),held=held,inputs=checks,trace=trace,table=io.sha(d/'groups.csv'),
          seconds=time.monotonic()-t,device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()))
def summary():
    import csv
    d=folder('R11')/'11A';rows=[]
    for n in NS:
        q=d/f'scan{n}';rec=io.read(q/'verified.json')
        for r in csv.DictReader(io.verified(q/'groups.csv',rec['table']).open()):
            rows.append({k:(v if k in ['arm','part'] else (float(v) if v else None)) for k,v in r.items()})
    table(d/'scenes.csv',rows)
    avg=summarise(d/'summary.csv',['arm','part'],rows,list(rows[0])[3:])
    for a in avg:
        if a['part'] in ['all','near20','far20','close5','close20','single','three5','mid5_20','visible_miss','visible_wrong','bridge','flap','ring','mismatch']:
            print(a['arm'],a['part'],*(round(a[k]*4 if k in ['n','rescue','hurt20'] else a[k],4) if a[k] is not None else '-' for k in
              ('n','L','oracle','rescue','net5','net20','hurt20','offset','shift+1','shift+2')))
    io.put(d/'verified.json',dict(code=io.sha(Path(__file__)),table=io.sha(d/'scenes.csv'),summary=io.sha(d/'summary.csv')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS)
    q=p.parse_args()
    if q.scan:
        for n in q.scan:scene(n)
    else:summary()

