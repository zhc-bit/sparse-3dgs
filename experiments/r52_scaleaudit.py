"""Fixed-proposal, source-only resolution audit for R50P. Cannot create or select models.
A preconditioned tangent probe is not a fine-grid Adam trajectory or a quality score.
"""
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import torch,numpy as np,json,gc,csv
import r50_project as P,r50_feedback as G,r48_factor as B
from r48_front import R,J,k,init,load,read,sha
import r52_factor as reg
PROG=sha(Path(__file__))
ROOT=J/'reports/52-scale'/PROG[:12]
DIMS=[(16,21),(32,42),(63,84)]
NAMES=['base','fine32','fine63','both32','both63']
STEPS=[1,30,60,90,120,150,180]
def policy():
    return dict(program=PROG,parent=sha(P.OUT/'dev-sealed.json'),control=P.VERSION,stencil=G.PROG,scope=reg.verify(),
        steps=STEPS,scans=list(reg.DEV),views=[22,25,28],grids=[list(x) for x in DIMS],branches=NAMES,
        signal='Signed R50P reliable-set interval violation at identical raw proposals, before the original R50P projection.',
        readout='v = J diag(1/node_area) J^T e. Sample depth derivative after original tanh and original bounds, excluding exact boundary rows. Fine residual starts at zero around common logit.',
        units='Gauge mm. Report sum squared weak response / sum squared violated response. Per-source/step least squares projection onto v at the violated points only, aggregated by input energy per scan. No update, no claims of handling the inequality, no target access.',
        distinction='Both = mean of the coarse and fine sensitivities. Neither coverage nor lower coupling proves correct depth. Do not modify K5, any optimizer or any benchmark result.')
def val(x):return float(x.detach().cpu())
def nonzero(x):return int(x.sum().item())
class Grid:
    def __init__(self,h,w):
        self.h,self.w,self.n=h,w,h*w
        with patch.object(G,'GH',h),patch.object(G,'GW',w):
            ix,val0,_=G.stencil('cuda')
        self.i=ix;self.wt=val0.double()
        assert int(ix.min())==0 and int(ix.max())==self.n-1 and (self.wt>=0).all()
        assert (self.wt.sum(0)-1.).abs().max()<2e-7
        a=torch.ones((1,1,504,672),device='cuda',dtype=torch.float64)
        self.area=self.pool(a)
        assert self.area.min()>0 and abs(val(self.area.sum())-504*672)<.03
        t=torch.cos(torch.arange(self.n,device='cuda',dtype=torch.float64)*.173).view(1,1,-1)
        err=(G.expand(t.reshape(1,1,h,w))-self.sample(t)).abs().max()
        assert val(err)<2e-5,val(err)
        z=torch.sin(torch.arange(504*672,device='cuda',dtype=torch.float64)*.0067).view_as(a)
        assert abs(val((self.sample(t)*z).sum()-(self.pool(z)*t).sum()))<1e-7
    def pool(self,x):
        flat=x.flatten(2)
        result=x.new_zeros((x.shape[0],x.shape[1],self.n))
        for i,w in zip(self.i,self.wt):
            result.scatter_add_(-1,i.expand_as(flat),flat*w)
        return result
    def sample(self,x):
        return sum(x.index_select(-1,i)*w for i,w in zip(self.i,self.wt)).view(*x.shape[:2],504,672)
    def covered(self,mask):
        nodes=self.pool(mask[:,None].double())>0
        return self.sample(nodes.double())[:,0],nodes[:,0]
    def field(self,slopes,e):
        return (slopes*self.sample(self.pool(slopes*e[:,None])/self.area)).sum(dim=1)
def inspect(n,grids):
    src=P.OUT/f'scan{n}';d=ROOT/f'scan{n}'
    req=read(src/'sealed.json',read(P.OUT/'dev-sealed.json')[str(n)])
    mov=src/'move-Project'
    R.match(mov/'verified.json',req['moves']['Project']);R.verify(mov)
    spec=dict(scan=n,contract=sha(ROOT/'plan.json'),raw=req['moves']['Project'],members=req['regions'])
    if (d/'verified.json').exists():R.verify(d,spec);return
    R.match(src/'membership.npz',req['regions'])
    _,w,_=B.inputs(n);m=P.H.model(w);T=k.T
    data=load(src/'membership.npz')
    sel=T(data['active']).bool()
    sup=T(data['support']);ok=T(data['parallax'])>=1.
    weak=(sup<2)&ok;one=(sup==1)&ok;none=(sup==0)&ok;observed=(sup>=1)&ok
    assert not (sel&weak).any() and not (sel&~observed).any() and (one|none).equal(weak)
    a,b=T(data['ref']).unbind(1)
    direction=(sup==2)&(T(data['minimum'])>=1.)&((a-b).abs()<=1.5)&(a*b>0)&(a.abs()>1.5)&(b.abs()>1.5)
    candidates=direction&T(w['keep']).bool()
    assert not (candidates&sel).any()
    low,high=[T(data[t]) for t in ['low','high']]
    srows=[];rows=[];packs=[];areas=[]
    for grid in grids:
        protected,y=grid.covered(sel);anyobs,z=grid.covered(observed)
        needs,u=grid.covered(weak);positive,_=grid.covered(candidates)
        assert (protected[sel]>.99999).all() and (anyobs[one]>.99999).all()
        packs.append((protected,anyobs,positive))
        areas.append(dict(nodes=3*grid.n,anchored=nonzero(y),with_weak=nonzero(u),with_evidence=nonzero(z),weak_no_evidence=nonzero(u&~z)))
    for j in (1,2):
        packs.append(tuple(.5*(u+v) for u,v in zip(packs[0],packs[j])))
        areas.append({key:areas[0][key]+areas[j][key] for key in areas[0]})
    for label,(protect,evidence,correct),meta in zip(NAMES,packs,areas):
        assert not ((protect>0)&(evidence<=0)).any()
        record=dict(scan=n,grid=label,parameters=3*meta['nodes'],weak=nonzero(weak),one=nonzero(one),none=nonzero(none),
            reliable=nonzero(sel),potential=nonzero(candidates),before_keep=nonzero(direction),overlap=nonzero(weak&(protect>0)),
            shared=val((protect[weak]>0).double().mean()),mass=val(protect[weak].mean()),
            without_any=val((evidence[weak]<=0).double().mean()),unmatched_without_any=val((evidence[none]<=0).double().mean()),
            outside_evidence_mass=val((1.-evidence[weak]).mean()),near_correction=val((correct[weak]>0).double().mean()),
            eligible_shared=val((protect[candidates]>0).double().mean()) if candidates.any() else None,**meta)
        srows.append(record)
    assert srows[0]['overlap']>0
    del packs
    inp=load(mov/'controls.npz');trial=T(inp['trial'])
    with (mov/'projection.csv').open() as f:hist=list(csv.DictReader(f))
    assert len(trial)==len(hist)==180
    for t in STEPS:
        g=trial[t-1];raw,z=G.state(m,g)
        violated=sel&((z-z.clamp(low,high)).abs()>P.EPS)
        assert nonzero(violated)==int(hist[t-1]['violated'])
        e=torch.where(violated,z-z.clamp(low,high),0.).double()
        active=(raw>m.bound[0])&(raw<m.bound[1])
        J0=(.5*m.modes*(1.-G.expand(g).tanh().square())*active[:,None]).double()
        v=[grid.field(J0,e) for grid in grids];v.extend([.5*(v[0]+v[1]),.5*(v[0]+v[2])])
        for label,response in zip(NAMES,v):
            assert torch.isfinite(response).all()
            for i in range(3):
                b=e[i];u=response[i];y=violated[i];h=weak[i]
                sig=val(b.square().sum());proj=val((b*u).sum())
                er=val(u[y].square().sum());ew=val(u[h].square().sum())
                explained=proj**2/er if er>1e-30 else 0.
                assert proj>=-1.e-10 and 0<=explained<=sig+1.e-8*max(sig,1.)
                rows.append(dict(scan=n,grid=label,source=i,step=t,input_energy=sig,dot=proj,reliable_energy=er,weak_energy=ew,
                    explainable=explained,violated=nonzero(y),sensitive=nonzero(y&active[i]),valid=int(er>1e-30)))
    assert len(rows)==105 and len(srows)==5
    R.table(d/'shape.csv',srows);R.table(d/'probe.csv',rows)
    R.put(d/'summary.json',dict(shape=srows,probe=rows))
    R.seal(d,spec,[d/'shape.csv',d/'probe.csv',d/'summary.json']);R.verify(d,spec)
    print('SCALE52',n,srows[0]['overlap'],srows[0]['potential'],sha(d/'verified.json'),flush=True)
def combine():
    total=[];proof={}
    for n in reg.DEV:
        d=ROOT/f'scan{n}'
        R.verify(d);proof[str(n)]=sha(d/'verified.json')
        x=read(d/'summary.json')
        for r in x['shape']:
            chosen=[i for i in x['probe'] if i['grid']==r['grid']]
            def summ(key):return sum(v[key] for v in chosen)
            assert len(chosen)==21 and summ('input_energy')>0 and summ('reliable_energy')>0
            total.append(dict(**r,blocks=summ('valid'),total_violation=summ('violated'),sensitive=summ('sensitive'),
                energy_ratio=summ('weak_energy')/summ('reliable_energy'),fit=summ('explainable')/summ('input_energy'),
                input_energy=summ('input_energy')))
    assert sum(r['overlap'] for r in total if r['grid']=='base')==1754519
    assert sum(r['reliable'] for r in total if r['grid']=='base')==406653
    assert sum(r['weak'] for r in total if r['grid']=='base')==1754519+1897535
    by={(r['grid'],r['scan']):r for r in total}
    keys=['shared','mass','without_any','outside_evidence_mass','near_correction','energy_ratio','fit']
    avg=[]
    for g in NAMES:
        a=[r for r in total if r['grid']==g]
        wins=sum(r['energy_ratio']<by['base',r['scan']]['energy_ratio'] for r in a)
        row=dict(grid=g,parameters=a[0]['parameters'],blocks=sum(r['blocks'] for r in a),lower=wins,**{t:mean(r[t] for r in a) for t in keys})
        avg.append(row)
        print('SCALE52_MEAN',g,row['parameters'],row['blocks'],wins,*[round(row[t],7) for t in keys],flush=True)
    R.table(ROOT/'all.csv',total);R.table(ROOT/'mean.csv',avg)
    short=['scan,grid,shared,mass,without_any,near_correction,energy_ratio,fit,potential']
    for r in total:short.append(','.join([str(r['scan']),r['grid']]+[format(r[k],'.7f') for k in ('shared','mass','without_any','near_correction','energy_ratio','fit')]+[str(r['potential'])]))
    with R.produce(ROOT/'small.csv','w') as f:f.write('\n'.join(short)+'\n')
    R.seal(ROOT,dict(program=PROG,checks=proof),[ROOT/t for t in ('plan.json','all.csv','mean.csv','small.csv')])
    R.verify(ROOT)
    print('SCALE52_DONE',sha(ROOT/'small.csv'),sha(ROOT/'verified.json'),flush=True)
@torch.no_grad()
def main():
    init();k.precise();R.put(ROOT/'plan.json',policy())
    grids=[Grid(h,w) for h,w in DIMS]
    for n in reg.DEV:inspect(n,grids);gc.collect()
    combine()
if __name__=='__main__':main()
