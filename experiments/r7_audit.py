"""Post-freeze attribution. Recover uncensored DTU tails and fixed-ray addressability.
This program never emits an edited mesh. Floor: exact pinned .ply point ordering.
"""
from pathlib import Path
import argparse,time,os,csv
import numpy as np
from scipy.io import loadmat
from . import real_anchor_surface as io
from .r7_score import rays,summarise,measures
from .r7_mesh import scoped,NS,IDS,view,folder,reproject
from .r6_weak_fast import table
from .dtueval_chunked import fingerprint
from .heldout_mesh_first_hit import pfm_source

def hist(v):
    return dict(n=len(v),d20=int((v>=20).sum()),bad=float((v>=20).mean()*100),
                keep=float(v[v<20].mean()),cap20=float(np.minimum(20,v).mean()),
                cap50=float(np.minimum(50,v).mean()),mean=float(v.mean()),
                med=float(np.median(v)),p90=float(np.quantile(v,.9)),
                F1=100*float((v<=1).mean()),F2=100*float((v<=2).mean()),
                F5=100*float((v<=5).mean()),F10=100*float((v<=10).mean()))
def resolve_source(stage,n,arm):
    if arm in ['A0','clean']:
        src=folder('R6')/'tables/audited/DTU-sources.csv'
        r,=[r for r in csv.DictReader(src.open()) if int(r['scan'])==n and r['arm']==('gaussian' if arm=='clean' else arm)]
        path=io.verified(scoped(r['file']),r['sha'])
        return path.parent
    if arm=='addition' and stage=='7D':stage='7C'
    d=folder('R7')/stage/f'dtu/{arm}/scan{n}'
    if int((d/'score.rc').read_text())!=0:raise ValueError(d)
    return d/'output'
def risk(n,arm,src,d,engine):
    import open3d as o
    def cloud(f):
        p=o.io.read_point_cloud(str(f));return np.asarray(p.points).copy()
    ds=folder('R3')/'data/dtu_mesh_eval'
    trace=io.read(src/'dtueval-trace.json')
    assert io.sha(src/'metrics.json')==trace['metrics_sha256']
    truth=io.read(src/'metrics.json')
    cal=[ds/f'ObsMask/ObsMask{n}_10.mat',ds/f'ObsMask/Plane{n}.mat',ds/f'Points/stl/stl{n:03d}_total.ply']
    for f in cal:io.verified(f,truth['inputs']['truth'][f.name])
    down=cloud(src/f'vis_{n:03d}_d2s.ply')
    assert fingerprint(down)==trace['data_down']
    obs=loadmat(cal[0]);bb=obs['BB'].astype(np.float32)
    inb=(((down>=bb[:1]-60)&(down<bb[1:]+120)).sum(-1)==3)
    inside=down[inb];g=np.around((inside-bb[:1])/obs['Res']).astype('i4')
    mask=obs['ObsMask']
    ok=((g>=0)&(g<np.array(mask.shape)[None])).all(1)
    vis=mask[tuple(g[ok].T)].astype(bool)
    queries=inside[ok][vis]
    stl=cloud(cal[2])
    plane=loadmat(cal[1])['P']
    obsref=((plane.reshape(1,4)*np.c_[stl,np.ones(len(stl))]).sum(-1)>0)
    gt=stl[obsref]
    del g,ok,down
    t=time.monotonic()
    m={}
    for name,ref,x,key in [('d2s',stl,queries,'accuracy_mm'),('s2d',inside,gt,'completeness_mm')]:
        D=engine.fit(ref).kneighbors(x,n_neighbors=1,return_distance=True)[0]
        if D.ndim!=len(trace['dist_'+name]['shape']):D=D.ravel()
        fp=fingerprint(D)
        if fp!=trace['dist_'+name]:raise ValueError([arm,n,name,fp,trace['dist_'+name]])
        m[name]=hist(D.ravel())
        assert abs(m[name]['keep']-truth[key])<1.e-10
    results=dict(scan=n,arm=arm,source=str(src),mesh=truth['inputs']['mesh'],trace_sha=io.sha(src/'dtueval-trace.json'))
    for key,vals in m.items():
        results.update({key+'_'+k:v for k,v in vals.items()})
    for k in ('keep','mean','cap20','cap50','med','bad'):
        results[k]=.5*(m['d2s'][k]+m['s2d'][k])
    for thr in ['F1','F2','F5','F10']:
        p,r=m['d2s'][thr],m['s2d'][thr]
        results[thr]=float(2*p*r/max(p+r,1.e-10))
    results['seconds']=time.monotonic()-t
    io.put(d/'verified.json',dict(row=results,analysis=io.sha(Path(__file__))))
    return results
def audit(stage,n,arms):
    from .r6_dtu_nvrtc import Engine
    root=folder('R7')
    bank=io.read(root/('6F'+stage)/'frozen.json')
    for arm in arms:
        d=root/stage/f'uncut/{arm}/scan{n}'
        d.mkdir(parents=True,exist_ok=True)
        src=resolve_source(stage,n,arm)
        if (d/'verified.json').is_file():
            data=io.read(d/'verified.json')['row']
        else:
            engine=Engine('cuda',d)
            data=risk(n,arm,src,d,engine)
            del engine
        assert data['mesh']==bank[f'scan{n}'][arm]['sha']
        print('EXACT',arm,n,*[round(data[v],6) for v in ['keep','cap20','cap50','F5','F10']],flush=True)
def collapse(stage,arms):
    root=folder('R7')/stage/'uncut'
    R=[]
    for arm in arms:
        for n in NS:
            x=root/arm/f'scan{n}/verified.json'
            r=io.read(x)['row']
            assert n==r['scan'] and arm==r['arm']
            R.append(r)
    table(root/'all.csv',R)
    keys=[k for k in R[0] if k not in ('arm','scan','source','mesh','trace_sha')]
    for row in summarise(root/'avg.csv',['arm'],R,keys):
        print(row['arm'],*(round(row[k],5) for k in ('keep','cap20','cap50','d2s_bad','s2d_bad','F1','F5','F10')))
    io.put(root/'complete.json',dict(arms=arms,n=len(R),file=io.sha(root/'all.csv')))
def explain(n):
    root=folder('R7');key=f'scan{n}';d=root/'7D'/key/'ceiling'
    d.mkdir(parents=True,exist_ok=True)
    for tag in ['7C','7D']:
        f=root/tag/key/'eval'
        stat=io.read(f/'complete.json')
        assert io.sha(root/('6F'+tag)/'frozen.json')==stat['bank']
        assert io.sha(f/'all.npz')==stat['arrays']
    u=np.load(root/'7D'/key/'eval/all.npz')
    a=np.load(root/'7C'/key/'eval/all.npz')
    ray,y,w,mask,checks=rays(n)
    assert np.array_equal(y,u['gt']) and np.array_equal(a['gt'],y)
    x=ray[:,:3]+ray[:,3:]*y[:,None]*.001
    e=measures(y,u['clean']);loss=np.minimum(e,200)
    hit=np.isfinite(e);bad=e>20
    k={q:np.zeros(len(e),np.uint8) for q in ('in_fov','visible','hidden_by_depth','unmeasured','g_fov','g_support','photo','guard')}
    cameras={}
    for cid in IDS:
        v=view(n,512,cid)
        uv,t,ok=reproject(v,x)
        j,i=uv.T
        gt,h=pfm_source(folder('R1'),folder('R2')/'data/frozen-surface-truth',n,cid)
        cameras[cid]=h
        z=gt[i//2,j//2]*.001
        v0=ok&(z>0)&np.isfinite(z);visible=v0&(abs(z-t)<=.005)
        k['in_fov']+=ok;k['visible']+=visible;k['unmeasured']+=ok&~v0;k['hidden_by_depth']+=v0&(t-z>.005)
        g=v['g'][i,j]
        k['g_fov']+=ok&(g>0);k['g_support']+=ok&(g>0)&(abs(g-t)<=.005)
        p=v['pure'][i,j]
        k['photo']+=ok&(p>0)&(abs(p-t)<=.005)
        vote=np.load(root/'7D'/key/f'vote{cid}.npz')
        q=vote['connected'][i,j]
        k['guard']+=ok&(q>0)&(abs(q-t)<=.005)
    before=hit&(u['clean']<y-20)
    after=hit&(u['clean']>y+20)
    e1=measures(y,u['connected']);e2=measures(y,a['guarded512'])
    L1=np.minimum(e1,200);L2=np.minimum(e2,200)
    alt=np.stack([np.minimum(measures(y,u[k]),200) for k in ('connected','cross','noveto','rawadd','frontier','clean','addition')])
    opt=alt.min(0)
    mixed=np.minimum(opt,L2)
    seq={'all':np.ones(len(e),bool),'miss':~hit,'too_near':before,'too_far':after,'weak':w,'ok':~bad,
         'hidden3':(k['hidden_by_depth']==3),'no_direct_agreement':k['visible']==0,
         'no_G':k['g_fov']==0,'outside3':k['in_fov']==0,'multi_visible':k['visible']>=2,
         'multi_G':k['g_support']>=2,'any_photo':k['photo']>0,'any_guard':k['guard']>0}
    for name,v in k.items():
        for i in range(4):
            seq[name+str(i)]=v==i
    for key0 in ('miss','too_near','too_far','ok'):
        for sub in ('visible','g_fov','g_support','photo'):
            for i in range(4):
                seq[key0+'_'+sub+str(i)]=seq[key0]&(k[sub]==i)
    rows=[]
    for tag,sel in seq.items():
        def contribution(L):return float(L[sel].sum()/len(e))
        rows.append(dict(scan=n,group=tag,n=int(sel.sum()),bad=int((sel&bad).sum()),total=len(e),loss=contribution(loss),
             delta=contribution(loss-L1),grid_delta=contribution(loss-L2),best=contribution(loss-opt),
             best_mixed=contribution(loss-mixed),extra_grid=contribution(np.maximum(0,L1-L2)),
             harmed=int((sel&~bad&(e1>20)).sum()),rescued=int((sel&bad&(e1<=20)).sum())))
    table(d/'breakdown.csv',rows)
    io.npz_atomic(d/'strata.npz',**k,before=before,after=after,miss=~hit,loss=loss,connected=L1,grid=L2)
    io.put(d/'checked.json',dict(held=checks,input_gt=cameras,code=io.sha(Path(__file__)),table=io.sha(d/'breakdown.csv')))
    print(n,'attribution complete')
def aggregate():
    root=folder('R7')/'7D'
    rows=[]
    for n in NS:
        d=root/f'scan{n}'/'ceiling'
        x=io.verified(d/'breakdown.csv',io.read(d/'checked.json')['table'])
        rows+=[{k:v if k=='group' else float(v) for k,v in row.items()} for row in csv.DictReader(x.open())]
    vals=summarise(root/'breakdown_mean.csv',['group'],rows,['n','bad','loss','delta','grid_delta','best','best_mixed','extra_grid','harmed','rescued'])
    table(root/'breakdown.csv',rows)
    for v in vals:
        if v['group'] in ('all','miss','too_near','too_far','ok','hidden3','no_direct_agreement','multi_visible','no_G','multi_G','any_photo','any_guard','visible1','outside3'):
            print(v['group'],*(round(v[k],4) for k in ('n','bad','loss','delta','best','best_mixed','extra_grid')))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['explain','risk','means','breakdown'])
    a.add_argument('--scan',type=int,choices=NS)
    a.add_argument('--stage',default='7C')
    a.add_argument('--arms',nargs='+',default=['A0','clean','g512','guarded512','unguarded512','addition','pure512'])
    p=a.parse_args()
    if not p.stage.isalnum() or not all(q.replace('_','').isalnum() for q in p.arms):raise ValueError()
    if p.mode=='risk':audit(p.stage,p.scan,p.arms)
    if p.mode=='means':collapse(p.stage,p.arms)
    if p.mode=='explain':explain(p.scan)
    if p.mode=='breakdown':aggregate()

