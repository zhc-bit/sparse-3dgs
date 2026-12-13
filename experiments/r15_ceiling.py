"""15A. Post-freeze ceiling of real held-ray recovery, including abstention.
Do not import this module in a constructor. No oracle geometry or pixel labels are written.
"""
from pathlib import Path
import argparse,time
import torch
import numpy as np
from . import real_anchor_surface as io,r6_candidate_volume as v
from .r7_mesh import NS,folder,scoped
from .r7_score import rays,table
from .r8_recheck import tri,cast
from .r10_strata import classify

def freeze(n,d):
    name=f'scan{n}'
    base=folder('R12')/'12C1'/name
    r=io.read(base/'sealed.json');parent=r['parent']
    reg=[];hashes={}
    stages={'12C2':[folder('R12')/'12C2'/name],'13A':[folder('R13')/'13A'/name/f'rank{i}' for i in (0,1)]}
    stages.update({st:[folder('R14')/st/name] for st in ('14C1','14E1')})
    for stage,dirs in stages.items():
        for f in dirs:
            key=str(f);h=io.read(f/'sealed.json')
            assert h['source']==io.sha(base/'sealed.json')
            hashes[key]=io.sha(f/'sealed.json')
            for row in h['rows']:
                i=row['ix'];p=f/f'task{i}';z=io.read(io.verified(p/'joint.json',h['files'][str(i)]))
                assert z['certificate']==row['cert'] and z['gates']==row['gates']
                for j,mode in enumerate(('E','B')):
                    audit=io.read(io.verified(p/mode/'audit.json',z['checks'][mode]))
                    assert not audit['generation'] and audit['task']==z['task'] and audit['isolated']==row['guard'][j]
                    path=io.verified(p/mode/'patch.ply',audit['patch'])
                    reg.append(dict(stage=stage,id=i,root=z['task'].get('root_id',i),mode=mode,side=audit['isolated'],
                       safe=all(row['guard']),ideal=all(row['ideal']),joint=row['cert'],pixel=row['cert'] and row['gates'][2]>0,
                       area=audit['area_mm2'],path=str(path),sha=audit['patch']))
    assert len(reg)==len(set((a['stage'],a['id'],a['mode']) for a in reg))
    v.write(d/'frozen.json',dict(parent=parent,hashes=hashes,actions=reg,code=io.sha(Path(__file__))))
    return parent,reg
def T(x):return torch.as_tensor(x,device='cuda')
def depths(scene,R):return np.nan_to_num(cast(scene,R)[0],nan=np.inf)
@torch.no_grad()
def run(n):
    t=time.monotonic()
    d=folder('R15')/'15A'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    P,reg=freeze(n,d)
    print('FIXED',n,len(reg),flush=True)
    mesh,S=tri(P);R,y,weak,valid,checks=rays(n)
    z=depths(S,R)
    strata,src=classify(n,R[:,:3]+R[:,3:]*y[:,None]*.001)
    strata['weak']=weak
    parts={key:T(strata[key]) for key in ['all','crop_visible','new_visible','full_occ','uncertain','full_out','robust_all3','weak']}
    assert sum(int(parts[k].sum()) for k in list(parts)[1:6])==len(y)
    Y=T(y.astype(float));Z=T(z);before=(Y-Z).abs();cap=before.clamp_max(200)
    print('PARENT',n,len(R),float(cap.mean()),int(parts['full_occ'].sum()),flush=True)
    rows=[];bound={};num={};trials=[];batches=0
    for start in range(0,len(reg),16):
        tasks=reg[start:start+16];depth=[]
        for a in tasks:
            m,s=io.mesh_scene(io.verified(scoped(a['path']),a['sha']),2)
            depth.append(depths(s,R))
        D=T(np.stack(depth))
        hit=D<Z
        after=(torch.minimum(D,Z)-Y).abs()
        improve=cap-after.clamp_max(200)
        assert torch.isfinite(improve).all()
        metrics={'changed':hit,'first':hit&~torch.isfinite(Z),'new5':(before>5)&(after<=5),'new20':(before>20)&(after<=20),
                 'harm5':(before<=5)&(after>5),'harm20':(before<=20)&(after>20),'sum_gain_mm':improve,
                 'max_gain_mm':improve.clamp_min(0),'cost_mm':(-improve).clamp_min(0)}
        out=torch.stack([torch.stack([torch.where(mask,val,0.).double().sum(1) for val in metrics.values()],1) for mask in parts.values()],1).cpu().numpy()
        if start==0:
            ref=np.minimum(abs(z-y),200)-np.minimum(abs(np.minimum(depth[0],z)-y),200)
            np.testing.assert_allclose(ref,improve[0].cpu().numpy(),atol=1.e-6)
        for j,a in enumerate(tasks):
            for k,name in enumerate(parts):
                rows.append(dict(scan=n,**{key:value for key,value in a.items() if key not in ('path','sha')},part=name,**dict(zip(metrics,out[j,k]))))
        for stage in ['union']+sorted(set(a['stage'] for a in tasks)):
            for gate in ['all','side','safe','joint','pixel']:
                use=[j for j,a in enumerate(tasks) if stage in ('union',a['stage']) and (gate=='all' or a[gate])]
                if not use:continue
                key=stage,gate
                if key not in bound:bound[key]=torch.zeros_like(cap);num[key]=0
                bound[key]=torch.maximum(bound[key],improve[use].amax(0));num[key]+=len(use)
        if start%160==0:print('SCORED',n,start,len(tasks),round(time.monotonic()-t,1),flush=True)
        if start%256==0:table(d/'running.csv',rows)
        batches+=1
    ledger=[]
    for stage in ['12C2','13A','14C1','14E1','union']:
        for gate in ['all','side','safe','joint','pixel']:
            m=bound.get((stage,gate),torch.zeros_like(cap))
            for name,mask in parts.items():
                ledger.append(dict(scan=n,stage=stage,gate=gate,part=name,actions=num.get((stage,gate),0),n=int(mask.sum()),
                     improved=int(((m>0)&mask).sum()),total=len(y),cost=float(cap[mask].sum()/len(y)),
                     ceiling=float(m[mask].sum()/len(y)),reduction=float(m[mask].sum()/cap.sum())))
            if stage=='union':print('UPPER',n,gate,num.get((stage,gate),0),int((m>0).sum()),*[round(float(m[parts[k]].sum()/len(y)),7) for k in ['all','full_occ','robust_all3']],flush=True)
    table(d/'actions.csv',rows);table(d/'bound.csv',ledger)
    assert len(rows)==len(reg)*len(parts)
    v.write(d/'sealed.json',dict(scan=n,inputs=src,rays=checks,actions=len(reg),parent=P,code=io.sha(Path(__file__)),
      files={k:io.sha(d/k) for k in ['bound.csv','actions.csv','frozen.json']},seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(reg),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    torch.set_num_threads(2)
    for n in parser.parse_args().scan:run(n)
