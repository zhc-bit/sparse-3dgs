"""Freeze matched controls, then independently score finite libraries on the original DTU rays."""
import argparse, itertools, csv, json, os
from pathlib import Path
import numpy as np
from . import real_anchor_surface as s
from .r4_a1_face_baselines import select_area
from .heldout_mesh_first_hit import camera, pfm_source, HELD, SIZE
from scipy.spatial import cKDTree

ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
N=(24,37,40,106)
M='tetra_mesh_binary_search_7.ply'
R,R1,R2,R3,R4,R5=[Path(os.environ[k]).resolve(strict=True) for k in ('R6','R1','R2','R3','R4','R5')]
assert all(ROOT in p.parents for p in (R,R1,R2,R3,R4,R5))
def checked(p):
    p=p.resolve(strict=True)
    assert ROOT in p.parents
    return p

def setup(n):
    key=f'scan{n}'
    folder=R/'controls'/key
    raw=R/'6A'/key/'local/staging'/key/'derived-r3'
    path,v,digest=s.load_input(raw,n)
    a=s.freeze(raw,R/'controls',n,2)
    parent=R4/'continuation-control'/key/'parent7000'/M
    assert s.sha(parent)==a['mesh']
    mesh,scene=s.mesh_scene(path,2)
    faces=np.asarray(mesh.triangles)
    points=np.asarray(mesh.vertices)
    uv=np.indices((256,256))[::-1].reshape(2,-1).T
    count=np.zeros(len(faces),int)
    for cam in v.values():
        _,f,_=s.cast(scene,s.raw_rays(cam,uv),2)
        count+=np.bincount(f[f>=0],minlength=len(faces))
    ids=np.flatnonzero(count)
    order=ids[np.lexsort((ids,-count[ids]))]
    verts=points[faces[order]]
    areas=.5*np.linalg.norm(np.cross(verts[:,1]-verts[:,0],verts[:,2]-verts[:,0]),axis=1)
    delta=s.read(R/'6A'/key/'local'/key/'manifest.json')
    assert delta['parent_mesh_sha256']==a['mesh']
    with np.load(folder/'anchor_gaussian/removed_face_ids.npz') as f:
        joint=f['original_triangle_ids']
    pool={'hits':order[:len(joint)],'area':select_area(order,areas,delta['removed_area_m2'])}
    # Counterfactuals for the input-ranked joint faces. Keep every subset, including the empty set.
    top=joint[np.lexsort((joint,-count[joint]))][:4]
    for i in range(1,2**len(top)):
        pool['set%02d'%i]=top[[bool(i>>j&1) for j in range(len(top))]]
    records={}
    for name,remove in pool.items():
        mask=np.zeros(len(faces),bool);mask[remove]=True
        sha=s.write_arm(mesh,path,folder/name,mask)
        ids=np.flatnonzero(np.isin(order,remove))
        records[name]=dict(sha=sha,ids=remove.tolist(),area=float(areas[ids].sum()))
    sites=np.array([t['world_m'] for group in s.read(R5/'B-census'/key/'tasks.json')['strata'].values() for t in group['tasks']])
    i3=[]
    for cid in (22,25,28):
        fn=R4/'c4-surface/i3-matched'/key/'ray-maps'/f'view{cid}.npz'
        with np.load(fn) as p:
            reject=p['strict_reason']==7
            roots=p['exact_interior_root_count'][reject]
            outcome=p['exact_interior_result'][reject]
            fallback=p['uses_original_da2'][reject]
            uv=p['final_uv'][reject]
            drift=np.linalg.norm(uv-p['initial_uv'][reject],axis=1)
            residual=np.linalg.norm(uv-p['da3_sample_xy'][reject],axis=1)
            i3.append(dict(cid=cid,n=len(roots),zero=int((outcome==0).sum()),one=int((outcome==1).sum()),
                           multi=int((outcome==2).sum()),no_test=int((outcome==255).sum()),fallback=int(fallback.sum()),
                           unique_px=residual[outcome==1].tolist(),iteration_shift_px=drift.tolist(),sha=s.sha(fn)))
    meta=dict(records=records,top=top.tolist(),A0=a['mesh'],weak=sites.tolist(),radius_m=.015,
              c4=delta['removed_area_m2'],i3=i3,all_roles='Input only. No held-out observations.')
    s.put(folder/'registered.json',meta)
    print(n,'A0',a['stages'],'C4',meta['c4'],'top',len(top),'interior',sum(e['n'] for e in i3),flush=True)

def library(n,extra):
    key=f'scan{n}'; folder=R/'controls'/key
    reg=s.read(folder/'registered.json')
    src=R/'6A'/key
    base=R4/'continuation-control'/key/'parent7000'/M
    paths=dict(A0=base,A1=src/'export'/M,C4=src/'local'/key/'mesh.ply',
               A2=R/'6A2'/key/'export'/M,A3=R/'6A3'/key/'export'/M,
               A1_old=R4/'c4-surface/c5-prefix'/key/'export-vanilla'/M,
               A2_old=R4/'c4-surface/c5-prefix'/key/'export-prefix'/M,
               A3_old=R5/'A3'/key/'global'/M,
               I3=R/'6C-parent'/key/'mesh'/M)
    for arm in ('gaussian','anchor_gaussian','hits','area',*reg['records'].keys()):
        paths[arm]=folder/arm/'mesh.ply'
    for part in ('6BC','6Split'):
        for spec in sorted((R/part).iterdir()):
            d=spec/key
            if not (d/'mesh.rc').exists() or int((d/'mesh.rc').read_text()): continue
            paths[spec.name]=d/'export'/M
            if (d/'train/shared-mesh.ply').exists():
                paths[spec.name+'_shared']=d/'train/shared-mesh.ply'
            if (d/'train/trial-mesh.ply').exists():
                paths[spec.name+'_trial']=d/'train/trial-mesh.ply'
    if extra:
        for name,p in s.read(extra)[key].items():
            paths[name]=Path(p)
    return {k:dict(path=str(checked(p)),sha=s.sha(p)) for k,p in paths.items()}

def measures(truth,depth):
    ok=np.isfinite(depth)&(depth>0)
    return np.where(ok,np.abs(truth-depth),np.inf)

def compare(parent,trial):
    clean=parent<=20
    hurt=clean&(trial>20)
    return dict(new=int((hurt&np.isfinite(trial)).sum()),lost=int((hurt&~np.isfinite(trial)).sum()),
                rescued=int(((~clean)&(trial<=20)).sum()),H=float(hurt.mean()),Hgood=float(hurt.sum()/max(1,clean.sum())))

def report(gt,dep,base,names):
    p=dep[base];ep=measures(gt,p)
    loss=np.minimum(ep,200)
    optimum=loss.copy()
    any_change=np.zeros(len(gt),bool)
    whole={}
    for key in names:
        z=dep[key];e=measures(gt,z)
        any_change|=(np.isfinite(p)!=np.isfinite(z))|(np.isfinite(p)&(p!=z))
        optimum=np.minimum(optimum,e)
        whole[key]={**compare(ep,e),'gain':float((loss-np.minimum(e,200)).mean())}
    best=max(whole,key=lambda k:whole[k]['gain'])
    safe=max((k for k in whole if whole[k]['H']<=.005),key=lambda k:whole[k]['gain'])
    return dict(f=float(any_change.mean()),bound=200*float(any_change.mean()),optimistic=float((loss-optimum).mean()),
                best=best,gain=whole[best]['gain'],safe=safe,safe_gain=whole[safe]['gain'],members=whole)

def table(dst,rows):
    with dst.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def score(n,stage):
    d=R/stage; key=f'scan{n}'
    bank=s.read(d/'frozen.json')[key]
    dst=d/key
    dst.mkdir(parents=True,exist_ok=True)
    cache=R/'score-cache'/key
    cache.mkdir(parents=True,exist_ok=True)
    gt=[];rays=[]
    uv=np.indices((SIZE,SIZE))[::-1].reshape(2,-1).T
    for cid in HELD:
        gt.append(pfm_source(R1,R2/'data/frozen-surface-truth',n,cid)[0].ravel())
        rays.append(s.raw_rays(camera(R1/'data'/key/'cameras.npz',n,cid),uv))
    y=np.concatenate(gt); use=(y>0)&np.isfinite(y); y=y[use].astype(float)
    ray=np.vstack(rays)[use]
    assert len(y)==dict(zip(N,[235653,208446,227972,176424]))[n]
    reg=s.read(R/'controls'/key/'registered.json')
    xyz=ray[:,:3]+ray[:,3:]*y[:,None]*.001
    weak=cKDTree(reg['weak']).query(xyz)[0]<=reg['radius_m']
    s.npz_atomic(dst/'fixed-region.npz',valid=use,weak=weak)
    dep={}
    for arm,entry in bank.items():
        fn=s.verified(Path(entry['path']),entry['sha'])
        f=cache/(entry['sha']+'.npz')
        if not f.exists():
            model,scene=s.mesh_scene(fn,2)
            z,_,_=s.cast(scene,ray,2)
            s.npz_atomic(f,depth_mm=z*1000.)
            del model,scene
        dep[arm]=np.load(f)['depth_mm']
    for name,sub in [('A1','6A'),('A2','6A2'),('A3','6A3')]+[(x.name,'6BC/'+x.name) for x in (R/'6BC').iterdir()]:
        f=R/sub/key/'gaussian/gaussian-first-hit.npz'
        if not f.exists():continue
        with np.load(f) as p:
            for role in ('before','after'):
                a=name if role=='after' else ('I3' if name.startswith('i3-') else 'A0')
                dep['G_'+a]=np.concatenate([p[f'view{i}_{role}_depth_mm'].ravel() for i in HELD])[use]
    rows=[]
    for name,z in dep.items():
        p=('G_' if name.startswith('G_') else '')+('I3' if name.split('G_')[-1].startswith(('i3-','I3')) else 'A0')
        e=measures(y,z)
        rows.append(dict(scan=n,arm=name,parent=p,valid=len(y),hit=int(np.isfinite(e).sum()),
                    **{'L'+str(cap):float(np.minimum(e,cap).mean()) for cap in (20,50,100,200)},
                    **compare(measures(y,dep[p]),e),weak_n=int(weak.sum()),
                    weak_L200=float(np.minimum(e[weak],200).mean()) if weak.any() else None))
    table(dst/'metrics.csv',rows)
    np.savez_compressed(dst/'depth.npz',gt=y,**dep)
    print(n,'scored',len(rows),len(y),int(weak.sum()),flush=True)

def summarize(stage):
    d=R/stage
    banks=[np.load(d/f'scan{n}'/'depth.npz') for n in N]
    pool=['A0','A1','gaussian','hits','area','C4']
    base={}
    for arm in pool:
        q=[report(b['gt'],b,'A0',['A0',arm])['members'][arm] for b in banks]
        base[arm]=dict(mean_gain=float(np.mean([r['gain'] for r in q])),max_H=max(r['H'] for r in q))
    winner=max((a for a in pool if base[a]['max_H']<=.005),key=lambda a:base[a]['mean_gain'])
    info=dict(baselines=base,strong=winner,scenes={})
    rows=[]
    for n,b in zip(N,banks):
        y=b['gt']; z=measures(y,b[winner])
        keys=[k for k in b.files if k!='gt' and not k.startswith(('G_','i3-','I3')) and not k.endswith('_old')]
        subsets=dict(all=keys,sets=['A0']+[k for k in keys if k.startswith('set')],
                     work=['A0','i1-a4','i1-a5_shared']+[k for k in keys if k.startswith('fix_')],
                     trials=['A0']+[k for k in keys if k.endswith('_trial')],
                     I3=['I3','i3-vanilla','i3-a5_shared','i3-a5'])
        refs={k:('I3' if k=='I3' else winner if k=='all' else 'A0') for k in subsets}
        result={k:report(y,b,refs[k],list(dict.fromkeys(names))) for k,names in subsets.items()}
        info['scenes'][n]=result
        for arm in keys:
            rows.append(dict(scan=n,arm=arm,baseline=winner,**result['all']['members'][arm]))
        print('UPPER',n,winner,round(float(np.minimum(z,200).mean()),6),
              [(k,round(a['f'],6),round(a['optimistic'],5),a['best'],round(a['gain'],5),a['safe'],round(a['safe_gain'],5)) for k,a in result.items()],flush=True)
    s.put(d/'bounds.json',info)
    table(d/'relative-to-strong.csv',rows)
    grouped={}
    for n in N:
        for row in csv.DictReader((d/f'scan{n}'/'metrics.csv').open()):
            grouped.setdefault(row['arm'],[]).append(row)
    summary=[]
    for arm,v in grouped.items():
        if len(v)!=4:continue
        l=np.array([float(q['L200']) for q in v])
        summary.append(dict(arm=arm,L200=l.mean(),max_H=max(float(q['H']) for q in v),new=sum(int(q['new']) for q in v),
                            lost=sum(int(q['lost']) for q in v),rescued=sum(int(q['rescued']) for q in v),
                            **{f'scan{n}':l[j] for j,n in enumerate(N)},**{f'omit{n}':np.delete(l,j).mean() for j,n in enumerate(N)}))
    table(d/'average.csv',summary)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('setup','freeze','score','report'))
    ap.add_argument('--stage',default='6F')
    ap.add_argument('--extra',type=Path)
    ap.add_argument('--scan',type=int,choices=N,nargs='+',default=N)
    a=ap.parse_args()
    assert Path(a.stage).name==a.stage and a.stage.startswith('6F')
    if a.action=='setup':
        for n in a.scan:setup(n)
    elif a.action=='freeze':
        banks={f'scan{n}':library(n,a.extra) for n in N}
        dst=R/a.stage/'frozen.json'
        assert not dst.exists()
        s.put(dst,banks)
        print(s.sha(dst))
    elif a.action=='score':
        for n in a.scan:score(n,a.stage)
    else:summarize(a.stage)
if __name__=='__main__':main()

