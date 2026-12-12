"""6D-C: physical subpixel witness on the replay parent. No synthetic image, selection truth or holdout."""
from pathlib import Path
import collections
import itertools
import time
import numpy as np

from . import r6_candidate_volume as v
from . import r6_candidate_surface as d

POLICY=dict(max_sites=8, max_trials=2, max_combinations_sites=4,
            subpixel='translate principal point only; preserve pose and focal length',
            conflict_m=.005,guard_m=.0002,front=.05,band=.5,max_opacity_rows=32,
            min_derivative=1.e-8,max_trials_per_scene_s=1800,seed=None,
            branches=['keep','single blocking triangle','all hits before the first in-band layer'],
            no_holdout=True)


def centered(view,uv):
    # Shift camera calibration so the observed subpixel ray samples an exact raster center.
    xy=np.rint(uv).astype(np.int64)
    k=view['K'].copy()
    k[:2,2]+=xy-uv
    new=dict(K=k,w2c=view['w2c'])
    r1=v.surface.raw_rays(view,uv[None])
    r2=v.surface.raw_rays(new,xy[None])
    np.testing.assert_allclose(r1,r2,rtol=0,atol=2e-6)
    return new,xy


def probe(s,c,i,gradient=False):
    G,obs=s.G,s.obs[c]
    cam,xy=centered(s.views[c],obs['anchor_uv'][i])
    x,y=xy
    if not v.inside(xy[None])[0]:
        raise ValueError('Measured target outside work crop')
    bounds=v.prefix.bounds_map([0],xy[None],[obs['lower_z_m'][i]],[obs['upper_z_m'][i]],256,256)
    camera=v.camera.calibrated_camera(cam,G.torch,256,256)
    rows=np.empty(0,dtype=np.int64)
    old=G.pc._opacity
    try:
        with G.torch.set_grad_enabled(gradient):
            if gradient:
                G.pc._opacity=old.detach().clone().requires_grad_(True)
            pkg=G.render(camera,G.pc,G.pipe,G.bg,prefix_bounds=bounds)
            lo,hi,_=v.prefix.masses(pkg,xy[None])
            if gradient:
                w=G.torch.autograd.grad(pkg['prefix_lower'][y,x],G.pc._opacity)[0]
                w=w.detach().cpu().numpy().ravel()
                if not np.isfinite(w).all():
                    raise ValueError('Nonfinite exact ray response')
                ids=np.flatnonzero(w>1e-8)
                rows=ids[np.argsort(-w[ids],kind='stable')[:32]]
    finally:
        G.pc._opacity=old
    band=float(hi[0]-lo[0])
    return dict(front=float(lo[0]),band=band,passes=bool(lo[0]<=.05 and band>=.5)),rows


def layers(s,ray):
    import open3d as o3d
    data=s.scene.list_intersections(o3d.core.Tensor(np.ascontiguousarray(ray[None],np.float32)),nthreads=s.threads)
    z=data['t_hit'].numpy()
    f=data['primitive_ids'].numpy().astype(np.int64)
    order=np.argsort(z,kind='stable')
    return z[order],f[order]


def prepare(s):
    s.measure={}
    for c,(rays,z,lo,hi) in v.b3.b2.captured_guard(s.scene,s.obs,s.views,0,s.threads).items():
        f=v.surface.cast(s.scene,rays,s.threads)[1]
        s.measure[c]=(rays,z,f,lo,hi)


def merge_guard(s,patch,targets):
    # Any other measured pixel is locked. A corrected conflict must move strictly toward
    # the measured interval, never behind the supported interval or to a missing hit.
    outcomes=collections.Counter()
    for c,(r,old,f) in s.book.items():
        after,_=patch.cast(r,(old,f))
        changed=(np.isfinite(old)!=np.isfinite(after))|(abs(after-old)>.0002)
        permission=np.zeros(len(r),bool)
        for t in targets:
            if t['camera']==c:
                permission|=(r==t['ray']).all(1)
        outcomes.update(dict(protected_changed=(changed&~permission).sum(),changed=changed.sum()))
    for c,(r,old,f,lo,hi) in s.measure.items():
        after,_=patch.cast(r,(old,f))
        delta=d.intervals(after,lo,hi)-d.intervals(old,lo,hi)
        outcomes.update(dict(worsened=(delta>.00005).sum(),
                             lost=(np.isfinite(old)&~np.isfinite(after)).sum(),
                             repaired=(delta<-.00005).sum()))
    measurements=[]
    for t in targets:
        z=patch.cast(t['ray'][None])[0][0]
        measurements.append(dict(z=z,inside=bool(t['lo']<=z<=t['hi'])))
    ok=not (outcomes['protected_changed'] or outcomes['worsened'] or outcomes['lost'])
    return dict(outcomes,targets=measurements,passes=ok and all(x['inside'] for x in measurements))


def assess(s,folder,targets,remove,rows):
    folder.mkdir(parents=True)
    patch=d.Patch(s,folder,remove)
    mesh=merge_guard(s,patch,targets)
    g=dict(passes=True,modified=0)
    if len(rows):
        edits=dict(idx=rows,_opacity=np.full((len(rows),1),-35.))
        guard,_=s.G.replay(edits,folder/'gaussian-delta.npz')
        s.G.swap(edits)
        g.update(passes=guard['pass_work_prefix'] and guard['native']['passes'],modified=len(rows),guard=guard)
    try:
        measured=[probe(s,t['camera'],t['row'])[0] for t in targets]
    finally:
        s.G.reset()
    errors=[]
    if not mesh['passes']:
        errors.append('mesh_guard_or_not_repaired')
    if not g['passes']:
        errors.append('gaussian_guard')
    if not all(x['passes'] for x in measured):
        errors.append('target_prefix_not_repaired')
    if not all(getattr(s.G.pc,k) is a for k,a in s.G.arrays.items()):
        raise ValueError('Parent cloud rollback failed')
    return dict(target_ids=[t['task_id'] for t in targets],removed=remove,rows=rows,
                mesh_delta_sha256=patch.digest,mesh=mesh,gaussians=g,targets_after=measured,
                area_mm2=d.mesh_area(s.verts[s.faces[remove]]).sum()*1.e6,
                failures=errors,eligible=not errors,rollback=True),patch


def attempt(s,task):
    c=task['camera']
    ref=s.obs[c]
    ids=np.asarray(task['conflicting_anchor_rows'],dtype=int)
    uv=ref['anchor_uv'][ids]
    rays=v.surface.raw_rays(s.views[c],uv)
    depth,face,_=v.surface.cast(s.scene,rays,s.threads)
    lower,upper=ref['lower_z_m'][ids],ref['upper_z_m'][ids]
    early=np.flatnonzero(np.isfinite(depth)&(depth<lower-.005)&v.inside(np.rint(uv)))
    res=dict(task_id=task['task_id'],camera=c,registered=len(ids),still_early=len(early),
             behind=int((depth>upper+.005).sum()),slots=[])
    if not len(early):
        return dict(res,reason='no_reproduced_early_conflict')
    k=early[np.argmax(lower[early]-depth[early])]
    i=int(ids[k])
    ray=rays[k]
    z,f=layers(s,ray)
    hits=np.flatnonzero((z>=lower[k])&(z<=upper[k]))
    before,opacity=probe(s,c,i,True)
    t=dict(task_id=task['task_id'],camera=c,row=i,uv=uv[k],ray=ray,lo=lower[k],hi=upper[k],
           z=depth[k],front=int(face[k]),G=before,gradient_ids=opacity,in_band_hits=len(hits))
    res['target']=t
    if not len(z) or abs(z[0]-depth[k])>.00005:
        return dict(res,reason='cast_and_intersections_inconsistent')
    choices=[np.array([face[k]],dtype=int)]
    if len(hits):
        all_front=np.unique(f[:hits[0]])
        if not np.array_equal(all_front,choices[0]):
            choices.append(all_front)
    if before['passes']:
        opacity=np.empty(0,dtype=int)
    folder=s.folder/task['task_id']
    for j,deleted in enumerate(choices):
        target=folder/f'trial{j}'
        outcome,_=assess(s,target,[t],deleted,opacity)
        v.write(target/'trial.json',outcome)
        res['slots'].append(outcome)
    res['reason']='eligible' if any(x['eligible'] for x in res['slots']) else 'all_trials_rejected'
    return res


def combine(s,rows):
    accepted=[r for r in rows if r['reason']=='eligible']
    ranked=sorted(accepted,key=lambda r:(r['target']['z']-r['target']['lo'],r['task_id']))[:4]
    pool=[[None]+[x for x in r['slots'] if x['eligible']] for r in ranked]
    versions=[]
    best=None
    for i,combo in enumerate(itertools.product(*pool)):
        if not any(combo):
            continue
        targets=[r['target'] for r,item in zip(ranked,combo) if item]
        removed=np.unique(np.concatenate([x['removed'] for x in combo if x]))
        ids=np.unique(np.concatenate([x['rows'] for x in combo if x]))
        folder=s.folder/'combinations'/f'candidate{i:02}'
        receipt,patch=assess(s,folder,targets,removed,ids)
        receipt['trial']=i
        if receipt['eligible']:
            proof=patch.materialize()
            receipt['full']=proof
            if proof['replay_mismatches']:
                receipt['eligible']=False
                receipt['failures'].append('materialized_replay_mismatch')
            else:
                receipt['file']=str(folder/'full.ply')
                key=(-sum(t['lo']-t['z'] for t in targets),len(ids),receipt['area_mm2'],i)
                if best is None or key<best[0]:
                    best=(key,i)
        v.write(folder/'audit.json',receipt)
        versions.append(receipt)
    return dict(base=str(s.ply),base_sha256=v.surface.sha(s.ply),selection=best[1] if best else 'keep',
                sites=[x['task_id'] for x in ranked],versions=versions)


def run(a,scan):
    start=time.monotonic()
    s=v.Source(a,scan)
    prepare(s)
    tasks=[t for t in s.tasks if t['stratum']=='real_conflict']
    rows=[]
    for task in tasks:
        if time.monotonic()-start>1800:
            raise TimeoutError('Scene budget reached')
        r=attempt(s,task)
        rows.append(r)
        v.write(s.folder/task['task_id']/'result.json',r)
        print(r['task_id'],r['reason'],[trial['failures'] for trial in r['slots']],flush=True)
    combos=combine(s,rows)
    counts=collections.Counter(r['reason'] for r in rows)
    targets=[r['target'] for r in rows if 'target' in r]
    counts.update(registered=len(rows),exact_subpixel_targets=len(targets),G_before=sum(t['G']['passes'] for t in targets),
                  rear_exists=sum(t['in_band_hits']>0 for t in targets),
                  G_after=sum(any(x['targets_after'][0]['passes'] for x in r['slots']) for r in rows),
                  M_after=sum(any(x['mesh']['passes'] for x in r['slots']) for r in rows),
                  M_G_guarded=sum(r['reason']=='eligible' for r in rows),
                  full_whole_versions=sum(x['eligible'] for x in combos['versions']))
    summary=dict(counts=counts,choice=combos['selection'],seconds=time.monotonic()-start)
    v.write(s.folder/'results.json',dict(summary=summary,rows=rows,combinations=combos))
    return summary


def main():
    a=v.begin()
    report=dict(code=v.surface.sha(Path(__file__)),policy=POLICY,scans={},
                shared_code=[v.surface.sha(Path(m.__file__)) for m in (v,d)],
                scope='Only measured conflicts. An old rear layer is not discovery. All outputs stay on copies.')
    v.write(a.out/'summary.json',report)
    for scan in a.scan:
        report['scans'][scan]=run(a,scan)
        v.write(a.out/'summary.json',report)
        print('6D-C',scan,report['scans'][scan],flush=True)


if __name__=='__main__':
    main()
