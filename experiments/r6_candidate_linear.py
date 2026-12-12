"""6D-L. Diagnose face rejections and solve a fold-constrained 4x4 chart on the same sites."""
from pathlib import Path
import collections
import time
from unittest.mock import patch as redirect
import numpy as np
from scipy.optimize import linprog

from . import r6_candidate_surface as d
from . import r6_candidate_volume as v

POLICY=dict(groups=['inter_anchor_shape','boundary_order','visibility_unresolved'],
            parent='A0',bounds_m=.010,requested_m=.006,area_veto_m2=1e-13,
            min_signed_normal_ratio=.05,solver='16 chart coefficients, deterministic HiGHS minimax',
            preserve_center='maximize same-signed pivot barycenter displacement up to 6mm before fitting',
            probe='original positive and negative shape slots, original negative boundary/visibility slot',
            scan_budget_s=1800)


def norm(p):
    return np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])


def diagnosis(before,after):
    n,m=norm(before),norm(after)
    parent_small=np.linalg.norm(n,axis=1)<2e-13
    small=np.linalg.norm(m,axis=1)<2e-13
    flip=(n*m).sum(1)<=0
    return dict(n=len(n),small_before=int(parent_small.sum()),small_after=int(small.sum()),
                newly_small=int((small&~parent_small).sum()),normal_reversal=int(flip.sum()),
                original_veto=bool((flip|small).any()))


def solve(before,H,tri,axis,pivot,goal):
    # X_i(t) = X_i + t*(H_i q)*axis.  The quadratic cross term vanishes:
    # n(t) = n(0)+t*((h_b-h_a) axis cross AC + (h_c-h_a) AB cross axis).
    # Positive dot ratios at both endpoints certify the entire interpolation.
    p=before
    ab,ac=p[:,1]-p[:,0],p[:,2]-p[:,0]
    n=norm(p)
    size=np.linalg.norm(n,axis=1)
    if np.min(size)<2.2e-13:
        return None,dict(reason='preexisting_near_zero_area')
    q,r=np.cross(axis,ac),np.cross(ab,axis)
    f=((q*n).sum(1)/(size**2))[:,None]
    g=((r*n).sum(1)/(size**2))[:,None]
    A=f*(H[tri[:,1]]-H[tri[:,0]])+g*(H[tri[:,2]]-H[tri[:,0]])
    target=H@np.full(16,goal)
    # Preserve the original direction, keep all vertices below the same physical bound.
    active=H[np.abs(H).sum(1)>0]
    inequal=np.vstack((-A,active,-active))
    rhs=np.r_[1-np.maximum(.05,2.1e-13/size),np.full(2*len(active),.010)]
    scale=np.maximum(np.max(abs(inequal),axis=1),1.)
    inequal=inequal/scale[:,None]
    rhs=rhs/scale
    center=H[tri[pivot]].mean(0)*np.sign(goal)
    if np.max(abs(center))<1.e-10:
        return None,dict(reason='pivot_locked')
    maximum=linprog(-center,A_ub=inequal,b_ub=rhs,bounds=[(-.04,.04)]*16,method='highs')
    if not maximum.success:
        return None,dict(reason='unresolved_bounded_maximum',lp_status=maximum.status)
    attainable=max(0.,float(-maximum.fun))
    enough=min(abs(goal),.999*attainable)
    if enough<.0002:
        return None,dict(reason='attainable_center_below_0.2mm',attainable_m=attainable)
    matrix=np.vstack((np.c_[inequal,np.zeros(len(inequal))],np.c_[H,-np.ones(len(H))],
                       np.c_[-H,-np.ones(len(H))],np.r_[-center,0.]))
    rhs2=np.r_[rhs,target,-target,-enough]
    fit=linprog(np.r_[np.zeros(16),1.],A_ub=matrix,b_ub=rhs2,
                bounds=[(-.04,.04)]*16+[(0.,None)],method='highs')
    if not fit.success:
        return None,dict(reason='unresolved_minimax',lp_status=fit.status,attainable_m=attainable)
    coeff=fit.x[:16]
    delta=H@coeff
    ratio=1+A@coeff
    meta=dict(attainable_m=attainable,achieved_center_m=center@coeff,peak_motion_m=abs(delta).max(),
              peak_deviation_m=fit.fun,minimum_dot_ratio=ratio.min(),controls=coeff)
    if ratio.min()<=0 or abs(delta).max()>.01000001:
        return None,dict(meta,reason='numeric_limit')
    return delta,meta


def probe_motion(s,plan,p0,p1):
    largest=0.
    max_frames=0
    for name,path in v.route(s.views,plan['camera']):
        visible=np.zeros(len(p0),int)
        for cam in path:
            a,_=v.project(cam['w2c'],cam['K'],p0)
            b,_=v.project(cam['w2c'],cam['K'],p1)
            use=v.inside(a)&v.inside(b)
            gap=np.linalg.norm(a-b,axis=1)
            largest=max(largest,float(gap[use].max(initial=0.)))
            visible+=(use&(gap>=4))
        max_frames=max(max_frames,int(visible.max(initial=0)))
    return dict(max_projected_gap_no_occlusion_px=largest,max_frames_no_occlusion=max_frames)


def foreign_hits(s,ids,displacement,removed):
    # Reject a vertex whose motion segment crosses a retained surface.
    import open3d as o3d
    distance=np.linalg.norm(displacement,axis=1)
    active=distance>1e-6
    if not active.any():
        return 0
    rays=np.c_[s.verts[ids[active]],displacement[active]/distance[active,None]]
    x=s.scene.list_intersections(o3d.core.Tensor(rays.astype(np.float32)),nthreads=s.threads)
    z=x['t_hit'].numpy()
    row=x['ray_ids'].numpy().astype(int)
    f=x['primitive_ids'].numpy().astype(int)
    return int(((z>.00001)&(z<distance[active][row])&~np.isin(f,removed)).sum())


def build(s,plan,amount,folder):
    chosen=d.neighborhood(s,plan,10)
    if chosen is None:
        return dict(outcome='no_layer_or_pinned')
    view=s.views[plan['camera']]
    uv,_=v.project(view['w2c'],view['K'],s.verts[chosen])
    B=d.chart.compact_basis((uv-plan['uv'])/20+.5)[0]
    live=B.sum(1)>1e-4
    if not live.any():
        return dict(outcome='empty_compact_chart')
    chosen,B=chosen[live],B[live]
    removed=d.faces_of(s,chosen)
    ids=np.unique(s.faces[removed])
    tri=np.searchsorted(ids,s.faces[removed])
    before=s.verts[ids]
    direction=plan['ray'][3:]/np.linalg.norm(plan['ray'][3:])
    H=np.zeros((len(ids),16))
    H[np.searchsorted(ids,chosen)]=B
    proposal=before+(H@np.full(16,amount))[:,None]*direction
    check=diagnosis(before[tri],proposal[tri])
    row=dict(original=check)
    if not check['original_veto']:
        return dict(row,outcome='already_passed_original_face_test')
    tiny=np.linalg.norm(norm(before[tri]),axis=1)<2.2e-13
    if tiny.any():
        # Preserve every original tiny face exactly by freezing its whole star.
        H[np.unique(tri[tiny])]=0
        used=np.any(np.abs(H[tri]).sum(2)>0,axis=1)
        tri,removed=tri[used],removed[used]
        row['immobilized_legacy_faces']=int(tiny.sum())
    pivot=np.flatnonzero(removed==plan['face'])
    if not len(pivot):
        return dict(row,outcome='pivot_not_in_moving_component')
    delta,info=solve(before[tri],H,tri,direction,pivot[0],amount)
    row['solver']=info
    if delta is None:
        return dict(row,outcome=info['reason'])
    after=before+delta[:,None]*direction
    solved=diagnosis(before[tri],after[tri])
    row['solved']=solved
    if solved['original_veto']:
        return dict(row,outcome='replayed_face_veto')
    row['trajectory_bound']=probe_motion(s,plan,before[tri].mean(1),after[tri].mean(1))
    row['crossings']=foreign_hits(s,ids,after-before,removed)
    def patch(*args):
        return d.Patch(s,folder,removed,ids,after),(ids,after),None
    with redirect.object(d,'get_patch',patch):
        tested=d.try_slot(s,plan,folder,'chart',amount)
    if row['crossings']:
        tested['failures'].append('vertex_path_crosses_retained_face')
        tested['protected']=False
    return dict(row,outcome='replayed',trial=tested)


def run(a,scan):
    start=time.monotonic()
    s=v.Source(a,scan)
    d.prepare(a,s)
    counts=collections.Counter()
    reasons=collections.Counter()
    rows=[]
    for t in s.tasks:
        if t['stratum'] not in POLICY['groups']:
            continue
        plan=d.point_on_parent(s,t)
        output=dict(task_id=t['task_id'],plan=plan,trials=[])
        counts['tasks']+=1
        if 'abort' in plan:
            reasons[plan['abort']]+=1
        else:
            root=s.folder/t['task_id']
            root.mkdir(parents=True,exist_ok=True)
            signs=(-1,1) if t['stratum']=='inter_anchor_shape' else (-1,)
            for sign in signs:
                if time.monotonic()-start>1800:
                    raise TimeoutError('Scene time limit reached')
                folder=root/('plus' if sign==1 else 'minus')
                record=build(s,plan,sign*.006,folder)
                v.write(folder/'report.json',record)
                output['trials'].append(record)
                counts['slots']+=1
                reasons[record['outcome']]+=1
                old=record.get('original',{})
                counts['vetoed']+=int(old.get('original_veto',False))
                for key in ('small_before','newly_small','normal_reversal'):
                    counts[key]+=int(old.get(key,0)>0)
                if 'trial' in record:
                    trial=record['trial']
                    counts['LP_face_pass']+=1
                    counts['swept_no_vertex_crossing']+=int(not record['crossings'])
                    counts['two_frame_upper']+=int(record['trajectory_bound']['max_frames_no_occlusion']>=2)
                    for field in ('different','protected','ideal','exported'):
                        counts['trial_'+field]+=int(trial[field])
                    counts['joint_preliminary']+=int(not record['crossings'] and
                            'requires_native_G_and_layer_closure' in trial['failures'])
                    reasons.update(trial['failures'])
        rows.append(output)
        v.write(s.folder/t['task_id']/'result.json',output)
        print(t['task_id'],[r['outcome'] for r in output['trials']],flush=True)
    result=dict(counts=counts,nonexclusive=reasons,seconds=time.monotonic()-start)
    v.write(s.folder/'results.json',dict(summary=result,rows=rows))
    return result


def main():
    a=v.begin()
    summary=dict(code=v.surface.sha(Path(__file__)),policy=POLICY,scans={},
                 scope='Chart slots only. Controls refitted only when the old face check rejected the proposal.')
    v.write(a.out/'summary.json',summary)
    for scan in a.scan:
        summary['scans'][scan]=run(a,scan)
        v.write(a.out/'summary.json',summary)
        print('6D-L',scan,summary['scans'][scan],flush=True)


if __name__=='__main__':
    main()

