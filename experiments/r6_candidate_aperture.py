"""R6D-P. Exact motion-only ceiling for a bounded same-ray alternative at each A0 task center.
No input truth beyond K/E, the registered source pixel and the re-intersected parent depth.
"""
import argparse
from pathlib import Path
import collections
import numpy as np

from . import r6_candidate_volume as v

POLICY=dict(threshold_px=4.,minimum_frames=2,bounds_mm=[6,10],target='A0 center only',
            remove_constraints=['input guard','occlusion','image bounds for displaced point',
                                'texture identity','seam','Gaussian support'],
            restrictions='Axial bound holds for motion on the original source ray only. '
                         'It is not a bound on contour displacement, a new layer, arbitrary shape, or normals.')


def metrics(views,c,X):
    cam0=views[c]
    axis=X-v.pose_center(cam0)
    axis=axis/np.linalg.norm(axis)
    out={}
    for name,path in v.route(views,c):
        coeff=[]
        for cam in path:
            ext=cam['w2c']
            B=cam['K']@ext[:3,:3]
            p=B@X+cam['K']@ext[:3,3]
            P=p[:2]/p[2]
            d=B@axis
            # xy(t)-xy(0) = t * (d.xy - xy(0)*d.z)/(z + t*d.z).
            # For a fixed sign and positive z this norm is monotone in |t|.
            A=np.linalg.norm(d[:2]-P*d[2])
            if p[2]<=.010:
                raise ValueError('Axial range meets the camera plane')
            coeff.append([p[2],d[2],A,np.linalg.norm(B[:2]-P[:,None]*B[2],ord=2)])
        z,b,a,sigma=np.asarray(coeff).T
        series={}
        for sign in (-1,1):
            denom=a-sign*4*b
            # A=0 can never be read irrespective of proximity to the singular camera plane.
            required=np.divide(4*z,denom,out=np.full_like(z,np.inf),where=(denom>0)&(a>1.e-10))
            entry=dict(required_mm=np.sort(required)[1]*1000)
            for mm in (6,10):
                t=mm/1000.
                entry[f'gap{mm}']=np.sort(t*a/(z+sign*t*b))[-2]
            series['neg' if sign<0 else 'pos']=entry
        # Most extreme pair on the same ray, across the entire [-t,t] interval.
        # 4*(z*z-t*t*b*b) = 2*z*a*t implies first admissible t below.
        r=np.divide(4*z,np.hypot(a,4*b)+a,out=np.full_like(z,np.inf),where=a>1.e-10)
        pair=dict(required_mm=np.sort(r)[1]*1000)
        for mm in (6,10):
            t=mm/1000.
            pair[f'gap{mm}']=np.sort(2*t*a*z/(z*z-t*t*b*b))[-2]
        series['pair']=pair
        series['unrestricted_bound_one_10mm']=np.sort(.010*sigma/(z-.010))[-2]
        out[name]=series
    return out


def row(views,c,xyz):
    moves=metrics(views,c,xyz)
    one=[record[k] for record in moves.values() for k in ('pos','neg')]
    pair=[record['pair'] for record in moves.values()]
    result=dict(by_route=moves,
                unrestricted_bound=max(x['unrestricted_bound_one_10mm'] for x in moves.values()))
    for name,values in [('one',one),('pair',pair)]:
        result[f'{name}_required_mm']=min(x['required_mm'] for x in values)
        for mm in (6,10):
            result[f'{name}_gap{mm}']=max(x[f'gap{mm}'] for x in values)
    return result


def summary(rows):
    valid=[r for r in rows if 'one_gap6' in r]
    result=dict(n=len(rows),M_centers=len(valid))
    if not valid:
        return result
    for k in ('one_gap6','one_gap10','pair_gap6','pair_gap10','unrestricted_bound'):
        result[k]=dict(max=max(x[k] for x in valid),pass4=sum(x[k]>=4 for x in valid))
    for k in ('one_required_mm','pair_required_mm'):
        a=np.asarray([x[k] for x in valid])
        finite=a[np.isfinite(a)]
        result[k]=dict(nonfinite=len(a)-len(finite),min=np.min(finite) if len(finite) else None,
                       median=np.median(finite) if len(finite) else None)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--r3',type=Path,required=True)
    p.add_argument('--base',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scan',type=int,nargs='+',default=v.census.SCANS,choices=v.census.SCANS)
    a=p.parse_args()
    r3=v.root(a.r3)
    roots=[v.root(x) for x in a.base]
    out=v.census.verify_path(v.census.ROOT,a.out,strict=False)
    if out.exists() or any(x in out.parents for x in [*roots,r3]) or len(set(a.scan))!=len(a.scan):
        raise ValueError('Independent new output and unique scans required')
    out.mkdir(parents=True)
    all_rows=[]
    result=dict(policy=POLICY,scans={},source=v.surface.sha(Path(__file__)))
    for scan in a.scan:
        tag=f'scan{scan}'
        folder,=[x/tag for x in roots if (x/tag/'recast.json').is_file()]
        receipt=v.surface.read(v.root(folder/'identity.json'))
        inp=r3/'inputs'/tag
        source=v.surface.read(v.surface.verified(v.root(inp/'inputs.json'),receipt['inputs_sha256']))
        views={}
        for c in v.VIEWS:
            entry=source['views'][str(c)]
            path=v.surface.verified(v.root(inp/entry['file']),entry['sha256'])
            with np.load(path,allow_pickle=False) as data:
                views[c]={k:data[k] for k in ('K','w2c','anchor_z_m')}
        tasks=v.surface.read(v.root(folder/'recast.json'))
        rows=[]
        for key,registered in tasks.items():
            c=registered['camera']
            kind=key.split('-')[1]
            entry=dict(scan=scan,task=key,kind=kind,camera=c)
            if registered['depth_m'] is not None:
                entry.update(row(views,c,np.array(registered['world_m'])))
            rows.append(entry)
        all_rows.extend(rows)
        result['scans'][scan]=summary(rows)
        v.write(out/(tag+'.json'),dict(rows=rows,recast_sha=v.surface.sha(folder/'recast.json'),
                    source_sha=receipt['inputs_sha256'],parent_mesh_sha=receipt['parent_ply_sha256']))
    result['all']=summary(all_rows)
    result['groups']={k:summary([r for r in all_rows if r['kind']==k]) for k in v.census.CATEGORIES}
    v.write(out/'summary.json',result)
    print('6D-P',v.clean(result['all']),v.clean(result['groups']['inter_anchor_shape']),flush=True)


if __name__=='__main__':
    main()
