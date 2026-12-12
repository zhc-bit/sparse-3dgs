"""6F-W-fast: fixed weak-volume area F5/F10 after input-side library freeze.

Prediction integrates triangle area by deterministic longest-edge bisection.
Reference scans are points, so their area is a local density approximation.
No choice is made here. This is not the official full-surface CD evaluator.
"""
import argparse
import csv
import os
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree
from scipy.io import loadmat
from . import real_anchor_surface as io

ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
SCANS=(24,37,40,106)
POLICY=dict(weak_radius_mm=15,voxel_mm=.5,max_edge_quadrature_mm=.5,
            thresholds_mm=[5,10],area_neighbors=12,kernel_radius_cap_mm=2.,
            area_estimate='First original point per global half-mm voxel, pi*d12^2/12 capped at d12=2 mm. '
                          'd12 to the 12th other occupied voxel representative, before weak, plane and observation masks.',
            prediction='Exact triangle areas at centroids after deterministic longest-edge bisection to 0.5 mm. '
                       'Area of coincident or duplicate faces is counted with multiplicity.',
            domain='Union of all frozen 15 mm balls. Primary denominators use ObsMask AND above-plane on both sides. '
                   'Also report DTU-style directional denominator sensitivity (pred ObsMask, scan above-plane). '
                   'Neighbors may lie outside the balls to avoid cutting correct matches at a boundary.',
            distances='Predicted centroids to original scan points. Reference points to continuous triangle surface. '
                      'No 20 mm outlier removal. Only a 10 mm halo is needed for threshold hits.',
            empty='No verifiable weak scan points implies NA. No predicted area and nonempty reference implies F=0.',
            score='0 to 1; summary only averages arms with one score per requested scene, equally weighted.')


def path(p):
    q=p.resolve(strict=True)
    if ROOT not in q.parents:
        raise ValueError('Outside the permitted server directory')
    return q


def table(file,rows):
    if not rows:
        return
    tmp=file.with_name(file.name+'.partial')
    with tmp.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp,file)


def domain(x,obs,plane):
    bb=obs['BB'].astype(np.float32)
    mask=obs['ObsMask']
    cells=np.rint((x-bb[:1])/obs['Res']).astype(np.int64)
    seen=((cells>=0)&(cells<np.asarray(mask.shape))).all(1)
    near=((x>=bb[:1]-60)&(x<bb[1:]+120)).all(1)
    seen &= near
    seen[seen]=mask[tuple(cells[seen].T)].astype(bool)
    above=(x*plane[:3]).sum(1)+plane[3]>0
    return seen,above


def finite_halo(tree,x,r):
    return np.isfinite(tree.query(x,distance_upper_bound=r+1.e-7)[0])


def make_reference(x,tree,obs,plane):
    # Keep original points as the d2s target. Density correction affects only
    # the s2d integration weights and never moves a scan measurement.
    x=x[finite_halo(tree,x,26.)]
    if not len(x):
        return None
    _,index=np.unique(np.floor(x/.5).astype(np.int64),axis=0,return_index=True)
    cloud=x[index]
    ref=cloud[finite_halo(tree,cloud,15)]
    if not len(ref):
        return None
    d=cKDTree(cloud).query(ref,k=13,distance_upper_bound=2.00001)[0][:,-1]
    weights=np.pi*np.minimum(d,2.)**2/12
    seen,above=domain(ref,obs,plane)
    return dict(tree=cKDTree(x),points=ref,weight=weights,allowed=seen&above,above=above,
                raw_weak=int(finite_halo(tree,x,15).sum()),capped=int((d>=2.).sum()))


def subset(verts,faces,tree):
    # For any x on a triangle, distance(x, centroid) is bounded by the largest
    # vertex radius. A large triangle crossing a ball survives even if every vertex is outside.
    pieces=[]
    for start in range(0,len(faces),150000):
        tri=verts[faces[start:start+150000]]
        p=tri.mean(1)
        radius=np.sqrt(((tri-p[:,None])**2).sum(2).max(1))
        dist=tree.query(p)[0]
        keep=(dist<=radius+25.001)
        if keep.any():
            pieces.append(tri[keep])
    return np.concatenate(pieces) if pieces else np.empty((0,3,3))


def quadrature(tri,tree,pitch=.5):
    # Each binary split exactly partitions area. Drop only wholly external triangles.
    # Fuse both children of every split into the same next-level array. The cap
    # partitions only oversized batches. Never traverse a single child's subtree
    # while its sibling could still be processed at the same depth.
    todo=[(tri,np.arange(len(tri)))]
    while todo:
        t,ids=todo.pop()
        if not len(t):
            continue
        if len(t)>120000:
            m=len(t)//2
            todo.extend(((t[:m],ids[:m]),(t[m:],ids[m:])))
            continue
        p=t.mean(1)
        dist=tree.query(p)[0]
        edges=((t-np.roll(t,-1,axis=1))**2).sum(2)
        longest=edges.max(1)
        done=(longest<=pitch**2)&(dist<=15.)
        if done.any():
            u=t[done]
            areas=.5*np.linalg.norm(np.cross(u[:,1]-u[:,0],u[:,2]-u[:,0]),axis=1)
            valid=areas>0
            if valid.any():
                yield p[done][valid],areas[valid],ids[done][valid]
        split=(longest>pitch**2)&(dist<=15.+np.sqrt(longest))
        if split.any():
            u=t[split]
            j=edges[split].argmax(1)
            ix=np.arange(len(u))
            a,b,c=[u[ix,(j+offset)%3] for offset in range(3)]
            mid=.5*(a+b)
            m=len(u)
            nxt=np.empty((2*m,3,3),t.dtype)
            nxt[:m,0],nxt[:m,1],nxt[:m,2]=a,mid,c
            nxt[m:,0],nxt[m:,1],nxt[m:,2]=mid,b,c
            todo.append((nxt,np.tile(ids[split],2)))


def reference_dist(tri,x,threads):
    if not len(tri):
        return np.full(len(x),np.inf)
    import open3d as o3d
    scene=o3d.t.geometry.RaycastingScene(nthreads=threads)
    xyz=np.ascontiguousarray(tri.reshape(-1,3),dtype=np.float32)
    f=np.arange(len(xyz),dtype=np.uint32).reshape(-1,3)
    scene.add_triangles(o3d.core.Tensor(xyz),o3d.core.Tensor(f))
    return scene.compute_distance(o3d.core.Tensor(np.asarray(x,dtype=np.float32)),nthreads=threads).numpy().astype(float)


def harmonic(p,r):
    if r is None:
        return None
    if p is None or p+r==0:
        return 0.
    return 2*p*r/(p+r)


def evaluate(tri,tree,ref,obs,plane,threads):
    raw=np.zeros((2,3))
    n=0
    active=np.zeros(len(tri),bool)
    for p,w,idx in quadrature(tri,tree):
        seen,above=domain(p,obs,plane)
        dist=ref['tree'].query(p,distance_upper_bound=10.00001)[0]
        both=seen&above
        n+=int(both.sum())
        active[idx[both]]=True
        for j,take in enumerate((both,seen)):
            raw[j,0]+=w[take].sum()
            raw[j,1]+=w[take&(dist<=5)].sum()
            raw[j,2]+=w[take&(dist<=10)].sum()
    dist=reference_dist(tri,ref['points'],threads)
    mask=ref['allowed']
    area=raw[0,0]
    output=dict(pred_area_mm2=float(area),faces=int(active.sum()),samples=n,
                faces_per_mm2=float(active.sum()/area) if area else None,
                scan_area_est_mm2=float(ref['weight'][mask].sum()),scan_voxels=int(mask.sum()),
                scan_raw_in_balls=ref['raw_weak'],scan_voxels_in_balls=len(mask),
                density_capped_in_balls=ref['capped'],dtu_pred_area_mm2=float(raw[1,0]),
                dtu_scan_voxels=int(ref['above'].sum()))
    for j,k in enumerate((5,10),1):
        for name,q,eligible,weight in (('',0,mask,ref['weight']),
                              ('uniform_',0,mask,np.ones(len(mask))),
                              ('dtu_',1,ref['above'],ref['weight'])):
            den=weight[eligible].sum()
            precision=float(raw[q,j]/raw[q,0]) if raw[q,0] else None
            recall=float(weight[eligible&(dist<=k)].sum()/den) if den else None
            output.update({name+'P'+str(k):precision,name+'R'+str(k):recall,
                           name+'F'+str(k):harmonic(precision,recall)})
    return output,dist


def compare(record,dist,baseline,prior,ref):
    row=dict(record)
    row['pred_area_delta_mm2']=record['pred_area_mm2']-baseline['pred_area_mm2']
    row['faces_delta']=record['faces']-baseline['faces']
    row['density_delta']=record['faces_per_mm2']-baseline['faces_per_mm2'] if (
           record['faces_per_mm2'] is not None and baseline['faces_per_mm2'] is not None) else None
    w=ref['weight']*ref['allowed']
    for k in (5,10):
        gain=w[(prior>k)&(dist<=k)].sum()
        loss=w[(prior<=k)&(dist>k)].sum()
        row[f'fixed{k}_mm2_est']=float(gain)
        row[f'broken{k}_mm2_est']=float(loss)
        row[f'net{k}']=float((gain-loss)/w.sum()) if w.sum() else None
        f=record['F'+str(k)]
        row[f'deltaF{k}_pp']=100*(f-baseline['F'+str(k)]) if f is not None else None
    return row


def parent_for(arm):
    name=arm.lower()
    return 'I3' if name=='i3' or name.startswith(('i3-','i3_')) else 'A0'


def compatible_folders(a,tag,meta,ref,sites):
    for folder in a.reuse:
        old=folder/tag
        files=[folder/'protocol.json',old/'status.json',old/'reference.npz']
        if not all(x.is_file() for x in files):
            continue
        protocol=io.read(path(files[0]))
        stamp=io.read(path(files[1]))
        if (protocol['policy']!=POLICY or stamp['truth_sha']!=meta['truth_sha']
               or stamp['registered']!=meta['registered']):
            continue
        with np.load(path(files[2]),allow_pickle=False) as cached:
            equal=all(np.array_equal(cached[k],v) for k,v in
                dict(centers_mm=sites,xyz=ref['points'],weight=ref['weight'],
                     score_mask=ref['allowed'],above=ref['above']).items())
        if equal:
            yield old,stamp['library']


def find_cache(caches,key,parent,bank,ref):
    for folder,library in caches:
        j=folder/(key+'.json')
        z=folder/(key+'.npz')
        if not j.is_file() or not z.is_file() or parent not in library:
            continue
        if library[parent]['sha']!=bank[parent]['sha']:
            continue
        arms=[arm for arm,info in library.items() if info['sha']==key and parent_for(arm)==parent]
        if not arms:
            continue
        note=io.read(path(j))
        with np.load(path(z),allow_pickle=False) as old:
            a,b=old['within5'],old['within10']
        if a.dtype!=bool or b.dtype!=bool or a.shape!=ref['allowed'].shape or b.shape!=a.shape or (a & ~b).any():
            raise ValueError('Invalid cached threshold membership')
        m=note['metrics']
        if m['scan_voxels']!=int(ref['allowed'].sum()):
            raise ValueError('Cached metric denominators differ')
        w=ref['weight']*ref['allowed']
        if w.sum()>0:
            for threshold,membership in ((5,a),(10,b)):
                if abs(float(w[membership].sum()/w.sum())-m['R'+str(threshold)])>1.e-12:
                    raise ValueError('Cached mesh recall does not reproduce')
        # Only <=5 and <=10 membership is consumed by compare(). Use matching
        # category representatives, never report these as metric distances.
        return m,np.where(a,0.,np.where(b,7.5,np.inf)),dict(folder=str(folder),
            receipt_sha=io.sha(j),thresholds_sha=io.sha(z),arms=arms,parent=parent)
    return None


def score(a,n,bank):
    import open3d as o3d
    tag=f'scan{n}'
    files=[path(a.dataset/q) for q in (f'ObsMask/ObsMask{n}_10.mat',f'ObsMask/Plane{n}.mat',
                                         f'Points/stl/stl{n:03d}_total.ply')]
    regfile=path(a.r6/'controls'/tag/'registered.json')
    reg=io.read(regfile)
    if reg['radius_m']!=.015 or bank['A0']['sha']!=reg['A0']:
        raise ValueError('Weak mask or parent no longer matches the input registration')
    sites=np.asarray(reg['weak'],float)*1000
    if sites.ndim!=2 or sites.shape[1]!=3 or not np.isfinite(sites).all() or not len(sites):
        raise ValueError('Expected at least one finite registered center')
    tree=cKDTree(sites)
    obs=loadmat(files[0])
    plane=loadmat(files[1])['P'].reshape(4)
    cloud=o3d.io.read_point_cloud(str(files[2]))
    x=np.asarray(cloud.points)
    ref=make_reference(x,tree,obs,plane)
    dst=a.out/tag
    dst.mkdir()
    meta=dict(truth_sha={f.name:io.sha(f) for f in files},registered=io.sha(regfile),sites=len(sites),
              library={k:bank[k] for k in a.arms if k in bank},missing=[k for k in a.arms if k not in bank])
    io.put(dst/'status.json',meta)
    if ref is None:
        io.put(dst/'status.json',dict(meta,status='NA_no_scan_in_registered_region'))
        return []
    io.npz_atomic(dst/'reference.npz',centers_mm=sites,xyz=ref['points'],weight=ref['weight'],
                  score_mask=ref['allowed'],above=ref['above'])
    rows=[]
    archive={}
    caches=list(compatible_folders(a,tag,meta,ref,sites))
    for arm in a.arms:
        if arm not in bank:
            continue
        p=path(Path(bank[arm]['path']))
        key=bank[arm]['sha']
        io.verified(p,key)
        parent=parent_for(arm)
        if key not in archive:
            start=monotonic()
            prior_result=find_cache(caches,key,parent,bank,ref)
            reused=None
            timings={}
            if prior_result is not None:
                metrics,dist,reused=prior_result
            else:
                mesh=o3d.io.read_triangle_mesh(str(p))
                verts=np.asarray(mesh.vertices)*1000.
                faces=np.asarray(mesh.triangles)
                if not len(faces) or not np.isfinite(verts).all():
                    raise ValueError('Empty or invalid PLY')
                after_load=monotonic()
                tri=subset(verts,faces,tree)
                after_subset=monotonic()
                del faces,verts,mesh
                metrics,dist=evaluate(tri,tree,ref,obs,plane,a.threads)
                del tri
                timings=dict(load=after_load-start,subset=after_subset-after_load,quadrature_and_knn=monotonic()-after_subset)
            archive[key]=(metrics,dist)
            io.npz_atomic(dst/(key+'.npz'),within5=dist<=5,within10=dist<=10)
            io.put(dst/(key+'.json'),dict(seconds=monotonic()-start,source=str(p),metrics=metrics,reused=reused,timings=timings))
            print('weak-fast',tag,arm,'reuse' if reused else 'compute',round(monotonic()-start,3),timings,flush=True)
        data,dist=archive[key]
        baseline,prior=archive[bank[parent]['sha']]
        row=dict(scan=n,arm=arm,parent=parent,mesh_sha=key,**compare(data,dist,baseline,prior,ref))
        rows.append(row)
        table(dst/'weak.csv',rows)
        print('weak',n,arm,*[row[k] for k in ('P5','R5','F5','F10','deltaF5_pp','pred_area_delta_mm2')],flush=True)
    io.put(dst/'status.json',dict(meta,status='scored',distinct_outputs=len(archive)))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('r6','dataset','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--stage',default='6F')
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--scan',nargs='+',type=int,choices=SCANS,default=SCANS)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--reuse',type=Path,nargs='+',default=[])
    a=p.parse_args()
    a.r6,a.dataset=path(a.r6),path(a.dataset)
    a.out=a.out.resolve()
    a.reuse=[path(q) for q in a.reuse]
    if any(q in a.out.parents or a.r6 not in q.parents for q in a.reuse):
        p.error('Prior results must be separate folders below R6')
    if (ROOT not in a.out.parents or a.r6 not in a.out.parents or a.out.exists() or
        Path(a.stage).name!=a.stage or not a.stage.startswith('6F') or a.threads<1):
        p.error('Use a fresh output under R6 and a frozen library stage')
    frozen=path(a.r6/a.stage/'frozen.json')
    banks=io.read(frozen)
    a.arms=list(dict.fromkeys(['A0']+(['I3'] if any(parent_for(n)=='I3' for n in a.arms) else [])+a.arms))
    a.out.mkdir(parents=True)
    protocol=dict(policy=POLICY,stage=a.stage,frozen_sha256=io.sha(frozen),arms=a.arms,scans=list(a.scan),
                  code_sha256=io.sha(Path(__file__)),reuse=list(map(str,a.reuse)),
                  subdivision='Both children fused into a breadth-level array with bounded chunks. Same leaf geometry.')
    io.put(a.out/'protocol.json',protocol)
    rows=[]
    for n in a.scan:
        rows.extend(score(a,n,banks[f'scan{n}']))
    table(a.out/'weak.csv',rows)
    summary=[]
    for arm in a.arms:
        group=[r for r in rows if r['arm']==arm]
        if len(group)!=len(a.scan):
            continue
        entry=dict(arm=arm,scenes=len(group))
        for metric in ('P5','R5','F5','P10','R10','F10','uniform_F5','dtu_F5','deltaF5_pp','net5',
                       'pred_area_mm2','pred_area_delta_mm2','faces_per_mm2','density_delta'):
            values=[r[metric] for r in group]
            entry[metric]=None if None in values else float(np.mean(values))
        entry['improved']=sum(r['deltaF5_pp'] is not None and r['deltaF5_pp']>1.e-8 for r in group)
        summary.append(entry)
    table(a.out/'average.csv',summary)
    io.put(a.out/'summary.json',dict(protocol=protocol,rows=len(rows),summary=summary))
    print('averages',[(x['arm'],x['F5'],x['F10'],x['deltaF5_pp']) for x in summary],flush=True)


if __name__=='__main__':
    main()
