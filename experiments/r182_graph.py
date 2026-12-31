"""TNT: preserve the original supported cycle or fall back to two source-only peers per camera."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import r182_tnt as T

IDS = T.IDS
HERE = Path(__file__).resolve()
PARENT = T.HERE
BIND = T.bind_ring
TRAIN = T.run
MODE = 'source-overlap-nearest-2'


def matches(trip):
    """Count reciprocal, distinctive ORB correspondences consistent with the fixed epipolar geometry."""
    import cv2
    K,E,imgs,_ = trip
    out = {}
    orb = cv2.ORB_create(nfeatures=1800)
    desc = []
    for x in imgs:
        keys,b = orb.detectAndCompute(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),None)
        desc.append((np.array([p.pt for p in keys],dtype=float).reshape(-1,2),b))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    def pairs(a,b):
        return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(a,b,k=2) if m.distance<.8*n.distance}
    for i in IDS:
        for j in IDS[i+1:]:
            a,d = desc[i]
            b,e = desc[j]
            ij,ji = (pairs(d,e),pairs(e,d)) if min(len(a),len(b))>=2 else ({},{})
            good = [(u,v) for u,v in ij.items() if ji.get(v)==u]
            x,y = (np.array(good,dtype=int).reshape(-1,2)).T
            rel = E[j]@np.linalg.inv(E[i])
            u,v,w = rel[:3,3]
            cross = np.array([[0.,-w,v],[w,0.,-u],[-v,u,0.]])
            F = np.linalg.inv(K[j]).T@cross@rel[:3,:3]@np.linalg.inv(K[i])
            l = np.column_stack((a[x],np.ones(len(x))))
            r = np.column_stack((b[y],np.ones(len(y))))
            fwd,rev = l@F.T,r@F
            err = abs((fwd*r).sum(1))
            denom = np.minimum(np.linalg.norm(fwd[:,:2],axis=1),np.linalg.norm(rev[:,:2],axis=1))
            keep = (denom>1.e-12)&(err<=2.*denom)
            def cells(p):
                return len(np.unique(np.floor(p[keep,:2]/[T.W/6,T.H/4]),axis=0))
            out[min(i,j),max(i,j)] = dict(mutual=len(x),epipolar=int(keep.sum()),
                                            cells=min(cells(l),cells(r)))
    return out


def parts(chosen):
    groups = []
    seen = set()
    for i in IDS:
        if i in seen:
            continue
        group = {i}
        while True:
            old = len(group)
            for a,bs in chosen.items():
                for b in bs:
                    if a in group or b in group:
                        group.update((a,b))
            if old==len(group):
                break
        groups.append(sorted(group))
        seen.update(group)
    return groups


def fallback(rows):
    def rank(i,j):
        a = rows[i,j]
        return (a['tier'],a['distance_solver'],-a['epipolar'],-a['overlap'],j)
    ids = {i:sorted((j for j in IDS if j!=i),key=lambda j:rank(i,j)) for i in IDS}
    chosen = {i:v[:2] for i,v in ids.items()}
    changes = []
    while len(parts(chosen))>1:
        groups = parts(chosen)
        opts = []
        for group in groups:
            for i in group:
                j = next(t for t in ids[i] if t not in group)
                for old in reversed(chosen[i]):
                    alt = dict(chosen)
                    alt[i] = sorted([k for k in chosen[i] if k!=old]+[j],key=lambda k:rank(i,k))
                    if len(parts(alt))<len(groups):
                        opts.append(((rank(i,j),-ids[i].index(old),i),i,old,j,alt))
        T.need(opts,'no connectivity-preserving swap')
        _,i,old,j,chosen = min(opts,key=lambda p:p[0])
        changes.append(dict(source=i,removed=old,added=j))
    return chosen,changes


def bind(trip,rec,strategy,report):
    T.need(strategy=='nearest-cycle','use default --strategy nearest-cycle')
    meta = {}
    def capture(name,value):
        if name=='camera_geometry':
            meta.update(value)
        report(name,value)
    cause = None
    try:
        chosen = BIND(trip,rec,strategy,capture)
    except ValueError as error:
        cause = str(error)
        if not cause.startswith(('no mutually supported ring,','source set does not surround optical focus,')):
            raise
    cams = rec['cameras']
    d = np.array(rec['selection']['center_distances'])
    data = matches(trip) if cause else {}
    rows = {}
    for i in IDS:
        for j in IDS:
            if i==j:
                continue
            pair = data.get(tuple(sorted((i,j))))
            f,b = meta['directed_frustum'][i][j],meta['directed_frustum'][j][i]
            mutual = min(f,b)
            allowed = meta['allowed'][i][j]
            confirmed = bool(pair and pair['epipolar']>=8 and pair['cells']>=3)
            tier = (0 if confirmed and allowed else 1 if confirmed else 2 if allowed and mutual>=.1
                    else 3 if allowed else 4 if mutual>0 else 5)
            warn = []
            if not allowed:
                warn.append('fails_original_angle_or_frustum_rule')
            if mutual<.1:
                warn.append('little_focus_plane_overlap')
            if pair and not confirmed:
                warn.append('insufficient_distributed_epipolar_matches')
            rows[i,j] = dict(i=i,j=j,first=cams[i]['name'],second=cams[j]['name'],
                   distance_solver=float(d[i,j]),distance_world=float(d[i,j]*rec['gauge']['scale']),
                   center_deg=meta['center_angle_deg'][i][j],axes_deg=meta['look_angle_deg'][i][j],
                   forward=f,reverse=b,overlap=mutual,allowed=allowed,tier=tier if pair else None,
                   evidence_tested=bool(pair),warnings=warn,closing=False,**(pair or {}))
    changes = []
    if cause:
        chosen,changes = fallback(rows)
        rec['selection'].update(strategy=MODE,tour=None,chosen={str(i):chosen[i] for i in IDS},
                  edges=[rows[i,j] for i in IDS for j in chosen[i]],fallback_reason=cause)
        for i in IDS:
            cams[i].update(neighbors=chosen[i],neighbor_names=[cams[j]['name'] for j in chosen[i]])
    T.need(len(parts(chosen))==1 and all(len(set(chosen[i]))==2 and i not in chosen[i] for i in IDS),'source degree')
    quality = []
    for i in IDS:
        edges = [rows[i,j] for j in chosen[i]]
        n = sum(bool(e['warnings']) for e in edges)
        quality.append(dict(source=i,name=cams[i]['name'],neighbors=chosen[i],edges=edges,
                       warning_edges=n,both_weak=n==2,in_degree=sum(i in chosen[k] for k in IDS)))
    audit = dict(strategy=rec['selection']['strategy'],original_failure=cause,
            parent_sha256=T.sha(PARENT),driver_sha256=T.sha(HERE),connections=changes,sources=quality,
            warning_edges=sum(v['warning_edges'] for v in quality),
            both_weak=[v['source'] for v in quality if v['both_weak']],
            policy='If original cycle fails: ORB 1800, reciprocal 0.8 ratio, calibrated symmetric epipolar distance <=2 px at 1600x1200; >=8 inliers in >=3 of 24 cells in both images. Prefer this support plus prior angle rule, then support alone, then allowed with >=10% focus overlap, then allowed, then overlap, then remaining. Nearest center within tier. Minimal connectivity swaps. Correspondences are a proxy only.',
            candidates=list(rows.values()))
    report('graph_quality',audit)
    print('R182_GRAPH',rec['scene'],audit['strategy'],'warning_edges',audit['warning_edges'],
          'both_weak',audit['both_weak'],'bridges',changes,flush=True)
    return chosen


def train(C,J,d,a,trip,receipt,chosen,event):
    a.strategy = receipt['selection']['strategy']
    a.parent_sha256 = T.sha(PARENT)
    a.graph_quality_sha256 = T.sha(d/'graph_quality.json')
    return TRAIN(C,J,d,a,trip,receipt,chosen,event)


if __name__=='__main__':
    T.need(HERE.parent==PARENT.parent,'driver paths')
    with patch.object(T,'HERE',HERE),patch.object(T,'bind_ring',bind),patch.object(T,'run',train):
        T.main()
