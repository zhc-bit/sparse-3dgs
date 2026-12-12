"""R10B2. Reassign admissible continuation lengths within exact geometry strata.
No candidate is drawn from GT. All counterfactuals have the same number
of faces by input, orientation and continuation length within a scene.
"""
from pathlib import Path
import time,argparse
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,IDS,folder,write_mesh
from .r8_recheck import tri,cast
from .r9_direct import readmap
from .r9_connect import compact,measure_area
from .r10_mesh import parent10
from .r10_ring import prior10
from .r10_edge import parent_block
SEEDS=[601,607,613]
def describe(vs,view,direction,uv):
    conf=np.zeros(len(view));gap=np.zeros_like(conf)
    step=np.array([(1,0),(-1,0),(0,1),(0,-1)])[direction]
    for i,v in enumerate(vs):
        take=view==i
        x,y=uv[take].transpose(2,0,1)
        a,b=(uv[take]+step[take,None]).transpose(2,0,1)
        conf[take]=np.min(v['confidence'][y,x],1)
        gap[take]=np.min(v['direct'][y,x]-v['direct'][b,a],1)
    assert np.isfinite(conf).all() and np.isfinite(gap).all() and np.all(gap>.0059999)
    return conf,gap
def assigned(ids,h,v,dr,cut,conf,gap):
    n=len(cut)
    # Base three records whether zero, one, or both triangles survived at each step.
    num=np.zeros((n,12),dtype='i8')
    np.add.at(num,(ids,h-1),1)
    assert num.max()<=2
    code=num@(3**np.arange(12,dtype='i8'))+(v*4+dr)*(3**12)
    _,g=np.unique(code,return_inverse=True)
    g=g.ravel()
    lo=np.full(g.max()+1,13);hi=np.zeros_like(lo)
    np.minimum.at(lo,g,cut);np.maximum.at(hi,g,cut)
    diff=(hi[g]>lo[g])&(num.sum(1)>0)
    pool=cut[np.lexsort((cut,g))]
    def scatter(score):
        out=np.zeros_like(cut);out[np.lexsort((score,g))]=pool;return out
    choices=dict(cvwidth=cut,confidence=scatter(conf),gap=scatter(gap))
    for s in SEEDS:
        choices['random'+str(s)]=scatter(np.random.default_rng(s).random(n))
    target=None;stats={}
    for name,w in choices.items():
        code=(v[ids]*4+dr[ids])*12+h-1
        on=h<=w[ids];cnt=np.bincount(code[on],minlength=144)
        if target is None:target=cnt
        np.testing.assert_array_equal(target,cnt)
        stats[name]=dict(changed_seeds=int((diff&(cut!=w)).sum()),changed_faces=int((on!=(h<=cut[ids])).sum()))
    info=dict(edges=n,nonempty=int((num.sum(1)>0).sum()),permute=int(diff.sum()),groups=int(len(lo)),
        eligible=int(diff[ids].sum()),total=len(ids),same_counts=target.tolist(),trials=stats)
    return choices,info

def run(n):
    t=time.monotonic();r=folder('R10');k=f'scan{n}';d=r/'10B2'/k;d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    bank=parent10(n);bank.update(prior10(n,'10B',['flat','flat_short','chosen','combined']))
    rec=io.read(r/'10B'/k/'sealed.json')
    assert bank['flat']==rec['bank']['flat']
    with np.load(io.verified(r/'10B'/k/'tests.npz',rec['tests'])) as e:
        v=e['view'];dr=e['direction'];a=e['uv'];limit=e['extent'][:,0];anylen=e['length']
    with np.load(io.verified(r/'10B'/k/'flat-index.npz',rec['indices']['flat'])) as w:
        take=w['flat'];ids=w['seed'][take];h=w['level'][take]
    vs=[readmap(n,i) for i in IDS]
    confidence,gap=describe(vs,v,dr,a)
    cuts,info=assigned(ids,h,v,dr,limit,confidence,gap)
    print('MATCH',n,info['edges'],info['nonempty'],info['permute'],info['eligible'],info['total'],flush=True)
    P,Q,S=parent_block(bank['direct']);dp,dq,S2=parent_block(bank['donly'])
    m,scene=tri(bank['flat']);del scene
    x=np.asarray(m.vertices);f=np.asarray(m.triangles)
    np.testing.assert_array_equal(x[:len(P)],P)
    np.testing.assert_array_equal(f[:len(Q)],Q)
    X=x[len(P):];F=f[len(Q):]-len(P)
    assert F.min()>=0 and len(F)==len(h)
    uv=np.indices((512,512))[::-1].reshape(2,-1).T
    rays=np.concatenate([io.raw_rays(o,uv) for o in vs])
    T=np.concatenate([o['direct'].ravel()*1000. for o in vs])
    z0,_=cast(S,rays);z1,_=cast(S2,rays);del S,S2
    cuts.update(anywidth=anylen,allcombined=np.full_like(limit,12),cvcombined=limit)
    io.npz_atomic(d/'choices.npz',**cuts,confidence_value=confidence,jump=gap)
    stats={}
    for arm,ln in cuts.items():
        x0,f0,zp=(dp,dq,z1) if arm.endswith('combined') else (P,Q,z0)
        allow=h<=ln[ids]
        add=compact(X,F[allow]);st=measure_area([add])
        bank[arm]=write_mesh(d/(arm+'.ply'),[(x0,f0),add])
        M,s=tri(bank[arm]);z,face=cast(s,rays)
        bad=(T>0)&(np.abs(zp-T)<=5.)&(~np.isfinite(z)|(np.abs(z-T)>5.))
        early=(T>0)&(z<T-20.)&(~np.isfinite(zp)|(zp>=T-20.))
        st.update(over20=int(early.sum()),wrong=int(bad.sum()),added_wrong=int((bad&(face>=len(f0))).sum()))
        stats[arm]=st
        print(arm,st['faces'],round(st['area_mm2']),st['over20'],st['wrong'],st['added_wrong'],flush=True)
        del M,s
    io.put(d/'sealed.json',dict(scan=n,bank=bank,stats=stats,match=info,code=io.sha(Path(__file__)),source=io.sha(r/'10B'/k/'sealed.json'),
              selections=io.sha(d/'choices.npz'),seconds=time.monotonic()-t))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['build']);p.add_argument('--scan',type=int,choices=NS,required=True)
    run(p.parse_args().scan)

