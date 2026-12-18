"""CUDA smoke test for R44. No DTU data. All views and points are generated here."""
import argparse,re
from types import SimpleNamespace
import numpy as np
import torch
from . import r44_real as R
from .r44_real import P,L,rec,sh

def invent(l):
    rng=np.random.default_rng(440129)
    h,w=50,68;j,i=np.mgrid[-2:h+2,-2:w+2]
    k=np.array([[80,0,32.1],[0,84.,26.4],[0,0,1.]])
    n=j.size;x=i.flatten();y=j.flatten()
    z=.78+rng.uniform(-.0006,.0006,n)
    pos=P.unproject(np.c_[x,y],z,k,np.eye(4))
    q=np.zeros((n,4));q[:,0]=1.
    c=rng.uniform(.29,.7,(n,3))
    b=sh.width(l)
    field=dict(xyz=pos,quat=q,scale=rng.uniform(.008,.011,(n,2)),reference=82./z,
               axis=rng.uniform(.54,.83,(n,2)),color=c,coeff=rng.normal(0,.04,(n,b,3)),
               origin=rng.normal(0,.2,(n,b)))
    s=L.start({a:v.astype('f4') for a,v in field.items()})
    obj=R.gpu(s);views=[];photos=[];Z=[]
    for j,idx in enumerate(P.VIEW):
        e=np.eye(4);e[0,3]=(j-1)*.017
        v=P.View(f'work-{idx}',k,e,h,w,'source',idx);views.append(v)
        r=R.cpu(R.render(obj,v));im=np.rint(255.*r['rgb']).astype('u1')
        im[18:32,4:19]=[0,0,0];photos.append(im);Z.append(r['z'])
    return SimpleNamespace(s=s,obj=obj,work=views,Z=np.stack(Z),rgb=np.stack(photos)),np.where((x>=30)&(x<36)&(y>=23)&(y<29))[0]

@torch.no_grad()
def test(l,d):
    S,rows=invent(l);s=S.s
    part,m=R.observe(S)
    assert part['stable2'].sum()>1500 and part['eligible'].sum()>10
    assert np.isfinite(part['gradient']).all() and np.max(part['gradient'])>0
    dest=d/f'degree-{l}';p=dest/'original'
    h=L.export(p,s);copy=L.reload(p,h)
    assert copy.fingerprint==s.fingerprint
    good=R.gpu(copy)
    # Negative control covers the old front surface at a known central patch.
    bad={k:v[rows].copy() for k,v in s.field.items()}
    bad['xyz']*=.78;bad['scale']*=.78;bad['color'][:]=.02;bad['axis'][:]=.84
    action=L.append(s,bad,np.ones(len(rows),'i8'),hidden=True)
    moved,_=L.apply(s,action);drop,_=L.apply(s,action,exclude=[1])
    assert drop.fingerprint==s.fingerprint
    gpu_bad=R.gpu(moved)
    checks=[]
    for v in S.work:
        p=R.cpu(R.render(S.obj,v));r=R.cpu(R.render(good,v))
        assert L.digest(p)==L.digest(r)
        c=R.paircheck(p,r,s,copy,part['stable2'],True)
        assert c['ok'] and c['stable_count']>100
        r=R.cpu(R.render(gpu_bad,v))
        vbad=R.paircheck(p,r,s,moved,part['stable2'],True)
        assert not vbad['ok'] and vbad['stable_depth']>0 and vbad['stable_ids']>0
        checks.append(dict(name=v.key,good=c,challenge=vbad))
    tests=[]
    for mode in L.MODES:
        acts=L.split(s,rows,np.arange(len(rows)),mode)
        b,stats=L.apply(s,acts)
        assert stats['net']==len(rows) and b.next_id==s.next_id+2*len(rows)
        field=R.gpu(b)
        for v in S.work:
            p=R.cpu(R.render(S.obj,v));r=R.cpu(R.render(field,v))
            c=R.paircheck(p,r,s,b,part['stable2'],True)
            tests.append(dict(mode=mode,view=v.key,**c))
        back,_=L.apply(s,acts,exclude=acts.tasks)
        assert back.fingerprint==s.fingerprint
    rec.table(dest/'edits.csv',tests)
    ret=dict(degree=l,observations=m,checks=checks,edits=len(tests),eligible=int(part['eligible'].sum()),
             n=len(s.field['xyz']),bad_depth=sum(i['challenge']['stable_depth'] for i in checks),
             bad_identity=sum(i['challenge']['stable_ids'] for i in checks),
             gradient=float(part['gradient'].max()),adjoint=max(x['adjoint'] for x in m))
    rec.put(dest/'summary.json',ret)
    print('TEST44R',l,ret['n'],ret['eligible'],ret['edits'],ret['bad_depth'],ret['bad_identity'],ret['adjoint'],flush=True)
    return ret

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);args=p.parse_args()
    assert re.fullmatch('[a-zA-Z0-9_-]+',args.tag)
    R.setup();R.renderer.check_id()
    d=rec.base(44)/'reports'/'synthetic-render'/args.tag
    req=dict(tag=args.tag,seed=440129,**R.meta(__file__))
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSE44R',args.tag)
    else:
        rec.put(d/'request.json',req)
        rows=[test(l,d) for l in range(4)]
        rec.seal(d,req,sorted(x for x in d.rglob('*') if x.is_file()),cases=rows)
        rec.verify(d,req)
        print('LOCK44R',args.tag,rec.sha(d/'verified.json'),flush=True)
