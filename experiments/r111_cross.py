"""111A. Fit one field to full and chart-excluded event lists on the same three real cameras."""
from contextlib import contextmanager
from r53_diffuse import build
from unittest.mock import patch
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r34_risk as W,r39_field as F
from r53_build import A,B,J,R,k,T,sha,read,load
from r58_exchange import FINE,G
P=sha(Path(__file__).resolve())
TAGS=['Cross','Turn','Random','Scale']
cache={};original=B.field
def model(n,trip,w,src,u,pre,b):
    cache.clear()
    base=J/f'results/R54C/scan{n}'
    proof=read(base/'sealed.json',read(base.parent/'dev-sealed.json',FINE)[str(n)])
    data=load(R.match(base/'Fine-state.npz',proof['tables']['Fine-state.npz']))
    R.match(base/'Fine/verified.json',proof['cells']['Fine']);old=R.verify(base/'Fine')
    assert B.sig(data)==old['request']['data']
    s=T(data['z']);y=T(data['target']);m=T(data['mask']).bool()
    g=F.build(w,s);uv=G.uvgrid(504,672)
    for i in range(3):
        K,E=T(w['K'][i]),T(w['E'][i])
        xyz=(s[i,...,None]*(uv@torch.linalg.inv(K).T)-E[:3,3])@E[:3,:3]
        assert torch.allclose(xyz.reshape(-1,3),g[0][i*338688:(i+1)*338688],atol=1.e-6,rtol=1.e-6)
    assert torch.equal(g[3],T(w['rgb']).reshape(-1,3)/255.)
    cache.update(n=n,positions=old['positions'],expected=B.sig(data),y=torch.where(m,y,0.))
    return {t:(data,dict(training=t)) for t in TAGS},dict(original=proof['cells']['Fine'],source_order='camera row column')
def custom(label,d):
    @contextmanager
    def scope():
        origfit=F.fit_w;orig=W.direct34
        def fit(scan,e,bank,x0,arm,trace):
            assert arm=='Risk4' and scan==0 and len(bank)==9 and x0.shape==(2,1016064)
            groups=torch.arange(3,device=x0.device).repeat_interleave(338688)
            if label=='Random':
                gen=torch.Generator(device=x0.device).manual_seed(111000+cache['n'])
                groups=groups[torch.randperm(len(groups),device=x0.device,generator=gen)]
            assert torch.bincount(groups).tolist()==[338688]*3
            audit=[];second={}
            for q in bank:
                i=q['view'];ids=q['ids'].long()
                off=(i+int(label=='Turn'))%3
                cut=(groups==off) if label!='Scale' else torch.zeros_like(groups,dtype=torch.bool)
                keep=~cut[ids]
                z=dict(q,factor=torch.where(keep,q['factor'],0.))
                second[id(q)]=z
                a=torch.lerp(x0[0],x0[1],q['mix']).clamp(0.,.86)
                grad=torch.zeros_like(a)
                out=orig(e,z,2,a,grad,4.,True)
                assert torch.isfinite(out).all() and torch.isfinite(grad).all() and (grad[cut]==0.).all()
                assert (grad[~cut]!=0.).any()
                if label=='Scale':assert torch.equal(z['factor'],q['factor'])
                if q['s']==1:assert torch.equal(q['goal'],cache['y'][i].flatten())
                audit.append(dict(view=i,scale=int(q['s']),events=len(ids),masked=int((~keep).sum()),
                        active=int((grad!=0).sum()),target=int((q['goal']>0).sum())))
            def twice(device,q,mode,a,g,weight,deriv):
                first=orig(device,q,mode,a,g,weight,deriv)
                extra=orig(device,second[id(q)],mode,a,g,weight,deriv)
                first[:,0]+=extra[:,0]
                return first
            with patch.object(W,'direct34',twice):
                axes,stats=origfit(scan,e,bank,x0,arm,trace)
            R.put(d/'optics111.json',dict(label=label,stats=stats,groups=k.rawsha(k.arr(groups)),program=P,
                result=k.rawsha(k.arr(axes)),diagnostic=audit))
            print('MASK111',cache['n'],label,sum(x['masked'] for x in audit),sum(x['events'] for x in audit),flush=True)
            return axes,stats
        with patch.object(F,'fit_w',fit):yield
    return scope
def field(trip,w,data,d,r):
    assert r['scan']==cache['n'] and B.sig(data)==cache['expected']
    out=original(trip,w,data,d,r,custom(r['tag'],d))
    assert out['positions']==cache['positions'] and read(d/'optics111.json')['label']==r['tag']
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    with patch.object(B,'field',field):
        build('R111A',P,TAGS,model,'Estimate one extinction law with full plus source-excluded event risks on the three original views. Same 48 steps and scene graph.','111limitA',2480000000)
