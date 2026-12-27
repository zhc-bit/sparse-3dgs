"""124. Frozen optical intervention across two motion amplitudes and two physical aperture choices. No selection."""
from contextlib import contextmanager
from r53_diffuse import build
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R124A'
from r53_build import PIN
from experiments import r33_adapt as AF
TAGS=['FullOne','ShortOne','FullTwo']
cache={};original=B.field
def model(n,trip,w,src,u,pre,b):
    cache.clear()
    p=read(src/'sealed.json',read(src.parent/'dev-sealed.json',PIN)[str(n)])
    ref=J/f'results/R55B/scan{n}'
    bpin=read(ref/'sealed.json',read(ref.parent/'dev-sealed.json','37bfe1cb47a18b06875d35fc68061e2c426eeb64b6f166d0d3b18a9aace0e62b')[str(n)])
    seen={};data={}
    for tag,fieldname in zip(TAGS,['C','U70','FullST']):
        if fieldname=='FullST':
            v=bpin;d=ref
            val=load(R.match(d/'FullST-state.npz',v['tables']['FullST-state.npz']))
        else:
            v=p;d=src
            folder=d/('stereo-'+fieldname)
            R.match(folder/'verified.json',v['stereo'][fieldname]);R.verify(folder)
            val=load(folder/'update.npz')
        old=read(d/fieldname/'verified.json',v['cells'][fieldname])
        assert old['request']['data']==B.sig(val)
        seen[tag]=dict(positions=old['positions'],expected=B.sig(val),control=v['cells'][fieldname])
        data[tag]=(val,dict(method=tag,base=fieldname))
    raw=T(trip[0]);K=T(w['K'])
    factor=((raw[:,0,0]*raw[:,1,1])/(K[:,0,0]*K[:,1,1])).sqrt()
    assert (factor>1.).all() and torch.isfinite(factor).all()
    cache.update(factor=factor,n=n,cases=seen)
    return data,seen
def custom(label,d):
    @contextmanager
    def scope():
        ref=F.reference_cam;mix=F.mix_mats
        proof={}
        def sensor(w,g):
            f=ref(w,g);r=(f.reshape(3,-1)*cache['factor'][:,None]).flatten().contiguous()
            proof.update(ratio=k.arr(cache['factor']).tolist(),fingerprint=k.rawsha(k.arr(r)))
            return r
        def mapfreq(w,g,f0,bank):
            mix(w,g,ref(w,g),bank)
            values=[]
            for q in bank:
                i=q['view'];old=q['mix'].chunk(3)[i].mean()
                q['mix']=AF.blend(q['cam'],g[0],f0)
                actual=q['mix'].chunk(3)[i]
                m=3. if q['s']==3 else (1./3. if q['s']==-3 else 1.)
                target=(1.125*(m/cache['factor'][i]).square()-.125).clamp(0.,1.)
                assert (actual-target).abs().max()<.0001
                values.append([i,int(q['s']),float(old),float(actual.mean())])
            proof['mix']=values
        def fit(scan,e,bank,x0,arm,trace):
            assert arm=='Risk4' and scan==0 and len(bank)==9
            a,info=W.fit_w(scan,e,bank,x0,arm,trace)
            R.put(d/'optics124.json',dict(label=label,loss=info,hash=k.rawsha(k.arr(a)),program=P,frequency=proof))
            return a,info
        with patch.object(F,'fit_w',fit),patch.object(F,'reference_cam',sensor),patch.object(F,'mix_mats',mapfreq):yield
    return scope
def field(trip,w,data,d,r):
    assert r['scan']==cache['n'] and B.sig(data)==cache['cases'][r['tag']]['expected']
    out=original(trip,w,data,d,r,custom(r['tag'],d))
    assert out['positions']==cache['cases'][r['tag']]['positions'] and read(d/'optics124.json')['label']==r['tag']
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    with patch.object(B,'field',field):
        build('R124A',P,TAGS,model,'Diagnostic only. Fixed old endpoints except for the previously locked reference.','124limitA',1920000000)
