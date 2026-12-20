"""44G14-M. Full-image interventions, sealed before evaluation. No test RGB."""
from . import r44_mipcommon as D
from .r44_mipcommon import P,H,T,B,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES
PIN={"bonsai5":"5eb2f0c3a97102df374998f52b05be5df3c095ef959530592dfc56a2e8e49b04","bonsai3":"17c732c38c8ec510d9c82989faf56897606495fe40178ba4e54c8bd881f5b810","garden5":"00bd09e78bc7448edd92bbbe23e2eba057ccedb60092c47ec1f872a1f121cfc0","garden3":"475cd2cb2c52efa98a43513624a28e98e2bdbafcd39b8dc25f664a502442702c"}
BASE=('Raw','Cond','Both')
MODES=(*BASE,'A01','A10','A25','Smooth','Overlap','Union','Same')
CUTS={'A01':.01,'A10':.10,'A25':.25}
def code():
    return {Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,D.__file__,D.D.__file__,B.__file__,H.__file__,P.__file__)}
def state(sc,t):
    pin=PIN[sc+str(N)];p=P.root(sc,'common1');rec.match(p/'verified.json',pin)
    q=rec.verify(p)['request'];assert q==D.proof(sc,q['m0'],'common1')
    obs=H.U.table(p/'sealed.csv');assert len(obs)==10
    req=dict(scenario=sc,inputs=N,pin=pin,tag=t,methods=list(MODES),cuts=CUTS,code=code())
    return D.load(sc,q['m0']),obs,req
def smooth(x,z,mu):
    b=x.copy();b[z]=0.
    if z.any():b[z]=D.D.low(b,z,mu)['smooth']
    assert np.array_equal(b[~z],x[~z])
    return b
def draw(s,j,ref):
    row,out=D.draw(s,j)
    assert {k:str(v) for k,v in row.items()}==ref and row['sameCond']==row['sameFill']==1
    mu=s[-1];m,k=out['M0'][1],out['K'][1];shared=m&k;union=m|k
    ua={v:smooth(u[0]['Cond'],union,mu) for v,u in out.items()}
    mix=(ua['K'][union]+ua['M0'][union])*.5
    record=dict(index=j,idx=row['idx'],union=int(union.sum()),shared=int(shared.sum()))
    pred={}
    for v,(arm,z,dim,a) in out.items():
        b=arm['Cond'];both=arm['Both'];result={q:arm[q] for q in BASE}
        assert np.array_equal(both,smooth(b,z,mu))
        for key,cut in CUTS.items():
            mask=a<=cut;assert np.all(mask[z])
            result[key]=smooth(b,mask,mu)
            assert np.array_equal(result[key][~mask],both[~mask])
            record[v+key+'lost']=int((mask&~z).sum())
        u=result['A25'].copy();w=(a/.25).clip(0,1)[...,None]
        u+=w*(b-u);u[a>=.25]=b[a>=.25]
        assert np.array_equal(u[a>.25],both[a>.25])
        result['Smooth']=u
        same=both.copy();same[union]=mix
        common=both.copy();common[shared]=same[shared]
        result.update(Overlap=common,Union=ua[v],Same=same)
        assert tuple(result)==MODES
        for name,t in result.items():
            assert t.dtype==np.float32 and np.isfinite(t).all() and t.min()>=0. and t.max()<=1.
            if name in ('Overlap','Same','Union'):
                assert np.array_equal(t[~union],both[~union])
            record[v+name]=B.sha(t)
        pred[v]=result
    assert np.array_equal(pred['K']['Overlap'][shared],pred['M0']['Overlap'][shared])
    assert np.array_equal(pred['K']['Same'][union],pred['M0']['Same'][union])
    return record,pred,out
@torch.no_grad()
def lock(sc,t):
    s,obs,r=state(sc,t)
    d=P.root(sc,t)
    if not (d/'verified.json').exists():
        rec.put(d/'request.json',r);st=time.monotonic();torch.cuda.reset_peak_memory_stats();z=[]
        for j in range(10):
            q,p,b=draw(s,j,obs[j]);z.append(q);del p,b;gc.collect()
            print('MASK',sc,N,j,q['M0A10lost'],q['KA10lost'],flush=True)
        rec.table(d/'sealed.csv',z);rec.seal(d,r,[d/'request.json',d/'sealed.csv'],seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,r);print('MASK_PIN',sc,N,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='mask1')
    a=p.parse_args();assert __debug__;T.setup()
    for sc in SCENES:lock(sc,a.tag);gc.collect();torch.cuda.empty_cache()
