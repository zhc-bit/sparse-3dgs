"""Same-block audit of the R50P proposal. This is read-only and intentionally cannot build models."""
from r52_products import *
import statistics as st
import r52_paired as T
import numpy as np
A=J/'reports/52-rank-lapack';OUT=PAPER/'directions'
def avg(v):return float(st.mean(v))
def main():
    q=R.verify(A);rows=[];source={}
    for n in F.DEV:
        d=A/f'scan{n}'
        match(d/'verified.json',q['request']['proof'][str(n)])
        R.verify(d);marks=read(d/'interpolation.json')
        assert len(marks)==21
        source[str(n)]=dict(finite=True,sym_residual=max(v[k] for v in marks for k in v if k.endswith('_residual')),
            orthogonality=max(v[k] for v in marks for k in v if k.endswith('_orthogonality')),jacobian_mm=max(v['maxerr_mm'] for v in marks))
        with (d/'rank.csv').open() as f:rows+=list(csv.DictReader(f))
    assert len(rows)==504
    cols=['retain','tangent_ratio','accepted_ratio','nonlinear_ratio','retained_step','rank','available','touched','weak','linearized_cost']
    scenes=[];results=[]
    for key in ('all','violating'):
        for tol in (.0001,.001,.01):
            for n in F.DEV:
                records=[r for r in rows if int(r['scan'])==n and r['arm']==key and float(r['threshold'])==tol]
                assert len(records)==21
                # Ratios only compared on identical proposals, views and weak subsets with all denominators defined.
                a=[r for r in records if all(r[c] for c in cols) and float(r['raw_energy'])>1.e-24]
                assert a and len({(r['step'],r['source']) for r in a})==len(a)
                z={c:avg([float(r[c]) for r in a]) for c in cols}
                for c in ('tangent_ratio','accepted_ratio'):
                    z[c+'_weighted']=sum(float(r['raw_energy'])*float(r[c]) for r in a)/sum(float(r['raw_energy']) for r in a)
                z['proxy_minus_real']=z['tangent_ratio']-z['accepted_ratio']
                z['jacobian_minus_finite']=z['accepted_ratio']-z['nonlinear_ratio']
                z['proxy_above']=sum(float(r['tangent_ratio'])>float(r['accepted_ratio']) for r in a)
                z['more_than_unit']=sum(float(r['tangent_ratio'])>1 for r in a)
                z['proxy_med']=st.median(float(r['tangent_ratio']) for r in a)
                z['accepted_med']=st.median(float(r['accepted_ratio']) for r in a)
                scenes.append(dict(arm=key,tol=tol,scene=n,blocks=len(a),**z))
            sub=scenes[-4:]
            for x,y in [('tangent_ratio','accepted_ratio'),('accepted_ratio','nonlinear_ratio'),('tangent_ratio_weighted','accepted_ratio_weighted')]:
                u=T.dist(list(F.DEV),[r[x] for r in sub],[r[y] for r in sub],1)
                results.append(dict(arm=key,tol=tol,x=x,y=y,**u))
            print('DIR',key,tol,sum(r['blocks'] for r in sub),sum(r['proxy_above'] for r in sub),
                  *[round(avg([r[k] for r in sub]),6) for k in ('retain','tangent_ratio','accepted_ratio','nonlinear_ratio','tangent_ratio_weighted','accepted_ratio_weighted')],flush=True)
    R.table(OUT/'paired.csv',results);R.table(OUT/'scenes.csv',scenes);R.put(OUT/'numerics.json',source)
    R.seal(OUT,dict(program=sha(Path(__file__)),matrix=sha(A/'verified.json'),note='No inference on feasibility or CD. Weighted fields sum numerator/denominator within scene; unweighted fields use mean of block ratios. retain is the trace fraction under isotropic proposal covariance, not a measured step.'),
        [OUT/k for k in ('paired.csv','scenes.csv','numerics.json')])
    print('DIR_ZERO',max(v['sym_residual'] for v in source.values()),max(v['orthogonality'] for v in source.values()),max(v['jacobian_mm'] for v in source.values()),flush=True)
if __name__=='__main__':main()
