"""R53C. Fit scalar amplitude, no new direction. Working-grid lumped
bilinear projection of the fixed original-image correction onto the U--C
segment. Controls match the total restored absolute displacement per scan."""
import sys,torch
from pathlib import Path
from torch.nn.functional import interpolate
from r53_build import A,B,R,T,J,load,sha,read,build
P=sha(Path(__file__).resolve());OUT=J/'results/R53C'
def matrix(n,r,x):
    return interpolate(torch.eye(n,device=x.device,dtype=torch.float64)[None],size=r,mode='linear',align_corners=False)[0].T
def amplitude(d,step):
    m=matrix(32,504,d);n=matrix(42,672,d)
    def scatter(x):return m.T@x.double()@n
    den=scatter(d.square())
    field=(scatter(d*step)/den.clamp_min(1.e-12)).clamp(0.,1.)
    q=(m@field@n.T).clamp(0.,1.).float()
    assert q.shape==d.shape and torch.isfinite(q).all()
    return q,field
def make(n,w,src,u,c,v):
    a=T(u['delta']);delta=T(c['delta'])-a
    step=(T(v['z'])-T(u['z']))*1000.
    q,co=amplitude(delta,step)
    alpha=float((q*delta.abs()).double().sum()/delta.abs().double().sum())
    assert 0<=alpha<=1
    results={}
    for t,p in [('Local',q),('Amount',torch.full_like(q,alpha))]:
        z=a+p*delta
        assert (z>=torch.minimum(a,T(c['delta']))-1.e-5).all() and (z<=torch.maximum(a,T(c['delta']))+1.e-5).all()
        z=torch.min(torch.max(z,torch.minimum(a,T(c['delta']))),torch.maximum(a,T(c['delta'])))
        info=dict(mean_q=float(p.mean()),std_q=float(p.std()),alpha=alpha,move=float(z.abs().double().mean()),
                  change=float((z-a).abs().double().mean()),active=int((p>.01).sum()),ctrl=int(co.numel()))
        results[t]=(z,info)
    assert abs(results['Local'][1]['change']-results['Amount'][1]['change'])<1.e-6
    return results
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build(OUT,P,['Local','Amount'],make,'0.70 to 1.00. 32x42 bilinear local scalar, from U70 first real-image solve. Equal absolute displacement / equal compute, identical full second pass.', '53limitC',1550000000)
