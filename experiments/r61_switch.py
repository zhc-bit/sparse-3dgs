"""61A. Factor surface selection from crossed threshold support on frozen
source fields. This is NOT a stand-alone model, and inherits Fine RGB."""
import sys,torch
from pathlib import Path
from r59_extract import run,sha,J,R,read,T,load,k,FINE
P=sha(Path(__file__).resolve())
TAGS=['Switch','Support','Far','Near']
HIGH='9d36d8a9cd64cfb448333276c178aa88e27964b354b11a80c7d12b7d295cf351'
def split(w,u,b,trip,n,data,med):
    group=J/'results/R60B';f=group/f'scan{n}'
    a=read(f/'sealed.json',read(group/'dev-sealed.json',HIGH)[str(n)])
    p=f/'High'
    R.match(p/'verified.json',a['cells']['High']);v=R.verify(p)
    root=J/'results/R54C'
    sig=read(root/f'scan{n}/sealed.json',read(root/'dev-sealed.json',FINE)[str(n)])
    prev=read(root/f'scan{n}/Fine/verified.json',sig['cells']['Fine'])
    assert all(v[k0]==prev[k0] for k0 in ('geometry','positions'))
    assert v['request']['data']==prev['request']['data']
    high=T(load(p/'median.npz')['z']);low=T(med['z'])
    on=low>.01;active=high>.01;common=on&active
    assert low.isfinite().all() and high.isfinite().all()
    x=torch.where(common,high,low);y=torch.where(common,low,high)
    assert torch.equal(torch.where(common,y,x),low) and torch.equal(torch.where(common,x,y),high)
    both=1000.*(high.double()-low.double())
    delta=both[common];change=(delta!=0)
    stats=dict(high=a['cells']['High'],fine=sig['cells']['Fine'],total=low.numel(),active=int(on.sum()),joint=int(common.sum()),
          lost=int((on&~active).sum()),new=int((~on&active).sum()),different=int(change.sum()),
          farther=int((delta>0).sum()),nearer=int((delta<0).sum()),
          close=int(((delta.abs()<=2.5)&change).sum()),mean=float(delta[change].mean()),
          mae=float(delta[change].abs().mean()),p50=float(delta[change].abs().median()),p95=float(delta[change].abs().quantile(.95)))
    states=dict(Switch=x,Support=y,Far=torch.maximum(x,low),Near=torch.minimum(x,low))
    out={};audit={}
    for tag,z in states.items():
        mask=active if tag=='Support' else on
        assert torch.equal(z>.01,mask)
        out[tag]=k.arr(z)
        audit[tag]=dict(**stats,changed_valid=int((common&(z!=low)).sum()),valid=int(mask.sum()))
    print('SWITCH',n,stats,flush=True)
    return out,audit
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    run('R61A',P,TAGS,split,'61limitA',1500000000,'Post-hoc source mask and layer factorial with High and Fine. Unchanged Fine renderer.')
