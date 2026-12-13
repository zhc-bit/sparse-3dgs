"""24D3: verify exactly reproducible endpoints before measuring any independent rays."""
from . import r24_vstate as v
from .r24_eval import *
@torch.no_grad()
def run(n,out,src,prior):
    torch.set_num_threads(2);precision();d=outdir(n,out)
    q=b24(n,src)[1];assert q['code']==io.sha(Path(v.__file__))
    signs={(int(x['cam']),x['arm']):x for x in rows(valid24(n,src,'states.csv'))}
    assert len(signs)==1+24*len(v.TESTS)
    assert b24(n,q['src'])[2]==q['prior'][str(n)]
    evaluate(n,d,src,prior,q,signs,((r['cam'],r['arm'],g) for r,g in v.bank(n,q['src'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--out',default='24D3');p.add_argument('--src',default='24D2')
    a=p.parse_args();prior=lock24(a.src)
    for n in a.scan:run(n,a.out,a.src,prior)

