"""24C2. Evaluate added surface patches as true Gaussian states."""
from .r24_eval import *
from . import r24_layers as add
@torch.no_grad()
def run(n,out,src,prior):
    precision();torch.set_num_threads(2)
    signs,q,h=endpoint(n,src);assert h==prior[str(n)] and q['code']==io.sha(Path(add.__file__))
    evaluate(n,outdir(n,out),src,prior,q,signs,add.make(n,src))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,type=int,choices=NS)
    p.add_argument('--out',default='24C2');p.add_argument('--src',default='24C1');a=p.parse_args()
    prior=lock24(a.src)
    for n in a.scan:run(n,a.out,a.src,prior)
