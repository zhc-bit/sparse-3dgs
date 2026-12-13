"""19E2. Materialise pre-registered, multi-view trimmed mesh variants."""
from .r19_parts import *
from .r19_export import checked
from .r19_validate import ARMS
def run(n,src,out):
    torch.set_num_threads(2);t=time.monotonic();r=folder('R19');d=r/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    tail,names,tag,h=recovery(n,src);b=base(n);p=tag['parents']['flat'];body=original(p)
    assert set(ARMS)<=set(names)
    for arm in ARMS:
        checked(d,arm,b,body,[tail(arm)])
        print('EXPORT',n,arm,b[arm]['faces'],round(time.monotonic()-t,1),flush=True)
    io.put(d/'sealed.json',dict(scan=n,bank=b,parent=p,source=h,files={},arms=ARMS,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(ARMS),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19E2');p.add_argument('--source',default='19D2')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)
