"""19D4. Direct ray tracing of accepted subtriangles from both input grids."""
from .r19_parts import *
from .r19_direct import summarize
ARMS=[f'allthree_{mode}_{rule}' for mode in ['trim','buffer'] for rule in ['full','gapclean','half']]
PHASES=SHIFTS+[(.31,.67),(.83,.11)]
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);t=time.monotonic();d=folder('R19')/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    tail,names,tag,h=recovery(n,src)
    keys=['allthree_base_none',*ARMS];assert set(keys)<=set(names)
    Q=tri(tag['parents']['flat'])[1];inputs=[];rows=[]
    for scale in SCALES:
        cams=cameras(n,scale);assert len(cams)==3
        for j,(du,dv) in enumerate(PHASES):
            q=grid(scale,du,dv)
            for i,cam in enumerate(cams):
                R=io.raw_rays(cam,q);A=to(cast(Q,R))
                inputs.append((scale,j,i,R,A,int(A.isfinite().sum())))
            print('PARENT',n,scale,j,round(time.monotonic()-t,2),flush=True)
    del Q
    for key in keys:
        X,F=tail(key);S=geometry(X,F)
        off=len(rows)
        for scale,j,i,R,A,valid in inputs:
            du,dv=PHASES[j]
            stats=summarize(A,cast(S,R))
            rows.append(dict(scan=n,arm=key,scale=scale,phase_id=j,du=du,dv=dv,cam=i,n=len(R),valid=valid,faces=len(F),**stats))
        del X,F,S
        table(d/'direct.csv',rows)
        print('RETENTION',n,key,*[sum(x[y] for x in rows[off:]) for y in ['new','early5','early20']],round(time.monotonic()-t,2),flush=True)
    assert len(rows)==36*len(keys)
    io.put(d/'sealed.json',dict(scan=n,inputs=h,arms=keys,phases=PHASES,files={'direct.csv':io.sha(d/'direct.csv')},
           code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19D4');p.add_argument('--source',default='19D2')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)
