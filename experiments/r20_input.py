"""20D4. Parent-conditional input risk for immutable extension banks. Inputs only."""
from .r20_combine import *
from .r19_phase import cameras,grid,tri,table
from .r19_direct import summarize
SHIFTS20=[(0.,0.),(.5,.5),(.1729,.6383),(.8271,.3617)]
def work(d,n,scenes,combinations,offsets,scales):
    t=time.monotonic();rows=[];parents={p for p,s in combinations.values()}
    for scale in scales:
        for j,(du,dv) in enumerate(offsets):
            q=grid(scale,du,dv)
            for i,cam in enumerate(cameras(n,scale)):
                R=io.raw_rays(cam,q)
                A={k:(to(cast(S,R)) if k in parents else cast(S,R)) for k,S in scenes.items()}
                for arm,(p,s) in combinations.items():
                    a=A[p];z=A[s]
                    row=dict(scan=n,arm=arm,parent=p,added=s,phase_id=j,du=du,dv=dv,cam=i,scale=scale,
                        n=len(R),valid=int(a.isfinite().sum()))
                    row.update(summarize(a,z))
                    rows.append(row)
                table(d/'input.csv',rows)
            print('PHASE',n,scale,j,len(rows),round(time.monotonic()-t,2),flush=True)
    return rows
def run(n,out):
    torch.set_num_threads(2);st=time.monotonic();d=folder('R20')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    f,h1=bank20(n,'20B');u,h2=bank20(n,'20C2')
    tail,h,p=tails(n);assert f['flat']==p
    A={k:f[k] for k in ['flat','one']};A.update({k:u[k] for k in ['intra','both','anchor','sanchor']})
    scenes={k:tri(v)[1] for k,v in A.items()};scenes.update({k:geometry(*b) for k,b in tail.items()})
    combinations={k:k.split('_') for k in COMBOS+['flat_quad','flat_phase','flat_buffer','one_quad']}
    rows=work(d,n,scenes,combinations,SHIFTS20,['work','native'])
    assert len(rows)==len(combinations)*len(SHIFTS20)*6
    io.put(d/'sealed.json',dict(scan=n,source=[h1,h2],tail=h,bank=A,files={'input.csv':io.sha(d/'input.csv')},
        combinations=combinations,shifts=SHIFTS20,code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,len(rows),round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='20D4b');p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.out)
