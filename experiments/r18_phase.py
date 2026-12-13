"""18B5. Sampling-phase stress tests on frozen actions.
Re-use exact training cameras but shift the pixel lattice without refitting.
"""
from .r18_guard import *
KEYS='quad work native pq pixel combined inter checked invisible strict cautious stable allthree'.split()
PHASES=[(0.,0.),(.5,0.),(0.,.5),(.5,.5)]
def stress_rays(n):
    m,P=tri(parent(n)[0]);jobs=[]
    for scale in ['work','native']:
        use=[cam for g,k,cam,z in camera_specs(n) if g==scale]
        h,w=(H,W) if scale=='work' else (1200,1600)
        for du,dv in PHASES:
            yy,xx=np.indices((h-int(dv>0),w-int(du>0)))
            uv=np.column_stack((xx.ravel()+du,yy.ravel()+dv))
            rays=np.vstack([io.raw_rays(cam,uv) for cam in use])
            u=io.cast(P,rays,2)[0]
            z=np.where(np.isfinite(u),u*1000.,np.inf)
            yield scale,du,dv,rays,z
def counts(n,k,scale,du,dv,z,t):
    A=to(z);B=to(t);valid=A.isfinite()
    gap=torch.where(valid&B.isfinite(),A-B,0.)
    obs=int(valid.sum());bad=int((gap>5).sum())
    percam=[int(x.sum()) for x in (gap>5).view(3,-1)]
    return dict(scan=n,arm=k,scale=scale,du=du,dv=dv,points=len(z),valid=obs,hit=int(B.isfinite().sum()),
         new=int((~valid&B.isfinite()).sum()),over025=int((gap>.25).sum()),over5=bad,over20=int((gap>20).sum()),
         over50=int((gap>50).sum()),rate=bad/obs,maximum=float(gap.max()),positive=float(gap.clamp(min=0,max=200).sum())/len(z),
         c22=percam[0],c25=percam[1],c28=percam[2])
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);t=time.monotonic();r=folder('R18');d=r/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    m,tag,h=get(n,src);X,F=full(n);assert tag['inputs']==parent(n)[0]
    jobs=[]
    for scale,du,dv,R,Z in stress_rays(n):
        jobs.append((scale,du,dv,R,Z))
        print('PARENT',n,scale,du,dv,len(Z),round(time.monotonic()-t,1),flush=True)
    rows=[];files={};names={k:tag['final'][k] for k in KEYS}
    for k in KEYS:
        take=m[names[k]]
        if take.any():
            S=geometry(*compact(X,F[take]))
        for scale,du,dv,R,Z in jobs:
            if take.any():
                q=io.cast(S,R,2)[0];B=np.where(np.isfinite(q),q*1000.,np.inf)
            else:B=np.full(len(Z),np.inf)
            rec=counts(n,k,scale,du,dv,Z,B);rows.append(rec)
            table(d/'phase.csv',rows)
            print('STRESS',n,k,scale,du,dv,rec['over5'],rec['over20'],round(time.monotonic()-t,1),flush=True)
        if take.any():del S
    files['phase.csv']=io.sha(d/'phase.csv')
    io.put(d/'sealed.json',dict(scan=n,source=h,arms=names,files=files,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='18B3');p.add_argument('--out',default='18B5')
    p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)
