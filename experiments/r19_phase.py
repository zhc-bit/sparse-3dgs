"""19A: identical additions, two final parents, multiple sampling phases. Input only."""
import argparse,time,os
from pathlib import Path
import numpy as np
import torch
from .r18_guard import get,full,geometry,compact,io,to,tri,folder,NS,table,camera_specs,loadlib,SOURCES,o
from .r17_export import base,original
from .r7_mesh import scoped
KEYS='quad combined checked allthree stable'.split()
SHIFTS=[(0.,0.),(.5,0.),(0.,.5),(.5,.5)]
SCALES=['work','native']
PARENTS=['pair','flat']
FIELDS=['hit','new','front','close','over5','over20','back','farback','q025']
def parents(n):
    p=folder('R18')/'6F18C2/frozen.json'
    b=io.read(p)[f'scan{n}']
    assert b['x_pair_mix']==base(n)['x_pair_mix']
    pair={k:b[z] for k,z in zip(PARENTS,['x_pair_mix','flat'])}
    for item in pair.values():io.verified(scoped(item['path']),item['sha'])
    return pair
def prepare(n):
    m,tag,h=get(n,'18B3')
    z={k:m[tag['final'][k]] for k in KEYS}
    u=np.logical_or.reduce(list(z.values()));idx=np.flatnonzero(u)
    assert tag['inputs']==parents(n)['pair']
    X,F=full(n);x,f=compact(X,F[u])
    assert np.array_equal(X[F[idx[::127]]],x[f[::127]])
    fs=np.concatenate([np.full(len(loadlib(n,s,'features')[1]),j,dtype='uint8') for j,s in enumerate(SOURCES)])
    M=to(x)[to(f).long()].double()
    area=(torch.linalg.norm(torch.linalg.cross(M[:,1]-M[:,0],M[:,2]-M[:,0]),dim=1)*.5e6).cpu().numpy()
    assert len(fs)==len(u) and np.all(area>0)
    return dict(X=x,F=f,area=area,lib=fs[u],index=idx,**{k:v[u] for k,v in z.items()}),h
def grid(scale,du,dv):
    h,w=(512,684) if scale=='work' else (1200,1600)
    y,x=np.indices((h-int(dv>0),w-int(du>0)))
    return np.stack([x.flatten()+du,y.flatten()+dv],1)
def cast(S,R):
    z=io.cast(S,R,2)[0]
    return np.where(np.isfinite(z),z*1000.,np.inf)
def cameras(n,scale):
    return [cam for g,k,cam,z in camera_specs(n) if g==scale]
def collisions(S,R,src,C):
    hits=S.list_intersections(o.core.Tensor(R),nthreads=2)
    f=to(hits['primitive_ids'].numpy().astype('i8'))
    j=to(hits['ray_ids'].numpy().astype('i8'))
    val=to(hits['t_hit'].numpy()).double()*1000.
    assert torch.isfinite(val).all() and (val>0).all()
    u=torch.full((len(R),),torch.inf,dtype=torch.float64,device='cuda')
    u.scatter_reduce_(0,j,val,reduce='amin')
    q=u[::509].cpu().numpy()
    ref=cast(S,R[::509])
    ok=np.isfinite(q)&np.isfinite(ref)
    error=int((np.isfinite(q)!=np.isfinite(ref)).sum()+(abs(q[ok]-ref[ok])>.1).sum())
    verify={}
    for parent,S0 in src.items():
        a=to(cast(S0,R))
        gap=a[j]-val;seen=gap.isfinite()
        vals=[torch.ones_like(seen),~seen,seen&(gap>0),seen&(gap.abs()<=5.),seen&(gap>5.),seen&(gap>20.),
              gap< -5.,gap< -20.,seen&(gap>.25)]
        for i,x in enumerate(vals):C[parent][i].scatter_add_(0,f,x.int())
        test=a.isfinite()
        verify[parent]=[int(test.sum()),int((test&(u+5.<a)).sum()),int((~test&u.isfinite()).sum())]
    return [len(R),len(j),len(ref),error],verify
def save19(d,f,files,**kw):
    io.npz_atomic(d/f,**kw);files[f]=io.sha(d/f)
    io.put(d/'progress.json',files)
@torch.no_grad()
def run(n,out):
    torch.set_num_threads(2);t=time.monotonic();d=folder('R19')/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    pool,h=prepare(n);files={};save19(d,'pool.npz',files,**pool)
    par=parents(n);src={k:tri(b)[1] for k,b in par.items()}
    S=geometry(pool['X'],pool['F']);nf=len(pool['F'])
    rows=[];audit=[];cumulative={};area=to(pool['area']);tags={k:to(pool[k]) for k in KEYS}
    print('POOL',n,nf,round(float(area.sum()),1),round(time.monotonic()-t,2),flush=True)
    for j,(du,dv) in enumerate(SHIFTS):
        for scale in SCALES:
            uv=grid(scale,du,dv)
            C={k:torch.zeros((len(FIELDS),nf),device='cuda',dtype=torch.int32) for k in PARENTS}
            for i,cam in enumerate(cameras(n,scale)):
                tally=np.zeros(4,'i8');info={k:np.zeros(3,'i8') for k in PARENTS}
                for first in range(0,len(uv),240000):
                    R=io.raw_rays(cam,uv[first:first+240000])
                    v,w=collisions(S,R,src,C);tally+=v
                    for k,q in w.items():info[k]+=q
                for k,q in info.items():
                    audit.append(dict(scan=n,phase_id=j,du=du,dv=dv,scale=scale,camera=i,parent=k,pixels=tally[0],
                         hits=tally[1],sample=tally[2],error=tally[3],valid=q[0],bad5=q[1],new=q[2]))
                table(d/'trace.csv',audit)
                print('SAMPLE',n,j,scale,i,*tally,round(time.monotonic()-t,2),flush=True)
            for k,v in C.items():
                assert torch.all(v[0]==v[1]+v[3]+v[4]+v[6])
                if k not in cumulative:cumulative[k]=torch.zeros(nf,dtype=torch.bool,device='cuda')
                cumulative[k]|=v[4]>0
                for key,mask in tags.items():
                    danger=mask&(v[4]>0);res=mask&~cumulative[k]
                    rows.append(dict(scan=n,phase_id=j,du=du,dv=dv,scale=scale,parent=k,arm=key,init=int(mask.sum()),
                        init_area=float(area[mask].sum()),touched=int((mask&(v[0]>0)).sum()),bad=int(danger.sum()),
                        area=float(area[danger].sum()),active=int(res.sum()),active_area=float(area[res].sum()),
                        unhit=int((mask&(v[0]==0)).sum()),help=int((mask&(v[1]>0)).sum()),mixed=int((danger&(v[1]>0)).sum())))
            save19(d,f'{scale}_{j}.npz',files,**{k:v.cpu().numpy() for k,v in C.items()})
            table(d/'faces.csv',rows)
    for k in ('trace.csv','faces.csv'):files[k]=io.sha(d/k)
    io.put(d/'sealed.json',dict(scan=n,source=h,fields=FIELDS,parents=par,shifts=SHIFTS,files=files,code=io.sha(Path(__file__)),
       seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),n=nf))
    print('DONE',n,len(rows),len(audit),round(time.monotonic()-t,2),flush=True)
def read19(n,stage='19A'):
    d=folder('R19')/stage/f'scan{n}';a=io.read(d/'sealed.json')
    assert a['parents']==parents(n) and a['fields']==FIELDS and a['scan']==n
    def get19(f):
        with np.load(io.verified(d/f,a['files'][f])) as v:return {k:v[k] for k in v.files}
    return get19('pool.npz'),a,io.sha(d/'sealed.json'),get19
def controls(n,stage='19A'):
    v,a,h,get19=read19(n,stage)
    first={k:np.zeros((len(FIELDS),a['n']),dtype='i8') for k in PARENTS}
    second={k:np.zeros_like(w) for k,w in first.items()}
    for j in range(len(SHIFTS)):
        for scale in SCALES:
            file=get19(f'{scale}_{j}.npz')
            for k in PARENTS:
                second[k]+=file[k]
                if j==0:first[k]+=file[k]
    return v,a,h,first,second
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19A');p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.out)
