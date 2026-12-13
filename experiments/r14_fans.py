"""R14B2. Inverse field prioritization on straight and expanding strips with real open roots.
Scores from nearest-depth samples are proposals only. Do not infer full visibility.
"""
import time,argparse,itertools
from pathlib import Path
import torch
import numpy as np
from . import r12_seams as seam
from .r14_field import io,v,folder,IDS,NS,inputs,to,projection,loadcache,table
W=(4,8,12,16)
LENGTH=(20,32,48,64)
BENDS=(-24,-12,-6,0,6,12,24)
SHIFT=(-16,-8,0,8,16)
COLS=['inframe','boxed','hidden_M','hidden_G','both','all3','mesh_support','potential','inside3','coherent','coherent3','weighted','route_vote','pair_vote','min_clearance','joint_cells']
def catalog(n):
    views,obs,box,V,origin=inputs(n)
    ref=seam.prior10(n,'10B',['direct','flat_short']);ref['flat']=ref['flat_short']
    m,S=seam.tri(ref['flat'])
    lab=seam.end_table(n,ref,m,V)
    X=np.asarray(m.vertices)
    roots=[];keys=[]
    for w in W:
        for k in seam.chunks(lab,w):
            if not lab['root'][k].all():continue
            z=seam.item(lab,k,0,X,V)
            if z is None:continue
            keys.append(dict(index=len(keys),camera=z['c'],direction=z['i'],first=int(k[0]),end=int(k[-1]),w=w,
                mean=z['E'].mean((0,1)),root_ids=z['ids'],k=k))
            roots.append(z)
    return roots,keys,box,V,origin,ref['flat']
def geometry(z,V,L,width,shear,bend):
    c=z['c'];dx=seam.DIRECTIONS[z['i']];w=len(z['k']);s=np.array([abs(dx[1]),abs(dx[0])])
    t=np.linspace(0.,1.,L+1)[None,:]
    across=np.arange(w+1)[:,None]/w-.5
    uv=z['line'][:,None,:]+(4+L*t)[...,None]*dx+((shear+across*(width-w))*t)[...,None]*s
    depth=z['z'][:,None]+.001*bend*t*t
    E=seam.back(V[c],uv,depth);B=seam.back(V[c],uv,depth+.020)
    np.testing.assert_allclose(E[:,0],z['E'][:,0],rtol=0,atol=3.e-7)
    E[:,0]=z['E'][:,0]
    return dict(z,E=E,B=B,faces=seam.topology(w,L,z['i']),uv=uv)
def fieldcache(n,c):
    d=folder('R14')/'14B1'/f'scan{n}';p=io.read(d/'sealed.json')
    f=d/f'cam{c}';s=io.read(io.verified(f/'verified.json',p['files'][str(c)]))
    with np.load(io.verified(f/'field.npz',s['field'])) as z:
        raw=z['records'];planes=z['depth'];names=z['paths'].tolist()
    A=torch.zeros((len(planes)*65536,4),device='cuda',dtype=torch.int32)
    A[:,3]=-1
    A[torch.as_tensor(raw[:,0].copy(),device='cuda',dtype=torch.long)]=torch.as_tensor(raw[:,[1,2,4,5]].copy(),device='cuda',dtype=torch.int32)
    return A,float(planes[0]),names
def calculate(C,f,base,box,V,c,seed,L,cases):
    device='cuda'
    u0,z0,dirs=seed
    mat=to(V[c]['K']);E=to(V[c]['w2c'])
    w=z0.shape[1]-1
    rr=cases[:,0].long()
    width,skew,bend=cases[:,1:].unbind(1)
    step=(torch.arange(L,device=device)+.5)/L
    a=(torch.arange(w,device=device)+.5)/w-.5
    frac=step[None,None,:];along=a[None,:,None]
    d=dirs[rr];side=d.flip(1).abs()
    denom=(width-w)[:,None,None]
    center=(u0[rr,:-1]+u0[rr,1:])*.5
    uv=center[:,:,None,:]+(4+frac*L)[...,None]*d[:,None,None,:]+((skew[:,None,None]+along*denom)*frac)[...,None]*side[:,None,None,:]
    depth=(z0[rr,:-1]+z0[rr,1:])[:,:,None]*.5+.001*bend[:,None,None]*frac.square()
    edge=u0[rr][:,[0,-1]]+(4+L)*d[:,None,:]+(skew[:,None]+to([-.5,.5])*(width-w)[:,None])[...,None]*side[:,None,:]
    frame=((edge>=0)&(edge<=511)).all(2).all(1)
    uv=uv.reshape(-1,2);v0=torch.cat((uv,torch.ones_like(uv[:,:1])),1)@torch.linalg.inv(mat).T
    x=depth.reshape(-1,1)*v0
    X=(torch.stack([x,x+.020*v0])-E[:3,3])@E[:3,:3]
    inside=((X>=box[0])&(X<=box[1])).all(-1).all(0)
    size=len(rr);rows=lambda t:t.reshape(size,-1)
    mesh=[];glob=[];live=[];index=torch.zeros(1,dtype=torch.long,device=device)
    for j,H in C.items():
        p,z,on,m,g=projection(H,X,index)
        if j==c:
            idx=p[0,0].round().long().clamp(0,255)
            level=((z[0,0]-base)/.002).round().long()
            look=level*65536+idx[:,1]*256+idx[:,0]
            valid=(look>=0)&(look<len(f))&on[0,0]
            query=f[look.clamp(0,len(f)-1)]
        live.append(on[0].all(0))
        mesh.append(torch.where(on[0],torch.where(torch.isfinite(m[0]),z[0]-m[0],-1.),1.).amin(0))
        glob.append(torch.where(on[0],torch.where(torch.isfinite(g[0]),z[0]-g[0],-1.),1.).amin(0))
    M=torch.stack(mesh).amin(0);G=torch.stack(glob).amin(0)
    hiddenM=M>.005;hiddenG=G>.005;cross=torch.stack(live).all(0)
    wt=((w+denom*frac)/w*.25).expand(size,w,L).reshape(-1)
    useful=(query[:,3]>=0)&(query[:,2]>=1000)&(query[:,0]>0)&valid&inside&hiddenM&hiddenG
    strict=useful&cross&(query[:,1]>0)
    lab=rows(query[:,3]).long().clamp(min=0)
    mass=rows(wt*useful)
    votes=torch.zeros((size,26*105),device=device)
    votes.scatter_add_(1,lab,mass)
    pv,idx=votes.max(1)
    votes.zero_().scatter_add_(1,lab,rows(wt*strict))
    strict_max=votes.max(1).values
    votes2=torch.zeros((size,26),device=device)
    votes2.scatter_add_(1,lab//105,mass)
    common=hiddenM&hiddenG
    avg=lambda x:rows(x).float().mean(-1)
    data=[frame.float(),avg(inside),avg(hiddenM),avg(hiddenG),avg(common),avg(cross),
          rows(wt*valid*inside*hiddenM*(query[:,2]>0)).sum(-1),mass.sum(-1),rows(wt*strict).sum(-1),pv,strict_max,
          rows(wt*useful*(query[:,2].float()/1000.).clamp_max(4)).sum(-1),votes2.max(1).values,
          torch.where(pv>0,idx,-1).float(),rows(torch.minimum(M,G)).amin(1),rows(useful).sum(1).float()]
    return torch.stack(data,1).cpu().numpy()
@torch.no_grad()
def run(n):
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2);t=time.monotonic()
    d=folder('R14')/'14B2'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    C,source=loadcache(n);Z,R,box,V,orig,mesh=catalog(n)
    v.write(d/'roots.json',R);files={'roots.json':io.sha(d/'roots.json')};summary=[]
    print('ROOTS',n,len(R),flush=True)
    for c in IDS:
        F,base,names=fieldcache(n,c)
        assert names==C[c]['names']
        for w in W:
            indices=[i for i,r in enumerate(R) if r['camera']==c and r['w']==w]
            if not indices:continue
            seed=(to(np.stack([Z[i]['line'] for i in indices])),to(np.stack([Z[i]['z'] for i in indices])),to(np.stack([seam.DIRECTIONS[Z[i]['i']] for i in indices])))
            cases=np.array(list(itertools.product(range(len(indices)),[w,20,32,48],SHIFT,BENDS)),np.int32)
            for L in LENGTH:
                fn=f'v{c}-w{w}-l{L}.npz'
                block=max(96,min(2048,245760//(w*L)))
                data=np.vstack([calculate(C,F,base,to(box),V,c,seed,L,to(cases[j:j+block])) for j in range(0,len(cases),block)])
                reg=cases.copy();reg[:,0]=np.array(indices)[reg[:,0]]
                assert np.isfinite(data).all() and len(data)==len(cases)
                io.npz_atomic(d/fn,case=reg,metrics=data,columns=np.array(COLS))
                files[fn]=io.sha(d/fn)
                ok=(data[:,0]==1)&(data[:,1]==1);both=ok&(data[:,4]==1)
                s=dict(scan=n,c=c,w=w,L=L,roots=len(indices),trials=len(reg),box=int(ok.sum()),hidden=int(both.sum()),
                     opportunity=int((both&(data[:,7]>0)).sum()),area=int((both&(data[:,7]>=64)).sum()),route64=int((both&(data[:,12]>=64)).sum()),
                     best=float(data[both,7].max(initial=0)),joint=float(data[both,9].max(initial=0)))
                summary.append(s)
            print('SWEPT',n,c,w,len(indices),sum(a['trials'] for a in summary),sum(a['area'] for a in summary),round(time.monotonic()-t,1),flush=True)
    table(d/'summary.csv',summary);files['summary.csv']=io.sha(d/'summary.csv')
    v.write(d/'sealed.json',dict(scan=n,files=files,cache=source,field=io.sha(folder('R14')/'14B1'/f'scan{n}'/'sealed.json'),
         parent=mesh,origin=orig,code=io.sha(Path(__file__)),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(R),sum(a['trials'] for a in summary),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    for n in p.parse_args().scan:run(n)
