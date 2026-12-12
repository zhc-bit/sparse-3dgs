"""12C1. Shorten common terminal depth to four pixels. Register unresolved continuations on actual open end segments, input only.
Exact attachment is to the frozen 10B flat predictions. Its older D root is audited
separately. Nothing is asserted to be hidden in the real scene from this screening.
"""
import time,argparse,collections
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from . import real_anchor_surface as io
from .r7_mesh import NS,IDS,folder,grid_mesh,reproject,scoped
from .r8_recheck import tri
from .r10_ring import prior10
from .r9_direct import readmap
from . import r6_candidate_volume as policy
DIRECTIONS=np.array([(1,0),(-1,0),(0,1),(0,-1)],dtype=int)
SIZES=((16,32),(20,20),(12,24),(24,16),(32,12),(40,12),(48,8),(56,8),(64,8))
def inputs(n):
    _,_,views,obs,digest,seal=policy.local.load_frozen(folder('R3'),folder('R4')/'metrics/anchor-intervals',n,policy.census.ROOT)
    anchors=np.concatenate([v['anchor_xyz_world_m'][v['status']==0] for v in obs.values()])
    box=np.quantile(anchors,[.01,.99],axis=0)
    data={c:readmap(n,c) for c in IDS}
    for j,v in data.items():
        np.testing.assert_allclose(v['w2c'],views[j]['w2c'],atol=1.e-6)
    return views,obs,box,data,dict(frames=digest,intervals=seal)
def back(c,uv,z):
    rays=np.concatenate((uv,np.ones_like(uv[...,:1])),axis=-1)@np.linalg.inv(c['K'].astype(float)).T
    E=c['w2c'].astype(float)
    return (rays*z[...,None]-E[:3,3])@E[:3,:3]
def end_table(n,ref,m,V):
    # Face order survives boolean selection and vertex compaction in r10_edge.
    path=folder('R10')/'10B'/f'scan{n}'
    reg=io.read(path/'sealed.json')
    with np.load(io.verified(path/'tests.npz',reg['tests'])) as z:
        lab={k:z[k] for k in ('uv','view','direction','length')}
    X=np.asarray(m.vertices);F=np.asarray(m.triangles)
    off=ref['direct']['faces']
    with np.load(io.verified(path/'flat-index.npz',reg['indices']['flat'])) as z:
        take=z['flat_short'];ind=z['seed'][take];dep=z['level'][take]
    assert len(ind)==len(F)-off and len(X)==ref['flat']['vertices']
    nu=len(lab['uv'])
    eligible=np.bincount(ind,minlength=nu)==8
    term=np.flatnonzero(eligible[ind]&(dep==4))
    assert len(term)==2*eligible.sum() and (ind[term[::2]]==ind[term[1::2]]).all()
    # The two most advanced vertices of the terminal triangles define the actual seam.
    ids=np.full((nu,2),-1,dtype=int)
    root=np.zeros(nu,dtype=bool)
    start=0
    for j,c in enumerate(IDS):
        v=V[c];P,H=grid_mesh(v,v['direct'])
        np.testing.assert_allclose(P,X[start:start+len(P)],atol=1.e-7)
        start+=len(P)
        old,_,valid=reproject(v,P);assert valid.all()
        code=old[:,1]*512+old[:,0]
        # Count projected vertex pairs of D. A chart boundary has exactly one incident face.
        a=code[H];pairs=np.stack((a,np.roll(a,-1,axis=1)),axis=-1).reshape(-1,2)
        sides=np.minimum(pairs[:,0],pairs[:,1])*262144+np.maximum(pairs[:,0],pairs[:,1])
        sides.sort()
        k=np.flatnonzero((lab['view']==j)&eligible)
        if not len(k):continue
        edge=lab['uv'][k]
        query=edge[:,:,1]*512+edge[:,:,0];key=query.min(1)*262144+query.max(1)
        root[k]=np.searchsorted(sides,key,'right')-np.searchsorted(sides,key,'left')==1
        pos=term[::2][lab['view'][ind[term[::2]]]==j]
        order=ind[pos]
        faces=F[off+pos[:,None]+[0,1]].reshape(-1,6)
        uv,_,valid=reproject(v,X[faces.ravel()]);assert valid.all()
        uv=uv.reshape(-1,6,2)
        want=lab['uv'][order]+DIRECTIONS[lab['direction'][order],None,:]*4
        for s in (0,1):
            match=(uv==want[:,s:s+1]).all(-1);assert match.any(1).all()
            ids[order,s]=faces[np.arange(len(order)),match.argmax(1)]
        # Actual terminal face on this open edge has one incident triangle.
        for a0,a1 in [(0,1)]:
            hit0=(faces.reshape(-1,2,3)==ids[order,a0,None,None]).any(2)
            hit1=(faces.reshape(-1,2,3)==ids[order,a1,None,None]).any(2)
            assert ((hit0&hit1).sum(1)==1).all()
    assert start==ref['direct']['vertices']
    assert (ids[eligible]>=ref['direct']['vertices']).all()
    lab.update(root=root,ids=ids,eligible=eligible)
    return lab

def chunks(records,w):
    direct=records['direction'];view=records['view']
    uv=records['uv'][:,0];axis=(direct>=2).astype(int)
    i=np.arange(len(uv));along=uv[i,axis];side=uv[i,1-axis]
    code=((4*view+direct)*512+along)*1024+side
    q=i[records['eligible']];q=q[np.argsort(code[q])]
    pieces=np.split(q,np.flatnonzero(np.diff(code[q])!=1)+1)
    for p in pieces:
        if len(p)<w:continue
        for j in sorted(set([*range(0,len(p)-w+1,max(w//2,1)),len(p)-w])):
            yield p[j:j+w]

def topology(w,L,d):
    k=np.arange((w+1)*(L+1),dtype=np.int32).reshape(w+1,L+1)[:-1,:-1].ravel()
    f=np.stack((np.stack((k,k+1,k+L+1),-1),np.stack((k+1,k+L+2,k+L+1),-1)),1).reshape(-1,3)
    return f if d in (1,2) else f[:,[0,2,1]]
def item(lab,k,L,X,V):
    ids=lab['ids'][k]
    endpoints=X[ids]
    np.testing.assert_allclose(endpoints[1:,0],endpoints[:-1,1],rtol=0,atol=1.e-7)
    c=IDS[int(lab['view'][k[0]])];cam=V[c]
    i=int(lab['direction'][k[0]]);dn=DIRECTIONS[i]
    uv=lab['uv'][k]
    line=np.vstack([uv[:,0],uv[-1,1]])
    z=cam['direct'][line[:,1],line[:,0]]
    pos=line[:,None,:]+np.arange(4,5+L)[None,:,None]*dn
    if (pos<0).any() or (pos>=512).any():return None
    E=back(cam,pos,z[:,None]);B=back(cam,pos,z[:,None]+.020)
    assert np.max(abs(E[:-1,0]-endpoints[:,0]))<3.e-7
    assert np.max(abs(E[1:,0]-endpoints[:,1]))<3.e-7
    E[:-1,0]=endpoints[:,0];E[-1,0]=endpoints[-1,1]
    return dict(E=E,B=B,line=line,ids=ids,c=c,i=i,z=z,root=lab['root'][k].sum(),cv=(lab['length'][k]==12).sum(),k=k)
@torch.no_grad()
def screen(candidates,V,box):
    dev='cuda'
    def T(a):return torch.as_tensor(a,device=dev,dtype=torch.float64)
    # exclude the terminal attachment line for a conservative interior-only margin estimate
    xyz=T(np.stack([[a['E'][:,1:].reshape(-1,3),a['B'][:,1:].reshape(-1,3)] for a in candidates]))
    box=T(box)
    inside=((xyz>=box[0])&(xyz<=box[1])).all(-1).double().mean((1,2))
    near=[];gnear=[];allobs=[]
    for j,c in enumerate(IDS):
        v=V[c];p=T(v['w2c']);k=T(v['K']);z=T(v['direct']);g=T(v['g'])
        P=xyz@p[:3,:3].T+p[:3,3]
        h=P@k.T
        u,vv=(h[...,:2]/h[...,2:].clamp_min(.01)).round().long().unbind(-1)
        ok=(u>=0)&(u<512)&(vv>=0)&(vv<512)&(P[...,2]>.01)
        ii=u.clamp(0,511);jj=vv.clamp(0,511)
        d=z[jj,ii];q=g[jj,ii]
        near.append(torch.where(ok&(d>0),P[...,2]-d,torch.where(ok,-1.,1.)))
        gnear.append(torch.where(ok&(q>0),P[...,2]-q,torch.where(ok,-1.,1.)))
        allobs.append(ok)
    near=torch.stack(near).min(0).values
    gap=torch.stack(gnear).min(0).values
    seen=torch.stack(allobs).all(0)
    metrics=[inside,(near>.005).double().mean((1,2)),(gap>.005).double().mean((1,2)),
             (near>.02).double().mean((1,2)),seen.double().mean((1,2))]
    return torch.stack(metrics,1).cpu().numpy()
def record(n):
    t=time.monotonic();out=folder('R12')/'12C1'/f'scan{n}';out.mkdir(parents=True,exist_ok=True)
    if (out/'sealed.json').exists():raise FileExistsError(out)
    views,obs,box,V,source=inputs(n)
    ref=prior10(n,'10B',['direct','flat_short']);ref['flat']=ref['flat_short'];m,S=tri(ref['flat'])
    X=np.asarray(m.vertices);lab=end_table(n,ref,m,V)
    pts=np.concatenate([v['anchor_xyz_world_m'][v['status']==0] for v in obs.values()])
    tree=cKDTree(pts)
    aud=collections.Counter();rows=[];seeds=[]
    print('FIND',n,len(lab['uv']),lab['eligible'].sum(),lab['root'].sum(),flush=True)
    for w,L in SIZES:
        bloc=[]
        for k in chunks(lab,w):
            aud['listed']+=1
            a=item(lab,k,L,X,V)
            if a is None:aud['out_frame']+=1;continue
            bloc.append(a)
        for start in range(0,len(bloc),256):
            group=bloc[start:start+256]
            metrics=screen(group,V,box)
            for a,(boxed,occ,gocc,deep,all3) in zip(group,metrics):
                center=a['E'].mean((0,1))
                root=float(a['root']/w);dist=tree.query(a['E'][:,0])[0].min()
                bonus=1.*(occ>.99999)+.5*(gocc>.99999)+.5*(boxed>.99999)+.5*(root>.99999)
                score=3.*occ+gocc+boxed+root+.5*deep+.1*all3+.2*min(1.,.03/max(dist,.0001))+bonus
                row=dict(ix=len(rows),camera=a['c'],direction=a['i'],first=int(a['k'][0]),end=int(a['k'][-1]),
                    w=w,L=L,paired_forecast_score=score,root_fraction=root,cv_fraction=a['cv']/w,nearest_m=dist,
                    box_fraction=boxed,initial_hidden=occ,initial_g=gocc,deep=deep,all_three=all3,center=center)
                rows.append(row);seeds.append(a)
                aud['in_frame']+=1
                aud['root']+=int(root==1);aud['box']+=int(boxed==1);aud['occ']+=int(occ==1)
                aud['all']+=int(occ==1 and root==1 and boxed==1)
                aud['all_g']+=int(occ==1 and root==1 and boxed==1 and gocc==1)
    picked=[];saved={}
    for r in sorted(rows,key=lambda q:(-q['paired_forecast_score'],q['ix'])):
        if len(picked)>=8:break
        if any(np.linalg.norm(r['center']-q['center'])<.03 for q in picked):continue
        k=len(picked);a=seeds[r['ix']]
        used=set(a['ids'].ravel())
        if any(used.intersection(seeds[b['ix']]['ids'].ravel()) for b in picked):continue
        meshfile=out/f'slot{k}.npz';faces=topology(r['w'],r['L'],r['direction'])
        io.npz_atomic(meshfile,E=a['E'],B=a['B'],edges=a['ids'],faces=faces,line=a['line'],seeds=a['k'])
        saved[meshfile.name]=io.sha(meshfile)
        picked.append(r)
        print('PICK',n,k,r['camera'],r['w'],r['L'],*[round(float(r[key]),4) for key in
           ('root_fraction','box_fraction','initial_hidden','initial_g','nearest_m')],flush=True)
    policy.write(out/'census.json',rows)
    policy.write(out/'sealed.json',dict(scan=n,counts=dict(aud),picked=picked,files=saved,empty_slots=8-len(picked),
        raw_seeds=len(lab['uv']),terminal=int(lab['eligible'].sum()),root=int(lab['root'].sum()),parent=ref['flat'],
        evidence=source,code=io.sha(Path(__file__)),census=io.sha(out/'census.json'),peak=torch.cuda.max_memory_allocated(),
        device=torch.cuda.get_device_name(),seconds=time.monotonic()-t))
    print('CENSUS',n,dict(aud),len(picked),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    for n in p.parse_args().scan:record(n)

