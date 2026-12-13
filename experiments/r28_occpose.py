"""28D1. Verify sealed hypotheses, source integrity, physical independence and pose outside their union."""
from .r28_vote import readfit28
from .r28_fit import *
from .r25_options import source_risk,good_source,frame_sources,delta,render0
from .r25_tracks import roi,project
from .r27_archived import task_list,check_vis,hidden_gate
from scipy.spatial import cKDTree
from itertools import combinations

def tasks_d(n):
    t=b25(n,'25A2')[1]
    return list(task_list(n,'25A2')) if 'tasks.csv' in t['files'] else []

def independ(n,w,G,tasks,d):
    parent=digest(G);assert parent==b25(n,'25A2')[1]['parent']
    C=frame_sources(w,G);items={};groups={};D=[];R=[];L=[]
    for j,B,X,r in tasks:
        full=fuse([G,B])
        assert parent==r['restore'] and digest(full)==r['action']
        with np.load(verified25(n,'25A2',r['source'])) as f:anchor=f['xyz']
        rows0=source_risk(n,j,C,full);R+=rows0
        assert good_source(rows0)
        items[j]=(X,anchor,r);groups[j]=j
    for j,k in combinations(items,2):
        x,p,_=items[j];y,q,_=items[k]
        a=cKDTree(y).query(x)[0]*1000;b=cKDTree(x).query(y)[0]*1000
        u=dict(scan=n,first=j,second=k,anchors=np.linalg.norm(p-q)*1000,minmm=a.min())
        for mm in (3,5,10):
            u['f'+str(mm)]=np.mean(a<=mm);u['r'+str(mm)]=np.mean(b<=mm)
        overlap=max(u['f5'],u['r5'])>=.5
        if overlap:
            newer,old=sorted([groups[j],groups[k]])
            groups={i:newer if z==old else z for i,z in groups.items()}
        D.append(dict(**u,same=int(overlap)))
    for j,(x,p,r) in items.items():
        L.append(dict(scan=n,task=j,parent=parent,group=groups[j],count=len(x),original=r['cam'],x=p[0],y=p[1],z=p[2],action=r['action']))
    for name,rr in [('distance',D),('origins',L),('source',R)]:
        if rr:table(d/(name+'.csv'),rr)
    print('INDEP',n,len(groups),len(set(groups.values())),min([u['anchors'] for u in D],default=-1),
          min([u['minmm'] for u in D],default=-1),max([u['dmax'] for u in R],default=-1),flush=True)
    return groups

def pre_pose(z,i,K,base):
    for key in ['central_rigid','pooled_rigid']:
        j=list(z['keys']).index(key)
        ok=z['admit'][i,j].astype(bool);p=z['P'][i,j,ok]
        if len(p):
            err=np.linalg.norm(p[:,None]-p[None],axis=(-2,-1)).sum(1)
            A=np.eye(4);A[:3]=np.linalg.solve(K,p[err.argmin()])
            return A,key
    return base.copy(),'default'

@torch.no_grad()
def loc28(n,out,net):
    precision();cv2.setNumThreads(1);torch.set_num_threads(2)
    d=out28(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n);bank=realbank(w,z0)
    tasks=tasks_d(n);groups=independ(n,w,G,tasks,d)
    X=np.concatenate([v[2] for v in tasks]+[np.empty((0,3))])
    source=np.load(verified28(n,'28A1','sources.npz'))['rgb']
    RH=[];K0=[];E0=[];M0=[];records=[]
    for mode,stage in [('real','28B3'),('video','28B4')]:
        F,z,src=readfit28(n,stage)
        for i,(entry,seed,action,f,v,it,pic,receipt) in enumerate(collection(n,source,mode)):
            if entry=='input':continue
            r=F[i];assert fingerprint(pic)==r['digest'] and int(r['view'])==v and int(r['idx'])==i
            K,base=lens(n,25,1.,256)
            if v>=0:K,official=lens(n,v,1.,256)
            else:official=base.copy();official[0,3]-=float(it)
            init,label=pre_pose(z,i,K,base)
            mask=cv2.dilate(roi(K,init,X),np.ones((55,55),'u1'))>0
            uv,V=matched(net,bank,K,init,pic,'plain',X,scale=2)
            cloud=points(bank,uv,V);mats=[official];ix=len(records)
            info=dict(**r,ix=ix,pre=label,excluded=int(mask.sum()))
            records.append(info)
            for k in ('src1','pooled'):
                A,u=solve27(K,cloud[k])
                mats.append(A if A is not None else np.full((4,4),np.nan))
                miss=int(((roi(K,A,X)>0)&~mask).sum()) if A is not None else -1
                RH.append(dict(**info,fit=k,miss=miss,**u))
            K0.append(K);E0.append(mats);M0.append(mask)
            if ix%16==7:
                table(d/'pose.csv',RH);table(d/'frames.csv',records)
                io.npz_atomic(d/'camera.npz',K=np.stack(K0),E=np.array(E0),blocked=np.stack(M0))
                io.put(d/'progress.json',dict(scan=n,count=ix+1,seconds=time.monotonic()-t))
                print('OCC',n,ix+1,sum(r0['admit'] for r0 in RH),round(time.monotonic()-t,2),flush=True)
    assert len(RH)==496 and len(records)==248 and len(groups)=={24:0,37:3,40:9,106:6}[n]
    files={p.name:io.sha(p) for p in [*d.glob('*.csv'),d/'camera.npz']}
    io.put(d/'sealed.json',dict(scan=n,files=files,parent=b25(n,'25A2')[2],inputs=[b28(n,s)[2] for s in ('28B3','28B4')],
          code=io.sha(Path(__file__)),model=SHA,frames=len(records),tasks=len(groups),groups=len(set(groups.values())),seconds=time.monotonic()-t))
    print('DONE',n,len(groups),len(records),sum(r['admit'] for r in RH),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    a=p.parse_args();net=getnet()
    for n in a.scan:loc28(n,a.out,net)

