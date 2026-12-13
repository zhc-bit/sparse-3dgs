"""30D4. Input-only effect of each hypothesis across a continuous source aperture.
The candidate bank is inherited. No evaluation camera parameters enter the aperture.
"""
from .r30_attach import *
from scipy.spatial.transform import Rotation,Slerp
from .r25_options import delta
def arc(w,m=8):
    for i,j in ((0,1),(1,2),(0,2)):
        a,b=[np.asarray(w['E'][v],float) for v in (i,j)]
        x,y=[np.asarray(w['K'][v],float) for v in (i,j)]
        c,d=[-t[:3,:3].T@t[:3,3] for t in (a,b)]
        r=Slerp([0.,1.],Rotation.from_matrix(np.stack([a[:3,:3],b[:3,:3]])))
        for h in range(1,m):
            u=h/m;A=np.eye(4);A[:3,:3]=r(u).as_matrix()
            A[:3,3]=-A[:3,:3]@((1.-u)*c+u*d)
            yield i,j,h,(1.-u)*x+u*y,A
def choices(n,ids,J,obs):
    out={'hold':[],'safe':ids,'admit':J}
    for i in ids:
        out['single'+str(i)]=[i];out['minus'+str(i)]=[k for k in ids if k!=i]
    k=len(J);target=sum(obs[z]['size'] for z in J)
    for label,key in [('mass','size'),('aperture','expose'),('foot','projected'),('fraction','rate')]:
        out[label]=sorted(ids,key=lambda x:(-obs[x][key],x))[:k]
    for ri in range(8):
        rng=np.random.default_rng(3012901+ri*31+n*100)
        cand=[]
        for b in range(512):
            cand.append(sorted(rng.choice(ids,k,replace=False).astype(int).tolist()) if k else [])
        out['rand'+str(ri)]=cand[0]
        out['size'+str(ri)]=min(cand,key=lambda a:abs(sum(obs[z]['size'] for z in a)-target))
    for k in out:out[k]=sorted(out[k])
    return out
@torch.no_grad()
def run(n,out):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out30(n,out);acts,store=program(n);raw,bases,proof=parents(n)
    base=bases['prior'];w=raw['30C2'][0];src=frame_sources(w,base)
    d1=b30(n,'30D1')[1]['states'];ids=sorted(acts['safe']);J=sorted(acts['admit'])
    poses=list(arc(w));P=[];obs={};diag=[];files={};rows=[];logs=[];data={};lookup={}
    save30(d,'cameras.npz',files,E=np.stack([x[4] for x in poses]),K=np.stack([x[3] for x in poses]))
    for i,j,h,K,E in poses:
        c=calibration(K,E,504,672);P.append((i,j,h,c,render0(c,base)))
    for b in ids:
        obj=store[b,'add'][0];G=fuse([base,obj]);s=len(obj[0]);new=0;vis=0
        for i,j,h,c,o in P:
            z=render0(c,G);m,rgb,v=delta(o,z);aa=render0(c,obj)['alpha']
            a=int(m.sum());f=int((aa>=.5).sum());new+=a;vis+=f
            diag.append(dict(scan=n,task=b,i=i,j=j,step=h,expose=a,fill=int((m&~v).sum()),
                move=int((m&v).sum()),rgb=float(rgb.sum()),projected=f))
        obs[b]=dict(scan=n,task=b,admitted=int(b in J),size=s,expose=new,projected=vis,rate=new/max(s,1))
        table(d/'views.csv',diag);table(d/'parts.csv',list(obs.values()))
        print('APERTURE',n,b,s,new,vis,flush=True)
    A=choices(n,ids,J,obs);known={}
    for k,a in A.items():
        key=tuple(a);info=dict(scan=n,arm=k,tasks=','.join(map(str,a)),steps=len(a))
        if key in known:
            tag=known[key];rec={**data[tag],**info}
        else:
            B,F,r=objects([(x,'add') for x in a],store)
            G,keep,h,ok=protect(base,src,B,info);logs.extend(h)
            assert ok or not len(keep)
            state=digest(G);tag=lookup.setdefault(state,k)
            if k==tag:
                tail=crop(G,slice(len(base[0]),None))
                save30(d,k+'.npz',files,**{p:z.cpu().numpy() for p,z in zip('XQSCA',tail)})
            rec=dict(**info,canonical=tag,count=len(keep),request=len(r),state=state,ok=ok)
            known[key]=k
        if k in ('safe','hold','admit'):assert rec['state']==d1['prior_'+k]['state']
        data[k]=rec;rows.append(rec)
        table(d/'arms.csv',rows);table(d/'guard.csv',logs)
        io.put(d/'progress.json',dict(last=k,files=files,seconds=time.monotonic()-t))
    files.update({p.name:io.sha(p) for p in d.glob('*.csv')})
    io.put(d/'sealed.json',dict(scan=n,files=files,proof=proof,source=b30(n,'30D1')[2],
        states=data,candidates=ids,eligible=J,unique=len(lookup),code=io.sha(Path(__file__)),
        seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(ids),len(J),len(A),len(lookup),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='30D4')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.out)