"""28D2. All within-clip opportunities for disocclusion, with complete denominators."""
from .r28_occpose import *
from collections import defaultdict

def frame28d(K,E,cam,ref,full,blocked,X,fit):
    t=render0(cam,full)
    M,rgb,_=delta(ref,t)
    m=M.cpu().numpy().astype(bool);z=t['depth'].cpu().numpy()
    n=int(m.sum())
    w=2.*float(cv2.distanceTransform(np.pad(m.astype('u1'),1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE).max())-1. if n else 0.
    miss=int(((m|(roi(K,E,X)>0))&~blocked).sum())
    x=dict(M=m,z=z,E=E,K=K,N=n,event=0,score=0.)
    return x,dict(count=n,width=w,miss=miss,covered=int(not fit or miss==0),vis=check_vis(m),
                  color=int((M&(rgb>5.)).sum()))

def readocc(n,src):
    d,u,h=b28(n,src)
    assert b25(n,'25A2')[2]==u['parent']
    frames=rows(verified28(n,src,'frames.csv'));poses=rows(verified28(n,src,'pose.csv'))
    z=np.load(verified28(n,src,'camera.npz'))
    assert len(frames)==248 and len(poses)==496 and z['E'].shape==(248,3,4,4)
    return frames,poses,{k:z[k] for k in z},h

def names_d(v):return (('exact' if int(v)>=0 else 'command'),'src1','pooled')

@torch.no_grad()
def reveal(n,src,out):
    precision();cv2.setNumThreads(1);torch.set_num_threads(2)
    d=out28(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n)
    frames,poses,Z,h=readocc(n,src)
    tasks=tasks_d(n)
    items={j:(X,fuse([G,B])) for j,B,X,_ in tasks}
    F=[];P=[];case=defaultdict(list);top=[]
    for r in frames:case[r['entry'],int(r['seed']),r['mode']].append(int(r['ix']))
    assert len(case)==16
    for ci,(casekey,I) in enumerate(case.items()):
        entry,seed,action=casekey
        header=dict(scan=n,entry=entry,seed=seed,mode=action)
        assert len(I)==(8 if entry=='extra' else 16)
        if not items:break
        for m,label in enumerate(names_d(frames[I[0]]['view'])):
            bank={}
            for i in I:
                r=frames[i]
                K=Z['K'][i];E=Z['E'][i,m];valid=bool(np.isfinite(E).all())
                err=0.
                if m:
                    rec=poses[i*2+m-1];assert rec['fit']==label and int(rec['ix'])==i and valid==int(rec['admit'])
                    err=float(rec['err'])
                if valid:
                    cam=calibration(K,E,256,256);ref=render0(cam,G)
                for j,(X,full) in items.items():
                    if valid:
                        a,stats=frame28d(K,E,cam,ref,full,Z['blocked'][i],X,m)
                    else:
                        a=None;stats=dict(count=-1,width=-1.,miss=-1,covered=0,vis=0,color=-1)
                    u=dict(**header,kind=label,task=j,ix=i,frame=int(r['frame']),view=int(r['view']),pose=int(valid),err=err,**stats)
                    F.append(u);bank[j,i]=(u,a)
            for j,(X,full) in items.items():
                cand=[]
                for i,k in combinations(I,2):
                    l,a=bank[j,i];r,b=bank[j,k]
                    ok=l['pose']*r['pose'];covered=l['covered']*r['covered']
                    threshold=max(1.,2.*np.hypot(l['err'],r['err'])) if ok else -1.
                    u=dict(**header,kind=label,task=j,i=i,k=k,pose=ok,protected=covered,
                       px=threshold,first=l['count'],second=r['count'],visible=0,shared=0,moving=0,distinguish=0,area=0.,geometry=0)
                    if ok and l['vis'] and r['vis']:
                        res=hidden_gate(a,b,X,threshold)
                        for key in ['visible','shared','moving','distinguish','area','geometry']:u[key]=res[key]
                    u['passpair']=covered*u['geometry']
                    P.append(u)
                    if u['passpair']:cand.append(u)
                if cand:top.append(max(cand,key=lambda r:(r['area'],r['distinguish'],min(r['first'],r['second']),-r['i'],-r['k'])))
        table(d/'frames.csv',F)
        table(d/'pairs.csv',P)
        if top:table(d/'priority.csv',top)
        io.put(d/'progress.json',dict(scan=n,last=ci,frames=len(F),pairs=len(P),selected=len(top),seconds=time.monotonic()-t))
        print('REVEAL',n,entry,seed,action,len(F),len(P),len(top),round(time.monotonic()-t,2),flush=True)
    assert len(F)==248*3*len(items) and len(P)==(28+15*120)*3*len(items)
    files={p.name:io.sha(p) for p in d.glob('*.csv')}
    io.put(d/'sealed.json',dict(scan=n,src=src,files=files,input=h,parent=b25(n,'25A2')[2],code=io.sha(Path(__file__)),
         tasks=len(items),frames=len(F),pairs=len(P),selected=len(top),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(F),len(P),len(top),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    p.add_argument('--out',required=True);p.add_argument('--src',default='28D1');a=p.parse_args()
    for n in a.scan:reveal(n,a.src,a.out)

