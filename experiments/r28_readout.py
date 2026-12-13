"""28D3-4. Test the locked physical photo choices, then apply fixed-camera counterfactuals.
No label or scanner access. The location selected for an option never depends on the photo score.
"""
from .r28_occvis import *
from .r27_profile import OFF,CH,score_case,decode,summarize,move27,replace,CASES
from .r25_dense import alternatives,stimulus
from .r25_tracks import picture

def controlled28(G,B,gen,pair,j,n):
    alt=alternatives(B,gen)
    alt.update(minus17=move27(B,gen,-17.),plus17=move27(B,gen,17.))
    Y=B[0];col=(.5+.28*torch.cos(Y[:,[2,0,1]]*320+Y[:,[1,2,0]]*155)).clamp(0.,1.)
    alt['novel']=replace(B,col)
    out=[]
    for side,(K,E) in enumerate(pair):
        cam=calibration(K,E,256,256);base=render0(cam,G);A={'empty':picture(base)}
        for k,val in alt.items():
            t=render0(cam,fuse([G,val]));A[k]=picture(t)
            if k=='add':M=delta(base,t)[0].cpu().numpy()
        D={k:stimulus(A,k,side==0,25*10**6+n*10000+j*100+side) for k in CASES if k not in ('paint','tint')}
        u=cv2.dilate(M.astype('u1'),np.ones((5,5),'u1'))>0
        tint=A['empty'].copy();tint[u]=np.clip(tint[u].astype(float)*.92+np.array([27.,3.,-11.]),0.,255.)
        D['tint']=tint
        if not side:mask=M;patch=A['add'][mask]
        deco=A['empty'].copy();deco[mask]=patch;D['paint']=deco
        out.append(D)
    return {key:[q[key] for q in out] for key in CASES}

def depth_bank(n,j,G,B,X,frames,Z,d,files):
    # All cameras, including those not selected, frozen before any evaluation.
    dd=[]
    for i in range(8):
        K,E=Z['K'][i],Z['E'][i,0];view=int(frames[i]['view'])
        k,e=lens(n,view,1.,256)
        np.testing.assert_allclose(K,k);np.testing.assert_allclose(E,e)
        cam=calibration(K,E,256,256)
        a,b=[render0(cam,g) for g in [G,fuse([G,B])]]
        M,rgb,valid=delta(a,b)
        z0=torch.where(valid,a['depth'],0.)*1000.;z1=torch.where(b['alpha']>=.5,b['depth'],0.)*1000.
        dd.append((view,z0.cpu().numpy(),z1.cpu().numpy(),M.cpu().numpy(),rgb.cpu().numpy()))
    f='pred%d.npz'%j
    io.npz_atomic(d/f,**{key:np.stack(val) for key,val in zip(['view','before','after','mask','rgb'],zip(*dd))})
    files[f]=io.sha(d/f)

def verify_d2(n,src):
    d,u,h=b28(n,src)
    frames,poses,Z,hh=readocc(n,u['src'])
    assert u['input']==hh
    choices=[r for r in rows(verified28(n,src,'priority.csv')) if r['entry']=='extra'] if u['selected'] else []
    assert len(choices)==3*u['tasks'] and all(int(r['passpair'])==1 for r in choices)
    return frames,Z,choices,h

@torch.no_grad()
def readout(n,out,src,mode):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out28(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n)
    frames,Z,L,h=verify_d2(n,src);tasks=tasks_d(n);files={};A=[];C=[];U=[]
    photos=[extra27(n,int(r['view'])) for r in frames[:8]]
    assert all(fingerprint(pic)==r['digest'] for pic,r in zip(photos,frames))
    for j,B,X,r in tasks:
        assert digest(fuse([G,B]))==r['action']
        gen=Q[int(r['cam'])][-1]
        if mode=='photo':depth_bank(n,j,G,B,X,frames,Z,d,files)
        for y in [a for a in L if int(a['task'])==j]:
            label=y['kind'];m=list(names_d(1)).index(label)
            li=[int(y[t]) for t in ('i','k')]
            v1,v2=[int(frames[i]['view']) for i in li]
            v=dict(scan=n,task=j,kind=label,i=li[0],k=li[1],v1=v1,v2=v2)
            pair=[(Z['K'][i],Z['E'][i,m]) for i in li]
            true=[(Z['K'][i],Z['E'][i,0]) for i in li]
            for side,((K,E),(_,exact)) in enumerate(zip(pair,true)):
                a,z=project(K,E,X);b,dref=project(K,exact,X)
                err=np.linalg.norm(a-b,axis=1)
                U.append(dict(**v,side=side,p50=float(np.median(err)),p90=float(np.quantile(err,.9)),mean=float(err.mean())))
            samples={'photo':[photos[i] for i in li]} if mode=='photo' else controlled28(G,B,gen,true,j,n)
            data={};sub=[]
            for key,imgs in samples.items():
                pred=score_case(G,B,X,gen,pair,imgs)
                assert pred is not None and pred[2]['geometry']==1
                data[key]=pred[0];data[key+'_count']=pred[1]
                sha=hashlib.sha256(np.stack(imgs).tobytes()).hexdigest()
                for a in decode(pred):sub.append(dict(**v,case=key,hash=sha,**a))
                if len(sub)%25==0:io.put(d/'progress.json',dict(**v,last=key,seconds=time.monotonic()-t))
            A+=sub
            if mode=='control':C.extend([dict(**v,**i) for i in summarize(sub)])
            f=f'curves{j}_{label}.npz';io.npz_atomic(d/f,off=OFF,methods=np.array(CH),**data);files[f]=io.sha(d/f)
            for title,rec in [('profile',A),('projection',U),('rules',C)]:
                if rec:table(d/(title+'.csv'),rec)
            io.put(d/'progress.json',dict(**v,count=len(A),files=files,seconds=time.monotonic()-t))
            print('PROFILE',n,j,label,len(A),len(C),round(time.monotonic()-t,2),flush=True)
    assert len(A)==len(tasks)*3*len(CH)*(1 if mode=='photo' else len(CASES))
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,mode=mode,files=files,src=src,input=h,parent=b25(n,'25A2')[2],code=io.sha(Path(__file__)),
          tasks=len(tasks),rows=len(A),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,mode,len(A),len(C),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    p.add_argument('--out',required=True);p.add_argument('--src',default='28D2');p.add_argument('--mode',choices=['photo','control'],required=True)
    a=p.parse_args()
    for n in a.scan:readout(n,a.out,a.src,a.mode)

