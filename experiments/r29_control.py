"""29A3. Frozen, joint-scene counterfactuals with the other actions present.
Camera inputs are only the sealed command endpoints, not measured external images.
"""
from .r29_subsets import *
from .r28_readout import controlled28,score_case,decode,summarize,CASES,OFF,CH
import hashlib

def sets(n,stage='29A2'):
    q=b29(n,stage)[1];assert q['input']==b29(n,q['src'])[2]
    R=readrows(verified29(n,stage,'routes.csv'));assert len(R)==28
    V=readrows(verified29(n,stage,'witness.csv')) if q['rows'] else []
    J=readrows(verified29(n,stage,'choices.csv'))
    assert all([len(ids(r))==int(r['actions']) for r in R])
    lookup={(int(x['route']),int(x['task'])):x for x in V}
    assert len(lookup)==len(V)==sum(len(ids(r)) for r in R)
    return R,lookup,J

def leave_one(G,tasks,r,j):
    keep=ids(r)
    assert j in keep
    if len(keep)==1:return G
    return fuse([G]+[tasks[k][0] for k in keep if k!=j])
def identity29(G,tasks,r):
    keep=ids(r)
    full=fuse([G]+[tasks[k][0] for k in keep]) if keep else G
    assert digest(full)==r['composite']
    assert digest(crop(full,slice(0,len(G[0]))))==r['restore']
    return full
def curves29(n,i,j,r,less,B,X,gen,pair,samples,info,d,files):
    data={};sub=[]
    v=dict(scan=n,route=i,task=j,a=int(r['a']),b=int(r['b']),bg=digest(less),jointstate=r['composite'],
        strong=int(info['strong']),depth=int(info['depth']))
    for case,imgs in samples.items():
        pred=score_case(less,B,X,gen,pair,imgs)
        assert pred is not None
        data[case]=pred[0];data[case+'_count']=pred[1]
        h=hashlib.sha256(np.stack(imgs).tobytes()).hexdigest()
        for x in decode(pred):sub.append(dict(**v,case=case,hash=h,**x))
    f=f'curve{i}_{j}.npz';io.npz_atomic(d/f,off=OFF,methods=np.array(CH),**data);files[f]=io.sha(d/f)
    return sub,[dict(**v,**a) for a in summarize(sub)]

@torch.no_grad()
def replay(n,out,src):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out29(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n)
    tasks={j:(B,X,r) for j,B,X,r in tasks_d(n)}
    sig=digest(G);assert sig==b29(n,src)[1]['parent']
    K,E=specs(n);R,V,J=sets(n,src);files={};A=[];C=[];cnt=0
    # Frozen sequence. No view pair or action is discarded after seeing a control.
    first=[int(J[0]['route']),26,23]+[int(x['route']) for x in J]
    for i in dict.fromkeys(first+list(range(28))):
        r=R[i];assert int(r['route'])==i
        if not ids(r):continue
        full=identity29(G,tasks,r)
        pair=shots(K,E,i)
        for j in ids(r):
            less=leave_one(G,tasks,r,j)
            B,X,v=tasks[j];gen=Q[int(v['cam'])][-1]
            # Check that moving this item to the end of the symbol list leaves the raster equivalent.
            diff=[]
            for L,M in pair:
                c=calibration(L,M,256,256);a=render0(c,full);b=render0(c,fuse([less,B]))
                diff.append(dict(rgb=float((a['rgb']-b['rgb']).abs().max()*255.),
                    mask=int(((a['alpha']>=.5)!=(b['alpha']>=.5)).sum()),
                    depthmm=float(((a['depth']-b['depth']).abs()*1000.).max())))
            samples=controlled28(less,B,gen,pair,j,n)
            for side,(L,M) in enumerate(pair):
                cam=calibration(L,M,256,256)
                from .r25_tracks import picture
                samples['add'][side]=picture(render0(cam,full))
            sub,stats=curves29(n,i,j,r,less,B,X,gen,pair,samples,V[i,j],d,files)
            for x in stats:x.update({'order_'+k:max(u[k] for u in diff) for k in diff[0]})
            A+=sub;C+=stats;cnt+=1
            table(d/'profile.csv',A);table(d/'rules.csv',C)
            io.put(d/'progress.json',dict(scan=n,route=i,task=j,count=cnt,files=files,seconds=time.monotonic()-t))
            a=next(x for x in stats if x['method']=='transfer' and x['rule']=='verified')
            print('INTERVENE',n,i,j,a['strict'],a['unsafe'],a['calibrated'],a['strong'],a['depth'],cnt,round(time.monotonic()-t,2),flush=True)
    assert len(A)==len(V)*len(CASES)*len(CH) and cnt==len(V)
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,src=src,input=b29(n,src)[2],files=files,code=io.sha(Path(__file__)),parent=sig,
        tasks=len(tasks),rows=len(A),contexts=cnt,seconds=time.monotonic()-t))
    print('DONE',n,cnt,len(A),len(C),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    p.add_argument('--out',required=True);p.add_argument('--src',default='29A2');a=p.parse_args()
    for n in a.scan:replay(n,a.out,a.src)
