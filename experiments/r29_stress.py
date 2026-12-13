"""29A4. A fixed 0.5 px relative displacement is applied along/across the epipolar tangent.
Identical camera images, identical context. Stress test only; do not tune depth thresholds on it.
"""
from .r29_pilot import *

def jiggle(pair,B,gen,mode):
    K,E=pair[1]
    p=project(K,E,B[0].cpu().numpy().astype(float))[0]
    q=project(K,E,move27(B,gen,30.)[0].cpu().numpy().astype(float))[0]
    A=np.median(q-p,axis=0);A/=max(np.linalg.norm(A),1.e-6)
    if mode.startswith('cross'):A=np.array([-A[1],A[0]])
    A=A*(.5 if mode.endswith('plus') else -.5)
    k=K.copy();k[:2,2]+=A
    return (pair[0],(k,E)),A

@torch.no_grad()
def stress(n,out):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out29(n,out);t=time.monotonic();w,z,G,Q=seed_scene(n)
    tasks={j:(B,X,r) for j,B,X,r in tasks_d(n)}
    K,E=specs(n);R,V,J=sets(n);files={};P=[];C=[]
    i,js,ends=ROUTES[n];r=R[i];full=identity29(G,tasks,r)
    pair=shots(K,E,i);assert (int(r['a']),int(r['b']))==ends
    for j in ids(r):
        less=leave_one(G,tasks,r,j);B,X,v=tasks[j];gen=Q[int(v['cam'])][-1]
        samples=controlled28(less,B,gen,pair,j,n)
        for mode in ('alongplus','alongminus','crossplus','crossminus'):
            changed,dx=jiggle(pair,B,gen,mode)
            sub=[];data={}
            for case,imgs in samples.items():
                pred=score_case(less,B,X,gen,changed,imgs)
                data[case]=pred[0];data[case+'_count']=pred[1]
                for x in decode(pred):sub.append(dict(case=case,**x))
            meta=dict(scan=n,route=i,task=j,main=int(j in js),mode=mode,dx=dx[0],dy=dx[1])
            P.extend([dict(**meta,**q) for q in sub]);S=summarize(sub)
            C.extend([dict(**meta,**a) for a in S])
            f=f'curve_{j}_{mode}.npz';io.npz_atomic(d/f,off=OFF,methods=np.array(CH),**data);files[f]=io.sha(d/f)
            table(d/'profile.csv',P);table(d/'rules.csv',C)
            io.put(d/'progress.json',dict(last=meta,seconds=time.monotonic()-t,files=files))
            a=next(x for x in S if x['method']=='transfer' and x['rule']=='verified')
            print('STRESS',n,j,mode,a['strict'],a['unsafe'],a['calibrated'],round(time.monotonic()-t,2),flush=True)
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,src='29A2',input=b29(n,'29A2')[2],files=files,code=io.sha(Path(__file__)),
         parent=digest(G),rows=len(P),seconds=time.monotonic()-t))
    print('DONE',n,len(P),len(C),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=list(ROUTES),required=True)
    p.add_argument('--out',required=True);a=p.parse_args()
    for n in a.scan:stress(n,a.out)
