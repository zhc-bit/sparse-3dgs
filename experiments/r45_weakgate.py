"""45B2. Position and veto proposals, independent of scoring data."""
from . import r45_weak as W
from .r45_weak import rec,argparse,np,meta,GRID
import time
LOCK='0bc04ee1307ae003e5b6adc9a2fc0bc7477c38350e761028a64c13a94ff48648'
FEATURE=['u1','u2','vae','shift']
def home(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results'/'45B-weak-estimates'/t)
def get(n):
    d=W.registry('weak1');rec.match(d/'verified.json',LOCK);q=rec.verify(d)['request']
    assert q['samples']==394
    p=W.where(n,'weak1');rec.match(p/'verified.json',q['book'][str(n)])
    v=rec.verify(p);r=v['request']
    assert r['scan']==n and r['prior']==W.A.PINS[str(n)] and r['tag']=='weak1'
    with np.load(p/'evidence.npz',allow_pickle=False) as f:y={k:f[k] for k in f.files}
    ix=y['label'];assert np.bincount(ix,minlength=4).tolist()==r['drawn']
    assert r['pairs']==[list(a) for a in W.PAIRS] and r['grid']==GRID.tolist()
    assert all(np.isfinite(t).all() for t in y.values())
    return y
def limit(A):
    return (abs(A-48)>=4)&(abs(A-48)<=24)
def balance(labels,eligible,gain,act):
    pick=np.zeros(len(labels),bool)
    for l in range(4):
        idx=np.where(eligible&(labels==l))[0];num=int((act&(labels==l)).sum())
        ix=idx[np.argsort(-gain[idx],kind='stable')[:num]]
        pick[ix]=True
    assert np.bincount(labels[pick],minlength=4).tolist()==np.bincount(labels[act],minlength=4).tolist()
    return pick
def propose(n,r):
    labels=r['label'];good=labels==3;N=len(labels);i=np.arange(N);zero=i*0+48
    offsets=np.array([24,36,60,72])
    S=r['rgb'].astype('f8');T=r['texture'].astype('f8')
    V=S[:,0]*.6+S[:,1]*.4
    D=V[:,:2].mean(1);B=D.argmax(1);p=V[:,:2].argmax(2)
    a=V[:,:2].max(2).argmax(1);U=p[i,a]
    gainB=D[i,B]-D[:,48];gainU=V[i,a,U]-V[i,a,48]
    conB=abs(p[:,1]-p[:,0])<=6
    conU=abs(S[i,0,a].argmax(1)-S[i,1,a].argmax(1))<=4
    okB=limit(B)&conB&(V[i,:2,B].min(1)>=.50)&(T[i,:,:2,B].min((1,2))>=.010)&(gainB>=.03)
    okU=limit(U)&conU&(V[i,a,U]>=.70)&(T[i,:,a,U].min(1)>=.02)&(gainU>=.06)
    pred=dict(K=zero,RgbForceB=B,RgbForceU=U,sideToSide=V[:,2].argmax(1),forceU1=r['u1'][:,:2].mean(1).argmax(1))
    cal=[];audit=dict(scan=i*0+n,task=i,cls=labels,proposalB=B,proposalU=U,singleSide=a,gainB=gainB,gainU=gainU)
    for group,idx,base,gain in [('B',B,okB,gainB),('U',U,okU,gainU)]:
        pred['rgb'+group]=np.where(base,idx,48)
        for k in FEATURE:
            f=r[k][:,:2].mean(1) if group=='B' else r[k][i,a]
            delta=f[good,48]-f[good][:,offsets].mean(1)
            median=float(np.median(delta));threshold=max(median,0.)
            step=f[i,idx]-f[:,48]
            accept=base&(step>threshold);pred[k+group]=np.where(accept,idx,48)
            ctrl=balance(labels,base,gain,accept);pred['top'+k+group]=np.where(ctrl,idx,48)
            audit['gain'+k+group]=step
            cal.append(dict(scan=n,group=group,key=k,n=int(good.sum()),median=median,threshold=threshold,allowed=int(base.sum()),
                changed=int(accept.sum()),weak=int((accept&(labels<2)).sum())))
        print('PROPOSE',n,group,int(base.sum()),[x['weak'] for x in cal[-4:]],flush=True)
    assert all(x.shape==(N,) and x.min()>=0 and x.max()<97 for x in pred.values())
    estimates=[{k:int(v[j]) for k,v in dict(scan=i*0+n,task=i,cls=labels,**pred).items()} for j in i]
    details=[{k:v[j] for k,v in audit.items()} for j in i]
    return estimates,details,cal
def run(t):
    st=time.monotonic();d=home(t);rows=[];features=[];calib=[]
    for n in rec.DEV:
        a,b,c=propose(n,get(n));rows+=a;features+=b;calib+=c
    assert len(rows)==2323 and len(calib)==32
    req=dict(tag=t,source=LOCK,features=FEATURE,**meta(__file__,W.__file__))
    rec.put(d/'request.json',req);files=[d/'request.json']
    for name,items in [('estimates',rows),('agreement',features),('calibration',calib)]:
        f=d/(name+'.csv');rec.table(f,items);files.append(f)
    rec.seal(d,req,files,seconds=time.monotonic()-st);rec.verify(d,req)
    print('WEAK_PRED',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True)
    a=ap.parse_args();run(a.tag)
