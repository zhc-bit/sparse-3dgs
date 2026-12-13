"""29C3. Compare depth families on the same revealed rays for every alternative.
Rendering in both directions, plus direct and prewarped image correspondences.
"""
from .r29_control import *
from .r29_field import measures,transform,warp,xy,sampler,inside
from .r27_match import colorat
from .r25_tracks import picture
import torch.nn.functional as F
METHODS=['rgb','contrast','direct','stable']
EPS=[.003,.04,.15,.15]
def coord(pair,X,less,B):
    results=[];g=xy(256,256)
    for K,E in pair:
        cam=calibration(K,E,256,256)
        a=render0(cam,less);b=render0(cam,fuse([less,B]))
        results.append((delta(a,b)[0],b['depth']))
    fixed=[]
    for i in (0,1):
        P=transform(*[T(a) for a in (*pair[i],*pair[1-i])],256,256)
        M,z=results[i];N,t=results[1-i]
        q,h=warp(P,z)
        ok=M&(sampler(N.float(),q.contiguous())>.5)&((h-sampler(t,q.contiguous())).abs()<=.005)
        for mm in (-40.,40.):
            u,d=warp(P,z+.001*mm);ok&=inside(u,256,256,3)&(d>.15)
        p=g[ok];a=z[ok]
        D,V=P;A=a[None,:,None]+T(OFF)[:,None,None]*.001
        b=A*D[ok][None]+V
        dest=(b[...,:2]/b[...,2:]).contiguous()
        fixed.append((ok,p,a,dest))
    return fixed
def contrast(im):
    z=im.mean(-1)[None,None]
    g=F.avg_pool2d(z,5,1,2)
    diff=(z-g)/((F.avg_pool2d(z.square(),5,1,2)-g.square()).clamp_min(0.)+.0004).sqrt()
    return F.unfold(diff,3,padding=1)[0].transpose(0,1).reshape(256,256,9).contiguous()
def profile(data,fixed,pair,net):
    X=[T(im)/255. for im in data];G=[contrast(x) for x in X]
    U=measures(pair,data,2,net)
    cur=np.full((len(OFF),2,len(METHODS)),5.,dtype=np.float32)
    den=np.zeros((2,len(METHODS)),dtype=int)
    for i,(ok,p,z,dest) in enumerate(fixed):
        if not len(p):continue
        for a,img in enumerate((X,G)):
            cost=(img[i][ok][None]-colorat(img[1-i],dest)).abs().mean(-1)
            cur[:,i,a]=cost.clamp_max((.25,2.)[a]).mean(1).cpu().numpy()
            den[i,a]=len(p)
        for a,k in enumerate(('direct','stable'),2):
            pred=U[i][k][ok]*.001;v=pred>0
            den[i,a]=int(v.sum())
            if v.any():
                P=transform(*[T(b) for b in (*pair[i],*pair[1-i])],256,256)
                q=P[0][ok]*pred[:,None]+P[1]
                uv=q[:,:2]/q[:,2:].clamp_min(.001)
                cost=(dest-uv[None]).norm(dim=-1).clamp_max(5.)
                cur[:,i,a]=cost[:,v].mean(1).cpu().numpy()
    return cur,den

def decide(case,cur,den):
    rows=[];z=len(OFF)//2
    for i,m in enumerate(METHODS):
        a,b=cur[:,:,i].T;v=.5*(a+b)
        dx=lambda c:int(OFF[c.argmin()])
        margin=lambda c:float(c[np.abs(OFF)>=15].min()-c[z])
        support=int(den[:,i].min()>=16)
        low=margin(v)
        both=int(support and low>=EPS[i] and abs(dx(v))<=5 and max(abs(dx(a)),abs(dx(b)))<=10)
        rows.append(dict(case=case,method=m,left=dx(a),right=dx(b),joint=dx(v),zero=float(v[z]),best=float(v.min()),
                    margin=low,each=min(margin(a),margin(b)),support=support,first=den[0,i],second=den[1,i],paired=both))
    return rows

def report(R):
    Q=[]
    for m in METHODS:
        T={x['case']:x for x in R if x['method']==m}
        a=sum(T[k]['paired'] for k in ['add','blur','tone','texture','novel'])
        b=sum(T[k]['paired'] for k in ['near','far','empty','emptytone','blink','minus17','plus17','paint','tint'])
        c=sum(T[k]['support'] and abs(T[k]['joint']-v)<=5 for k,v in [('near',-30),('far',30),('minus17',-17),('plus17',17)])
        Q.append(dict(method=m,positive=a,unsafe=b,strict=int(a==5 and b==0),offsets=c,allpos=int(a==5 and b==0 and c==4),
           photo=T['photo']['paired'],photo_support=T['photo']['support'],photo_mm=T['photo']['joint'],photo_margin=T['photo']['margin']))
    return Q

@torch.no_grad()
def run(n,out,net):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out29(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n)
    tasks={j:(B,X,r) for j,B,X,r in tasks_d(n)}
    K,E=specs(n);R,V,J=sets(n);files={};A=[];C=[];total=0
    first=[int(J[0]['route']),26,23]+[int(x['route']) for x in J]
    for i in dict.fromkeys(first+list(range(28))):
        r=R[i];assert int(r['route'])==i
        for j in ids(r)+([28] if n==40 and i==23 and 28 not in ids(r) else []):
            solo=int(j not in ids(r))
            less=G if solo else leave_one(G,tasks,r,j)
            B,X,v=tasks[j];gen=Q[int(v['cam'])][-1]
            pair=shots(K,E,i);pics=[extra27(n,int(r[k])) for k in ['a','b']]
            samples=controlled28(less,B,gen,pair,j,n)
            samples['photo']=pics
            fixed=coord(pair,X,less,B);data={};sub=[]
            for case,imgs in samples.items():
                cur,den=profile(imgs,fixed,pair,net)
                assert np.isfinite(cur).all()
                data[case]=cur;data[case+'_den']=den
                h=fingerprint(np.stack(imgs))
                sub.extend([dict(**a,hash=h) for a in decide(case,cur,den)])
            f=f'curve{i}_{j}.npz';io.npz_atomic(d/f,off=OFF,methods=np.array(METHODS),**data);files[f]=io.sha(d/f)
            meta=dict(scan=n,task=j,route=i,solo=solo,a=r['a'],b=r['b'],points1=len(fixed[0][1]),points2=len(fixed[1][1]))
            summary=report(sub)
            A.extend([dict(**meta,**x) for x in sub]);C.extend([dict(**meta,**x) for x in summary])
            total+=1
            table(d/'profile.csv',A);table(d/'rules.csv',C)
            io.put(d/'progress.json',dict(count=total,files=files,seconds=time.monotonic()-t))
            print('FIXED',n,i,j,total,meta['points1'],meta['points2'],[x['strict'] for x in summary],[x['photo'] for x in summary],round(time.monotonic()-t,1),flush=True)
    assert total==len(V)+int(n==40)
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,src='29A2',input=b29(n,'29A2')[2],files=files,code=io.sha(Path(__file__)),parent=digest(G),
        contexts=total,rows=len(A),model=SHA,seconds=time.monotonic()-t))
    print('DONE',n,total,len(A),len(C),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    p.add_argument('--out',required=True);a=p.parse_args();net=getnet()
    for n in a.scan:run(n,a.out,net)
