"""R34B1. Locked source-camera diagnostics. This module is never imported by any reconstruction."""
from .r34_read import *
from .r34_context import axes34,inside34
from .r32_restore import referee
def linear(image,q):
    a=np.asarray(image,dtype='f8')
    p=np.floor(q).astype('i4')
    x,y=p[...,0],p[...,1]
    x=np.clip(x,0,image.shape[1]-2);y=np.clip(y,0,image.shape[0]-2)
    layers=np.stack([a[y,x],a[y,x+1],a[y+1,x],a[y+1,x+1]])
    u=(q[...,0]-x).clip(0,1);v=(q[...,1]-y).clip(0,1)
    z=(1-v)*((1-u)*layers[0]+u*layers[1])+v*((1-u)*layers[2]+u*layers[3])
    return z,layers
def compare34(n,R,C,bank):
    K,E,_,_=sensor(n,SOURCES)
    X,Y,mask,proof=[],[],[],{}
    for j,v in enumerate(SOURCES):
        q=axes34(R['K'][j],K[j],504,672)
        r=axes34(R['K'][j],C['K'][j],504,672)
        a,h=referee(n,v);proof[str(v)]=h
        z,f=linear(a,q)
        gt=(f.min(0)>0)&inside34(q,1200,1600,1.)
        common=gt&inside34(r,504,672,6.)
        safe=(f.max(0)-f.min(0)<2.)&common
        assert gt.sum()>10000 and safe.sum()>1000 and np.isfinite(f).all()
        X.append(dict(interior=common,stable=safe,allgt=gt));Y.append(z)
    Y=np.stack(Y);parts={k:np.stack([x[k] for x in X]) for k in X[0]}
    rows=[];pairs=[]
    for key,D in bank.items():
        assert D.shape==Y.shape and np.isfinite(D).all()
        sel=parts['stable']&(D>0.)
        assert sel.sum()>1000
        s=np.median((Y[sel]/D[sel]))
        for part,b in parts.items():
            if part=='allgt' and key.startswith('crop'):continue
            for i,v in enumerate(SOURCES):
                y=Y[i][b[i]];z=D[i][b[i]];good=z>0.
                d=abs(y-z);s1=np.median(y[good]/z[good])
                error=lambda zz,m:float(np.minimum(abs(y-zz),m).mean())
                rows.append(dict(scan=n,arm=key,source=v,part=part,n=len(y),hit=int(good.sum()),L5=error(z,5),L200=error(z,200),
                    f1=float(np.mean(d<=1)),f5=float(np.mean(d<=5)),bias=float(np.median(z[good]-y[good])),
                    global_ratio=float(s),scaled5=error(z*s,5),scaled200=error(z*s,200),
                    view_ratio=float(s1),view5=error(z*s1,5),view200=error(z*s1,200)))
    for stage,A,B in [('raw','wide','crop'),('march','wideMid','cropMid'),('joint','wideJoint','cropJoint'),
                       ('hi','wide','hi'),('mirror','wide','mirror'),('low','wide','low'),('mean','wide','mean'),
                       ('replay','wide','replay'),('shape','wideMid','wideJoint'),('cross','wideCross','wideMid')]:
        for part in ['interior','stable']:
            sel=parts[part]
            a,b=[np.abs(bank[t]-Y)[sel] for t in [A,B]]
            dx=np.abs(bank[A]-bank[B])[sel]
            pairs.append(dict(scan=n,step=stage,part=part,n=len(a),first=A,second=B,
                 both=int(((a<=5)&(b<=5)).sum()),onlyA=int(((a<=5)&(b>5)).sum()),onlyB=int(((a>5)&(b<=5)).sum()),
                 nearA=int(((a<=1)&(b>2)).sum()),nearB=int(((a>2)&(b<=1)).sum()),
                 inA=int(((a<=1)&(b>5)).sum()),inB=int(((a>5)&(b<=1)).sum()),
                 mean_abs10=float(np.minimum(10,dx).mean()),median_abs=float(np.median(dx)),p90=float(np.quantile(dx,.9))))
    return rows,pairs,proof
def extract34(n,src):
    R=get(n,source(n)[0],'full_std');C=get(n,crop_source(n)[0],'full_std')
    bank={}
    def sample34(k,W,z=None):
        if z is None:z=W['z']
        assert tuple(W['ids'])==SOURCES and np.allclose(W['E'],R['E'],atol=1.e-6)
        bank[k]=np.stack([linear(f,axes34(x,y,504,672))[0] for f,x,y in zip(z,R['K'],W['K'])])*1000.
    for k in ('low','mean','mirror','replay'):sample34(k,get(n,src,k))
    sample34('wide',R);sample34('crop',C)
    for label,key in [('hi','full_hi'),('reverse','full_reverse'),('native','full_native')]:
        sample34(label,get(n,source(n)[0],key))
    sample34('cropHi',get(n,crop_source(n)[0],'full_hi'))
    for name,I,W,tag in [('wide',source(n),R,'34AJoint'),('crop',crop_source(n),C,'33D3')]:
        sample34(name+'Cross',W,get(n,I[1],'cross')['z'])
        v=get(n,I[2],'middle')
        sample34(name+'Point',W,v['z'])
        G=build(W,v['z'],v['rgb'])
        assert digest(G)==receipt(n,I[2])[1]['states']['middle']['digest']
        for label,model in [('Mid',G),('Joint',predict(n,tag,'jointly')[1])]:
            bank[name+label]=np.stack([arr(scaled(k,e,504,672,model,1)[0]) for k,e in zip(R['K'],R['E'])]).astype('f8')*1000.
    return R,C,bank
@torch.no_grad()
def inspect34(n,src,tag,lock):
    precise();tic=time.monotonic()
    for key,h in lock.items():assert receipt(n,key)[2]==h[str(n)]
    if (scene(n,tag)/'sealed.json').exists():
        q=receipt(n,tag)[1];assert q['lock']==lock
        for k in q['files']:sealed(n,tag,k)
        return
    d=out(n,tag)
    R,C,bank=extract34(n,src);rows,pairs,proof=compare34(n,R,C,bank)
    table(d/'angles.csv',rows);table(d/'pairs.csv',pairs)
    finish(n,tag,d,{},__file__,lock=lock,truth=proof,arms=list(bank),seconds=time.monotonic()-tic)
    print('DONE',n,len(rows),len(pairs),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=DEV,required=True)
    p.add_argument('--out',required=True);p.add_argument('--src',required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1)
    lock={k:freeze(k,DEV) for k in (a.src,'33D3','34AJoint',*source(24),*crop_source(24))}
    for n in a.scan:inspect34(n,a.src,a.out,lock)
