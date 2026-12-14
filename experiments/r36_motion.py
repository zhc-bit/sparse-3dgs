"""36E. Source-centre motion interventions. No held cameras or labels.
Counterfactual rerenders keep the exact current camera and parent. Only added opacity differs.
"""
from .r36_parallax import *
from . import r36_parallax as movement
import math
STEPS=[0.,.0001,.0005,.001,.002,.005,.01,.015,.02,.03,.04,.05,.075,.1,.125,.15,.2,.25,.3,.35,.4,.5,.6]
ROUTES=['Near','Raw','Local','Plane','Narrow','Wide','Center','Mean','Shuffle']
def subset36(k,e,base):
    h,b=base[0].shape
    y,x=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(b,device='cuda'),indexing='ij')
    s=torch.stack([x,y,torch.ones_like(y)],-1).reshape(-1,3).float()
    rays=s@torch.linalg.inv(T(k)).T
    return rays
def stable36(ref,curr,k,e,shift,rays):
    z=curr[0];h,b=z.shape
    p=rays*z.reshape(-1,1)+1000*T(shift)
    q=p@T(k).T
    u,v=(q[:,:2]/p[:,2:].clamp_min(.1)).floor().long().T
    ok=(z.flatten()>0)&(p[:,2]>0)&(u>=0)&(v>=0)&(u<b-1)&(v<h-1)
    x=u.clamp(0,b-2);y=v.clamp(0,h-2)
    for dx,dy in [(0,0),(0,1),(1,0),(1,1)]:
        d=ref[0][y+dy,x+dx];ok&=(d>0)&((d-p[:,2]).abs()<=2.)
    return ok.reshape(h,b)

def compare36(a,b,mask):
    z,c,t=a;x,r,s=b;u=z>0;v=x>0
    delta=(z-x).abs();hit=u!=v;diff=(delta>5.)|hit;dc=(r-c).abs()
    row=dict(flip=hit.sum(),fill=((~u)&v).sum(),over=diff.sum(),stable=(diff&mask).sum(),
       stable_flip=(hit&mask).sum(),dz=delta.max(),rgb=dc.mean(),maxrgb=dc.max(),
       alpha=(t-s).abs().mean(),maxa=(t-s).abs().max())
    return row
def branch36(base,frame,name,cam):
    return read36(cam,compose36(base,layer36(frame,name)))
def path36(n,source,k,E,h,b,axis,sign,M,ctx,bank):
    native=calibration(k,E,h,b)
    c=origin36(E);basis=E[:3,:3].astype(np.float64);axis3=basis[axis]
    base=read36(native,query(native,M))
    rays=subset36(k,E,base)
    prev=None;rows=[];raw=[]
    for j,r in enumerate(STEPS):
        e=E.astype(np.float64).copy()
        offset=sign*r*float(ctx['base'])*axis3
        if j:e[:3,3]-=basis@offset
        cam=calibration(k,e,h,b);G=query(cam,M);start=read36(cam,G)
        stable=stable36(base,start,k,E,basis@offset,rays)
        curr,gap=alpha36(ctx,bank,e,n)
        if prev is None:prev=curr
        for label in ROUTES:
            now=branch36(G,curr,label,cam);old=branch36(G,prev,label,cam)
            measured=compare36(start,now,stable);extra=compare36(old,now,stable)
            meta=dict(scan=n,view=source,axis=axis,sign=sign,index=j,ratio=r,previous=STEPS[max(j-1,0)],arm=label,pixels=h*b)
            w=curr['weight'][label];u=prev['weight'][label]
            vals=dict(support=stable.sum(),alive=(start[0]>0).sum(),mass=w.double().sum(),step=(w-u).abs().double().sum(),
                  max_step=(w-u).abs().max(),**measured,**{'switch_'+k:v for k,v in extra.items()})
            rows.append(meta);raw.append(torch.stack([x.double() for x in vals.values()]))
        prev=curr
    z=cpu35(torch.stack(raw))
    assert np.isfinite(z).all()
    for row,values in zip(rows,z):
        row.update(zip(vals,values.tolist()))
        if row['arm'] in ['Near','Raw'] or row['index']==0:
            assert row['switch_dz']==row['switch_maxa']==row['switch_maxrgb']==row['step']==0.
    return rows

@torch.no_grad()
def run(n,ns,src,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved36(n,tag,lock,ROUTES):return
    d=out36(n,tag);files={};p,q,h=receipt36(n,src)
    assert q['code']==io.sha(Path(movement.__file__)) and q['type']=='angular' and not q['violations']
    assert q['lock']==freeze36([q['src']],ns)
    x,a,_=receipt36(n,q['src']);bank=readbank36(x,a['files']['bank.npz'],a['mode'])
    assert identity36(bank)==a['id_hash']
    w,M,_=base36(n,ns);ctx=basis36(w,bank)
    with np.load(sealed36(n,src,'occluders.npz'),allow_pickle=False) as f:
        for k in ('N','T'):assert np.array_equal(cpu35(ctx[k][1]),f[k])
    rows=[];rot=[]
    for t,v,k,E,h,b in cameras36(n,w):
        if t!='input':continue
        R=E.astype(np.float64).copy()
        co,si=math.cos(.15),math.sin(.15)
        R[:3]=np.array([[co,0.,si],[0.,1.,0.],[-si,0.,co]])@R[:3]
        A,_=alpha36(ctx,bank,E,n);B,diff=alpha36(ctx,bank,R,n)
        err=max(float((A['weight'][j]-B['weight'][j]).abs().max()) for j in ROUTES)
        assert err==0.,err
        rot.append(dict(scan=n,source=v,error=err,gap=float(diff.max())))
        for axis in (0,1):
            for sign in (-1,1):
                key='path-%s-%s-%s.json'%(v,axis,sign)
                args=dict(scan=n,src=src,source=v,axis=axis,sign=sign,lock=lock,code=io.sha(Path(__file__)),policy=q['code'])
                if (d/key).exists():
                    saved=io.read(d/key);assert saved['args']==args
                    sub=saved['rows']
                else:
                    sub=path36(n,v,k,E,h,b,axis,sign,M,ctx,bank)
                    io.put(d/key,dict(rows=sub,args=args))
                assert len(sub)==len(STEPS)*len(ROUTES)
                files[key]=io.sha(d/key);rows.extend(sub)
                print('TRAJECTORY',n,v,axis,sign,len(rows),round(time.monotonic()-tic,1),flush=True)
    assert len(rows)==12*len(STEPS)*len(ROUTES)
    table(d/'motion.csv',rows);table(d/'rotation.csv',rot)
    finish36(n,tag,d,files,__file__,tic,lock=lock,arms=ROUTES,src=src,ratios=STEPS,rows=len(rows),
             steps=12*len(STEPS),type='motion',policy=q['code'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--src',required=True)
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze36([a.src],ns)
    for n in a.scan:run(n,ns,a.src,a.out,lock)
