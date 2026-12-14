"""R33B1: post-lock scale diagnostic. Never fit to withheld cameras.
Render the same rays at several image lattice spacings and separate aperture from alpha.
"""
from .r33_eval import *
from .r22_surfel import quat
def lattice(k,s):
    assert s%2==1 and s>=1
    D=np.array([[s,0,(s-1)/2],[0,s,(s-1)/2],[0,0,1.]])
    return D@k
def same_rays(k,h,b,s):
    v=np.array([[0,0,1.],[b-1,h-1,1.],[b//2,h//2,1.]]);r=v.copy()
    r[:,:2]=(v[:,:2]+.5)*s-.5
    np.testing.assert_allclose(v@np.linalg.inv(k.astype(float)).T,
        r@np.linalg.inv(lattice(k,s)).T,rtol=1.e-10,atol=1.e-12)
def synthetic():
    K=np.array([[50.,0,19.],[0,50.,15.],[0,0,1.]])
    theta=.32;c=np.cos(theta);v=np.sin(theta)
    Q=quat(T([[[c,0,v],[0,1,0],[-v,0,c]]]))
    X=T([[0,0,1.]]);S=T([[.01,.01]]);color=T([[.1,.6,.3]]);A=T([[.9]])
    rows=[]
    for s in [1,3,5]:
        same_rays(K,32,40,s)
        r=render(calibration(lattice(K,s),np.eye(4),32*s,40*s),X,Q,S,color,A)
        u,w=15*s+s//2,20*s+s//2
        z=1./(1.+np.tan(theta)/50.)
        rho=(z/(.01*50*c))**2
        # A 3-sigma tilted disk projects to asymmetric extrema. CUDA filters
        # about the center of that screen bounding box, not the projected origin.
        xmax=50.*.03*c/(1.-.03*v);xmin=-50.*.03*c/(1.+.03*v)
        shift=(xmax+xmin)*.5;screen=2.*(s*(1.-shift))**2
        a=.9*np.exp(-.5*min(rho,screen));zref=1. if screen<rho else z
        # M[5] still contains the last contributor below the opacity threshold.
        obs=float(r['alpha'][u,w]);high=float(r['depth'][u,w])
        assert abs(obs-a)<.0002 and abs(high-zref)<.0002,(obs,a,high,zref)
        assert abs(float(r['alpha'][u,w-s])-.9)<.0002
        rows.append(dict(scale=s,shift=float(shift),alpha=obs,expected=float(a),z=high,zref=float(zref)))
    return rows
def scaled(k,e,h,b,G,s):
    same_rays(k,h,b,s)
    cam=calibration(lattice(k,s),e,h*s,b*s)
    torch.cuda.synchronize();tic=time.monotonic();p=render(cam,*decompose(cam,G));torch.cuda.synchronize()
    dt=time.monotonic()-tic
    pick=lambda a:a[s//2::s,s//2::s]
    z=pick(depth32(p))
    col=pick(p['rgb']);area=p['rgb'].reshape(h,s,b,s,3).mean((1,3))
    assert z.shape==(h,b) and torch.isfinite(z).all()
    return z,col,area,pick(p['alpha']),dt
@torch.no_grad()
def audit(n,outname,src,ev,keys,lock):
    precise();torch.cuda.reset_peak_memory_stats()
    d=out(n,outname);files={};t=time.monotonic()
    checks=synthetic();print('DISK',n,checks,flush=True)
    for name,u in lock.items():assert u[str(n)]==receipt(n,name)[2]
    assert receipt(n,ev)[1]['lock']==lock[src]
    w=get(n,source(n)[0],'full_std');_,h,b=w['z'].shape
    Y,_,H=reference32(n,w)
    R,y,part,sides,keep,records,proof=cohort(n,d)
    M=get(n,'32FTwinCheck' if n in DEV else '32FTwinTCheck','positions')
    masks={k:T(M[k],torch.bool) for k in ['all','object','common_object','opaque_object','common_single']}
    masks['hidden']=part['hidden']
    truth=T(np.stack([im for v,cam,im in sides]),torch.float64)
    rows=[];src_rows=[];costs=[];ptr=[]
    for k in keys:
        _,G,ids=predict(n,src,k)
        a=get(n,src,k);c=get(n,ev,k)
        for s in [1,3,5]:
            t0=time.monotonic();buf=[];rf=0.
            for i,(v,cam,im) in enumerate(sides):
                rec=records[v];z,col,area,alpha,dt=scaled(rec['K'],rec['w2c'],256,256,G,s)
                rf+=dt
                if s==1:
                    np.testing.assert_array_equal(arr(z*1000.),c['median'][i])
                    np.testing.assert_array_equal(byte(col),c['rgb'][i])
                buf.append(dict(z=arr(z),rgb=byte(col),area=byte(area),alpha=arr(alpha.half())))
            p={j:np.stack([o[j] for o in buf]) for j in buf[0]}
            archive(d,files,k+'_'+str(s),**p)
            pred=depths(T(p['z'].ravel()[keep]))
            for kind in ['rgb','area']:
                x=T(p[kind],torch.float64)/255.;mse=(x-truth).square().mean(-1)
                E=mse.flatten()[T(keep,torch.bool)]
                rgb=float(-10*torch.log10(mse.mean((1,2))).mean())
                for name,m in masks.items():
                    u=stats(n,k,name,m,y,pred,E)
                    rows.append(dict(**u,scale=s,channel=kind,full=rgb))
            srcdt=0.
            if s!=5:
                images=[]
                for i,(K,E) in enumerate(zip(w['K'],w['E'])):
                    z,col,area,alpha,dt=scaled(K,E,h,b,G,s)
                    srcdt+=dt
                    if s==1:
                        np.testing.assert_array_equal(arr(z),a['z'][i]);np.testing.assert_array_equal(byte(col),a['rgb'][i])
                    images.append([z,col])
                z=depths(torch.stack([x[0] for x in images]))
                err=(torch.stack([x[1] for x in images])-T(w['rgb'])/255.).square().mean(-1)
                on=T(get(n,source(n)[1],'anchors')['keep'],torch.bool)
                for name,sel in dict(all=Y>0,on=(Y>0)&on,off=(Y>0)&~on).items():
                    src_rows.append(dict(**stats(n,k,name,sel,Y.double(),z,err),scale=s))
            costs.append(dict(scan=n,arm=k,scale=s,side_seconds=rf,input_seconds=srcdt,wall=time.monotonic()-t0))
            for f,v in [('targets',rows),('sources',src_rows),('time',costs)]:table(d/(f+'.csv'),v)
            obj=masks['common_object']
            print('SCALE',n,k,s,round(float(abs(pred-y).clamp_max(200).mean()),4),
                round(float(abs(pred[obj]-y[obj]).clamp_max(5).mean()),4),
                round(rf,4),round(time.monotonic()-t,2),flush=True)
    if (d/'knn-cost.json').exists():files['knn-cost.json']=io.sha(d/'knn-cost.json')
    finish(n,outname,d,files,__file__,inputs=src,lock=lock,arms=keys,proof=proof,truth=H,tests=checks,
           seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+',default='middle split half tiny tile random quarter'.split())
    p.add_argument('--src',default='33A');p.add_argument('--ev',default='33AEval')
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock={s:freeze(s,ns) for s in (a.src,a.ev)}
    for n in a.scan:audit(n,a.out,a.src,a.ev,a.arms,lock)