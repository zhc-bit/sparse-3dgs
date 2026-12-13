"""31B5. Audit geometry once per immutable support, appearance again for every material treatment."""
from .r31_audit import *
from .r31_common import FAMILY
from .r4_heldout_rgb import metrics
def colorscore(G,sides,keep):
    rgb=[];median=[];expect=[];rows=[]
    for v,c,target in sides:
        o=render(c,*G);img=o['rgb'].cpu().numpy().clip(0.,1.);a=o['alpha']
        rows.append(dict(camera=int(v),**metrics(target,img)))
        rgb.append(img)
        for arr,j in [(median,'depth'),(expect,'expected')]:
            z=o[j];arr.append(torch.where((z>.0)&z.isfinite()&(a>=.5),z*1000.,0.).cpu().numpy())
    return np.stack(rgb),np.stack(median).ravel()[keep],np.stack(expect).ravel()[keep],rows
@torch.no_grad()
def compare(n,out,src,sign):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);_,u,h=b31(n,src);assert h==sign[str(n)]
    w,par,sig=parent31(n,arms=('prior',));G=par['prior']
    assert u['parent']==sig and u['restore']==digest(G)
    ref,before,cameras,meta,truth=evalset31(n,d,G)
    cams,sides,keep=cameras
    rgb0,old,exp0,r0=colorscore(G,sides,keep)
    np.testing.assert_allclose(old,before[0],atol=.01,rtol=0.)
    valid=lambda x,y:np.where(x>0,np.minimum(np.abs(x-y),200.),200.)
    y,m=ref[0];start=valid(exp0,y)
    files={};rows0=[];events=[];pairs=[];viewrows=[];checks=[];count=0
    for i in range(16):
        for family,cols in FAMILY.items():
            fixed=None;cache={}
            for k in cols:
                tag=f'{family}_{k}_{i}';a=u['states'][tag];key=a['canonical']
                active=loadstate31(n,src,key,G)
                assert a['state']==digest(active)
                rgb,z,e,img=colorscore(active,sides,keep)
                if a['geometry'] not in cache:
                    p=measure30(active,cams,sides,keep)
                    np.testing.assert_allclose(z,p[0],atol=.01,rtol=0.)
                    change=compare31(before,p,ref);cache[a['geometry']]=change
                    archive31(d,tag+'.npz',files,median=z,expected=e,poses=p[1]);count+=1
                else:change=cache[a['geometry']]
                if fixed is None:fixed=(z,e,a['common'])
                assert a['common']==fixed[2]
                mz,me=[float(np.abs(x-v).max()) for x,v in [(z,fixed[0]),(e,fixed[1])]]
                if family!='depth':assert mz<.01 and me<.01,(tag,mz,me)
                checks.append(dict(scan=n,arm=tag,family=family,view=i,paint=k,median=mz,expected=me))
                dp=[];ds=[]
                for j,(r,s) in enumerate(zip(img,r0)):
                    delta=r['psnr_db']-s['psnr_db'];ss=r['ssim_rgb']-s['ssim_rgb']
                    diff=(rgb[j]-rgb0[j]);real=sides[j][2]
                    delta_err=(rgb0[j]-real)**2-(rgb[j]-real)**2
                    viewrows.append(dict(scan=n,arm=tag,view=i,family=family,paint=k,**r,
                        affected=int((np.abs(diff).max(-1)>1./255.).sum()),dpsnr=delta,dssim=ss,
                        gain_sse=float(delta_err.sum()),better=int((delta_err.mean(-1)>1.e-5).sum()),
                        worse=int((delta_err.mean(-1)<-1.e-5).sum())))
                    dp.append(delta);ds.append(ss)
                pair=dict(**a,dpsnr=float(np.mean(dp)),dssim=float(np.mean(ds)),exp=float((start-valid(e,y)).mean()))
                for rec in change:
                    x=dict(**pair,**rec);events.append(x)
                    if x['part']=='all':pairs.append(x)
                rows0.append(pair)
        for name,v in [('arms',rows0),('events',events),('pairs',pairs),('images',viewrows),('agreement',checks)]:
            table(d/(name+'.csv'),v)
        io.put(d/'progress.json',dict(scan=n,last=i,files=files,seconds=time.monotonic()-t))
        print('PAIR',n,i,len(checks),count,round(time.monotonic()-t,2),flush=True)
    assert len(pairs)==192*8 and len(viewrows)==192*4 and len(events)==192*40
    files.update({f.name:io.sha(f) for f in d.glob('*.csv')});files['knn-cost.json']=io.sha(d/'knn-cost.json')
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),locks=sign,source=src,
         reference=meta,poses=truth,base_psnr=before[2],seconds=time.monotonic()-t))
    print('DONE',n,len(pairs),len(viewrows),count,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31B5');p.add_argument('--src',default='31B4')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args();sign=lock31(a.src)
    for n in a.scan:compare(n,a.out,a.src,sign)