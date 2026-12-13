"""31B9: replay frozen whole Gaussian states. Report separate direction panels
and compare both the actual parent and the previous standard reconstruction."""
from .r31_compare import *
from .r30_outcome import zmm
@torch.no_grad()
def run_union(n,out,src,sign):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);_,u,h=b31(n,src);assert h==sign[str(n)]
    w,par,sig=parent31(n,arms=('prior',));G=par['prior']
    assert u['parent']==sig and u['restore']==digest(G)
    ref,before,cameras,meta,truth=evalset31(n,d,G)
    cams,sides,keep=cameras;y,m=ref[0]
    with np.load(verified30(n,'30C2Eval','hits.npz')) as f:
        std=f['median_std'];p=f['median_prior']
    rgb0,old,exp0,r0=colorscore(G,sides,keep)
    np.testing.assert_allclose(old,before[0],atol=.01,rtol=0.)
    np.testing.assert_allclose(old,np.where(np.isfinite(p),p,0.),atol=.01,rtol=0.)
    err=lambda x:np.where(x>0,np.minimum(np.abs(x-y),200.),200.)
    files={};cache={};events=[];pairs=[];images=[];summary=[];checks=[]
    archive31(d,'parent.npz',files,external=old,expected=exp0,poses=before[1])
    for i,tag in enumerate(u['states']):
        a=dict(u['states'][tag]);key=a['canonical'];a['eligibility']=a.pop('domain')
        if key not in cache:
            active=loadstate31(n,src,key,G)
            assert digest(active)==a['state']
            if a['count']:
                rgb,z,e,img=colorscore(active,sides,keep)
                z8=np.stack([zmm(c,active) for c in cams])
            else:rgb,z,e,img,z8=rgb0,old,exp0,r0,before[1]
            archive31(d,key+'.npz',files,external=z,expected=e,poses=z8)
            change=compare31(before,(z,z8,None),ref)
            for rec in classify(std,z,y,m):
                change.append(dict(domain='standard',mean=rec['gain']/rec['denom'] if rec['denom'] else None,**rec))
            assert len(change)==60
            ps=[];ss=[];rs=[]
            for j,(r,b) in enumerate(zip(img,r0)):
                ps.append(r['psnr_db']-b['psnr_db']);ss.append(r['ssim_rgb']-b['ssim_rgb'])
                rs.append(dict(**r,dpsnr=ps[-1],dssim=ss[-1],
                    affected=int((np.abs(rgb[j]-rgb0[j]).max(-1)>1./255.).sum())))
            notes=dict(dpsnr=float(np.mean(ps)),dssim=float(np.mean(ss)),psnr=float(np.mean([r['psnr_db'] for r in img])),
                expected=float(err(e).mean()),exp_gain=float((err(exp0)-err(e)).mean()))
            cache[key]=a['state'],change,rs,notes
        state,change,rs,notes=cache[key];assert state==a['state']
        info=dict(**a,**notes);summary.append(info)
        for r in rs:images.append(dict(**a,**r))
        for r in change:
            rec=dict(**info,**r);events.append(rec)
            if r['part']=='all':
                pairs.append(rec)
                if not a['count'] and r['domain']!='standard':assert abs(r['gain'])<1.e-5
        if (i+1)%10==0 or (i+1)==len(u['states']):
            for name,v in [('arms',summary),('events',events),('pairs',pairs),('images',images)]:table(d/(name+'.csv'),v)
            io.put(d/'progress.json',dict(scan=n,last=tag,files=files,seconds=time.monotonic()-t))
            print('ASSESS',n,i+1,len(cache),round(time.monotonic()-t,1),flush=True)
    assert len(pairs)==12*len(u['states']) and len(images)==4*len(u['states']) and len(cache)==u['unique']
    files.update({f.name:io.sha(f) for f in d.glob('*.csv')});files['knn-cost.json']=io.sha(d/'knn-cost.json')
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),locks=sign,source=src,unique=len(cache),
         reference=meta,poses=truth,base_psnr=before[2],seconds=time.monotonic()-t))
    print('DONE',n,len(pairs),len(images),len(cache),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31B9');p.add_argument('--src',default='31B8')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args();sign=lock31(a.src)
    for n in a.scan:run_union(n,a.out,a.src,sign)