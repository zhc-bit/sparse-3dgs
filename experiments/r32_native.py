"""Same pixel support as the historical calibrated MAtCha front end.
Use only official input pixels and intrinsics. Reproduce image preprocessing from raw data
as an independent check. Neither old depth predictions nor aligned charts enter this file.
"""
from .r32_front import *
from scipy.spatial.transform import Rotation
def previous(n):
    return (folder('R3')/'e2' if n in DEV else folder('R2')/'e2/e2')/f'scan{n}'
def matched(n,ids):
    boxK,E,photos,hashes=raw(n,ids,True)
    p=previous(n);q=p/'native';cal=q/'sparse/0'
    lenses={int(s[0]):s for s in [j.split() for j in (cal/'cameras.txt').read_text().splitlines() if 'PINHOLE' in j]}
    images={int(s[9][:-4]):s for s in [j.split() for j in (cal/'images.txt').read_text().splitlines() if j.endswith('.png')]}
    assert set(images)==set(SOURCES) and len(lenses)==3
    records=[];oks=[];K=[];files=[];pix=[]
    for j,v in enumerate(ids):
        srcK=boxK[j];src=photos[j]
        info=images[v];lens=lenses[int(info[8])]
        rot=Rotation.from_quat(list(map(float,[*info[2:5],info[1]]))).as_matrix()
        t=np.array(info[5:8],float)
        de=max(float(abs(rot-E[j,:3,:3]).max()),float(abs(t-E[j,:3,3]).max()))
        assert de<1.e-6
        file=scoped(q/'images'/f'{v:06d}.png');image=cv2.imread(str(file))
        assert image is not None
        h,w=image.shape[:2]
        assert (w,h)==tuple(map(int,lens[2:4]))==(1160,870)
        fx,fy,cx,cy=map(float,lens[4:])
        k=np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
        # The original front end recenters each view, then uses a common focal.
        w0,h0=(2*np.minimum(srcK[:2,2],1200-srcK[:2,2]).astype(int))
        prior_w=round(max(w0,h0)/512*512)//2*2;prior_h=round(max(w0,h0)/512*384)//2*2
        assert (prior_h,prior_w)==(h,w)
        f=.5*(srcK[0,0]+srcK[1,1])
        calk=srcK.copy();calk[0,0]=calk[1,1]=f;calk[:2,2]=[w/2,h/2]
        materr=float(abs(k-calk).max());assert materr<.1
        maps=cv2.initUndistortRectifyMap(srcK,np.zeros(4),None,calk,(w,h),cv2.CV_32FC2)
        rec=cv2.remap(src,*maps,interpolation=cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE)
        diff=abs(rec.astype(np.int16)-image[...,::-1]);dx=float(diff.mean())
        assert dx<.5,(n,v,dx)
        K.append(k);files.append(str(file));pix.append(io.sha(file))
        records.append(dict(scan=n,view=v,h=h,w=w,ext=de,intrinsic=materr,raw_mae=dx,max_abs=int(diff.max()),
                            fraction=float((diff.max(-1)>1).mean()),sha=pix[-1],source=hashes[j+1]))
    return (np.stack(K),E,files,pix),records
def run_native(n,tag,model,api):
    t=time.monotonic();d=out(n,tag);files={};rows=[]
    trip,checks=matched(n,SOURCES);table(d/'camera.csv',checks)
    for key,ids,res,native in policies(False,True):
        if key.endswith('_repeat') or key.endswith('_hi') and not key.startswith('full'):continue
        v,_=matched(n,ids)
        a,row=apply(model,api,v,res,native=native,source_hw=(870,1160))
        order=np.argsort(ids);a['ids']=np.array(ids)
        for f in ('ids','K','E','rgb','z','conf','raw_e'):a[f]=a[f][order]
        archive(d,files,key,**a);rows.append(dict(scan=n,variant=key,**row));table(d/'runs.csv',rows)
        print('MEASURE',n,key,len(ids),round(row['median_z'],6),round(row['seconds'],4),flush=True)
    finish(n,tag,d,files,__file__,image_input='matcha_internal',box=False,detailed=False,weights=base.FILES,
        native_sha=trip[3],rows=len(rows),seconds=time.monotonic()-t)
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=SPLIT,required=True)
    p.add_argument('--out',required=True);p.add_argument('--check',action='store_true')
    a=p.parse_args();cv2.setNumThreads(1);torch.set_num_threads(2)
    if a.check:
        for n in a.scan:
            _,r=matched(n,SOURCES)
            d=out(n,a.out);table(d/'camera.csv',r);finish(n,a.out,d,{},__file__,tested=len(r))
            print('CHECK',n,max(x['raw_mae'] for x in r),max(x['intrinsic'] for x in r),flush=True)
    else:
        model,api,_=setup()
        for n in a.scan:run_native(n,a.out,model,api)
