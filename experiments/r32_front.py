"""32A. Independent two- and three-view geometry from pinned photos.
A query has a known camera and synthetic pixels. Never allow its camera to set scale.
"""
import contextlib
from unittest.mock import patch
from .r32_sources import *
from .r22_gauge import setup
from .r22_front import base,baseline

def apply(model,api,trip,side,box=False,query=None,native=False,anchor=None,source_hw=None):
    K,E,photos,hashes=trip
    h=side if box else (side*3//4)
    b=len(E);assert b in (2,3) and len(photos)==b
    assert (not native) or (b==3 and query is None)
    sh,sw=(1200,1200 if box else 1600) if source_hw is None else source_hw
    orig=np.diag([side/sw,h/sh,1.])@K
    if query is not None:
        k,e,x=query
        assert x.shape==(h,side,3) and x.dtype==np.uint8
        K=np.concatenate([K,k[None]]);E=np.concatenate([E,e[None]])
        photos=photos+[x];orig=np.concatenate([orig,k[None]])
    marks={}
    def normalize(ext):
        first=(1 if b==3 else 0) if anchor is None else anchor
        assert 0<=first<b
        r=ext@api.affine_inverse(ext[:,first:first+1])
        c=api.affine_inverse(r[:,:b])[...,:3,3]
        length=(c[:,:,None]-c[:,None,:]).norm(dim=-1).flatten(1).amax(1)
        assert (length>1.e-6).all()
        r=r.clone();r[...,:3,3]/=length[:,None,None]
        return r
    def align(extrinsics,intrinsics,prediction,*args,**kwargs):
        ext=extrinsics.cpu().numpy();q=prediction.extrinsics.copy()
        factor=baseline(q[:2])/baseline(ext[:2]) if b==2 else api.align_poses_umeyama(
            q[:3],ext[:3],ransac=False,return_aligned=True,random_state=42)[2]
        assert np.isfinite(factor) and factor>1.e-6
        marks.update(raw=q,scale=float(factor))
        prediction.intrinsics=intrinsics.cpu().numpy()
        prediction.extrinsics=ext[...,:3,:]
        prediction.depth/=factor
        return prediction
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        if not native:stack.enter_context(patch.object(model,'_normalize_extrinsics',side_effect=normalize))
        stack.enter_context(patch.object(model,'_align_to_input_extrinsics_intrinsics',side_effect=align))
        p=model.inference(photos,extrinsics=E.copy(),intrinsics=K.copy(),align_to_input_ext_scale=True,
            infer_gs=False,use_ray_pose=False,ref_view_strategy=base.REF_VIEW,process_res=side,process_res_method=base.PROCESS_METHOD)
    torch.cuda.synchronize()
    secs=time.monotonic()-start
    assert p.processed_images.shape==(len(photos),h,side,3) and p.processed_images.dtype==np.uint8
    assert p.depth.shape==p.conf.shape==(len(photos),h,side)
    np.testing.assert_allclose(p.extrinsics,E[:,:3],atol=1.e-6)
    np.testing.assert_allclose(p.intrinsics,orig,atol=.0003,rtol=1.e-6)
    assert np.isfinite(p.conf).all() and np.isfinite(p.depth).all() and (p.depth>.01).all()
    if query is not None:
        assert np.abs(p.processed_images[-1].astype(np.int16)-x).max()<=1
    arr=dict(z=p.depth,K=p.intrinsics,E=E,raw_e=marks['raw'],fit=np.array(marks['scale']),
             rgb=p.processed_images,conf=p.conf)
    row=dict(side=side,box=int(box),native=int(native),fit=marks['scale'],median_z=float(np.median(p.depth)),
             seconds=secs,peak=torch.cuda.max_memory_allocated())
    return arr,row

def policies(box,detailed):
    groups=[('p'+str(v),tuple(u for u in SOURCES if u!=v)) for v in SOURCES]+[('full',SOURCES)]
    for key,ids in groups:
        for tag,res in [('std',672),('reverse',672),('hi',1008),('repeat',672),('native',672)]:
            if tag=='native' and len(ids)!=3:continue
            if not detailed and tag!='std':continue
            yield key+'_'+tag,ids[::-1] if tag=='reverse' else ids,res,tag=='native'
def build(n,stage,model,api,box,detailed):
    d=out(n,stage);files={};rows=[];hist=[];t=time.monotonic()
    for key,ids,res,native in policies(box,detailed):
        stamp=d/(key+'.json');fn=key+'.npz'
        if stamp.exists():
            entry=io.read(stamp);assert entry['code']==io.sha(Path(__file__)) and entry['row']['box']==int(box)
            files[fn]=entry['sha'];io.verified(d/fn,entry['sha'])
            row=entry['row']
        else:
            trip=raw(n,ids,box)
            arr,a=apply(model,api,trip,res,box,native=native)
            order=np.argsort(ids);arr['ids']=np.array(ids)
            for f in ('ids','K','E','rgb','z','conf','raw_e'):arr[f]=arr[f][order]
            archive(d,files,key,**arr)
            row=dict(scan=n,key=key,ids='-'.join(map(str,ids)),**a)
            io.put(stamp,dict(code=io.sha(Path(__file__)),sha=files[fn],row=row,hashes=trip[3]))
        files[key+'.json']=io.sha(stamp);rows.append(row)
        if not key.endswith('_std'):
            with np.load(d/(key.split('_')[0]+'_std.npz')) as a,np.load(d/fn) as f:
                np.testing.assert_array_equal(a['ids'],f['ids'])
                np.testing.assert_allclose(a['E'],f['E'])
                if res!=672:q=np.stack([cv2.resize(z,a['z'].shape[:0:-1],interpolation=cv2.INTER_AREA) for z in f['z']])
                else:
                    np.testing.assert_array_equal(a['rgb'],f['rgb']);q=f['z']
                z=a['z'];gap=abs(q-z)*1.e3
                hist.append(dict(scan=n,key=key,median=float(np.median(gap)),mean=float(gap.mean()),p95=float(np.quantile(gap,.95)),
                    frac5=float((gap>5).mean()),ratio=float(np.median(q/z))))
        table(d/'runs.csv',rows)
        if hist:table(d/'spread.csv',hist)
        print('GEOM',n,key,row['ids'],round(row['fit'],5),round(row['seconds'],3),flush=True)
    finish(n,stage,d,files,__file__,base=base.UPSTREAM_SHA,weights=base.FILES,box=box,
           detailed=detailed,elapsed=time.monotonic()-t,rows=len(rows))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--out',required=True);p.add_argument('--box',action='store_true');p.add_argument('--basic',action='store_true')
    a=p.parse_args();torch.set_num_threads(2);model,api,_=setup()
    for n in a.scan:build(n,a.out,model,api,a.box,not a.basic)
