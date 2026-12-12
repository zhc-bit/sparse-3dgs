"""R10A: exact camera calibration for paired square, full, reflected and grey contexts."""
from pathlib import Path
from unittest.mock import patch
import argparse,sys,os,time,subprocess
import numpy as np
from . import real_anchor_surface as io
from . import r4_da3_pilot as base
from .r7_mesh import NS,IDS,scoped,folder
from .r9_front import legacy
MODES=(('repeat',504,'square'),('wide',672,'full'),('low',504,'full'),
       ('grey',672,'grey'),('reflect',672,'reflect'))

def sources(n,d):
    from .dtu import HASHES
    from e1.prepare import _calibration
    import cv2
    cv2.setNumThreads(1)
    scene,old,prev=legacy(n)
    root=folder('R1')/f'data/scan{n}'
    files=HASHES[n]
    cams=io.verified(root/'cameras.npz',files[0])
    imgs={k:[] for k in ('full','grey','reflect')};K=scene['K'].copy();K[:,0,2]+=200.
    records={}
    with np.load(cams,allow_pickle=False) as data:
        for i,cid in enumerate(IDS):
            src=io.verified(root/f'image/{cid:06d}.png',files[i+1])
            k,e,_,_=_calibration(dict(camera_id=int(cid),size=[1600,1200]),data)
            e[:3,3]*=.001
            np.testing.assert_allclose(scene['extrinsics'][i],e,rtol=1.e-6,atol=1.e-6)
            np.testing.assert_allclose(K[i],k,rtol=1.e-6,atol=1.e-4)
            x=cv2.imread(str(src),cv2.IMREAD_COLOR)
            y=cv2.imread(str(scene['images'][i]),cv2.IMREAD_COLOR)
            assert x.shape==(1200,1600,3) and y.shape==(1200,1200,3)
            assert np.array_equal(x[:,200:1400],y)
            imgs['full'].append(src)
            rec=dict(full=files[i+1],crop=io.sha(scene['images'][i]),exact=True)
            for name,kind in [('grey',cv2.BORDER_CONSTANT),('reflect',cv2.BORDER_REFLECT_101)]:
                im=cv2.copyMakeBorder(y,0,0,200,200,kind,value=(128,128,128))
                path=d/(name+str(cid)+'.png')
                if not path.exists():
                    tmp=path.with_suffix('.part.png')
                    if not cv2.imwrite(str(tmp),im):raise IOError(tmp)
                    tmp.replace(path)
                assert np.array_equal(cv2.imread(str(path)),im)
                imgs[name].append(path);rec[name]=io.sha(path)
            records[cid]=rec
    configs={'square':scene,**{k:dict(scene,images=x,K=K,input_wh=[1600,1200],input_mode=k) for k,x in imgs.items()}}
    return configs,old,prev,dict(cameras=files[0],sources=records,K=K.tolist(),oldK=scene['K'].tolist(),
                                 w2c=scene['extrinsics'].tolist())

def execute(scans):
    root=folder('R10');da=folder('R4')/'da3';repo=scoped(da/'source-direct')
    revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    assert revision==base.UPSTREAM_SHA
    assert not subprocess.check_output(['git','-C',str(repo),'diff','--name-only','HEAD'],text=True).strip()
    modelroot=scoped(da/'model')
    for fn,h in base.FILES.items():io.verified(scoped(modelroot/fn),h)
    import torch
    from depth_anything_3 import api
    assert repo in Path(api.__file__).resolve().parents
    torch.manual_seed(601)
    np.random.seed(601)
    dev=torch.device('cuda')
    model=api.DepthAnything3.from_pretrained(str(modelroot),local_files_only=True,strict=True).to(dev).eval()
    for n in scans:
        d=root/'front'/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
        if (d/'sealed.json').exists():continue
        configs,old,prev,geometry=sources(n,d)
        manifest=dict(scan=n,geometry=geometry,legacy=prev['npz_sha256'],identity=prev['identity'],code=io.sha(Path(__file__)),
             torch=torch.__version__,device=torch.cuda.get_device_name(dev),upstream=revision,frames={})
        for name,res,variant in MODES:
            scene=configs[variant];method='saddle_balanced'
            src=d/(name+'.npz');note=d/(name+'.json')
            if note.exists():
                rec=io.read(note);io.verified(src,rec['data'])
                assert rec['scan']==n and rec['name']==name and rec['params']==[res,method,variant]
                assert rec['legacy']==prev['npz_sha256']
            else:
                with patch.object(base,'REF_VIEW',method),patch.object(base,'RESOLUTION',res),torch.inference_mode():
                    data,diag=base.run_forward(model,scene,1,torch,api,dev)
                assert data['depth_z'].shape==(3,res if variant=='square' else 3*res//4,res)
                rec=dict(scan=n,name=name,params=[res,method,variant],legacy=prev['npz_sha256'],diagnostic=diag,
                         code=io.sha(Path(__file__)),helper=io.sha(Path(base.__file__)))
                if name=='repeat':
                    with np.load(old) as h:
                        assert np.array_equal(h['views'],data['views'])
                        np.testing.assert_allclose(h['K_processed'],data['K_processed'],rtol=1.e-6,atol=1.e-5)
                        diff=np.abs(h['depth_z'].astype(float)-data['depth_z'])*1000
                        rec.update(identical=bool(np.array_equal(h['depth_z'],data['depth_z'])),finite_delta=int(np.isfinite(diff).sum()),
                             delta_mm=np.nanquantile(diff,[.5,.95,.99,1.]).tolist())
                io.npz_atomic(src,**data);rec['data']=io.sha(src);io.put(note,rec)
                del data
            manifest['frames'][name]=dict(identity=io.sha(note),file=rec['data'])
            diag=rec['diagnostic']
            print('PRED',n,name,*diag['processed_hw'],round(diag['forward_and_preprocess_seconds'],3),diag['peak_allocated_bytes'],rec.get('delta_mm',[]),flush=True)
        io.put(d/'sealed.json',manifest);print('SEALED',n,io.sha(d/'sealed.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    execute(p.parse_args().scan)



