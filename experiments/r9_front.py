"""Round 9. Frontal prediction cache, three pinned images and no evaluation data.
Load one DA3 model per GPU, atomically commit every view-set and provenance.
"""
from pathlib import Path
from unittest.mock import patch
import argparse,sys,os,time,subprocess
import numpy as np
from . import real_anchor_surface as io
from . import r4_da3_pilot as base
from .r7_mesh import NS,IDS,scoped,folder
MODES=(('replay',504,'saddle_balanced'),('mid',756,'saddle_balanced'),('high',1008,'saddle_balanced'),
       ('first',504,'first'),('middle',504,'middle'))
def legacy(n):
    d=folder('R4')/f'da3/pilot/scan{n}'
    rec=io.read(d/'primary.json')
    x=rec['identity'];assert x['views']==list(IDS) and x['scan']==n
    assert x['upstream_sha']==base.UPSTREAM_SHA and x['model_revision']==base.MODEL_REV
    assert x['model_files']==base.FILES and x['resolution']==504 and x['reference_view']=='saddle_balanced'
    scene=base.load_scene(folder('R3'),n)
    io.verified(scene['manifest'],x['input_manifest_sha256'])
    for p,h in zip(scene['images'],x['image_sha256']):io.verified(p,h)
    p=io.verified(d/'primary.npz',rec['npz_sha256'])
    return scene,p,rec
def execute(scans):
    root=folder('R9');da=folder('R4')/'da3';repo=scoped(da/'source-direct')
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
        scene,old,prev=legacy(n)
        manifest=dict(scan=n,legacy=prev['npz_sha256'],identity=prev['identity'],code=io.sha(Path(__file__)),
             torch=torch.__version__,device=torch.cuda.get_device_name(dev),upstream=revision,frames={})
        for name,res,method in MODES:
            src=d/(name+'.npz');note=d/(name+'.json')
            if note.exists():
                rec=io.read(note);io.verified(src,rec['data'])
                assert rec['scan']==n and rec['name']==name and rec['params']==[res,method]
                assert rec['legacy']==prev['npz_sha256']
            else:
                with patch.object(base,'REF_VIEW',method),patch.object(base,'RESOLUTION',res),torch.inference_mode():
                    data,diag=base.run_forward(model,scene,1,torch,api,dev)
                assert data['depth_z'].shape==(3,res,res)
                rec=dict(scan=n,name=name,params=[res,method],legacy=prev['npz_sha256'],diagnostic=diag,
                         code=io.sha(Path(__file__)),helper=io.sha(Path(base.__file__)))
                if name=='replay':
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

