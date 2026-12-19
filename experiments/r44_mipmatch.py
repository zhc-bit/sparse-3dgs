"""Mip 360 paired five-photo demonstration. Fit only, no access to evaluation photographs.
Drive original upstream MAtCha scripts and preserve exact effective commands.
"""
import argparse,os,sys,tempfile,time,struct,json,subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np,cv2,torch
from scipy.spatial.transform import Rotation
from . import r43_record as rec,r44_mipdata as data,matcha_stage as up
REPO=rec.ROOT/'sparse-round2/job-911430/src/MAtCha-official'
PLY='point_cloud/iteration_7000/point_cloud.ply'
def configure():
    env=os.environ
    env.update(GIT_OPTIONAL_LOCKS='0',PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',GRADIO_ANALYTICS_ENABLED='False',PYTHONHASHSEED='601',
        PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[1]),str(REPO),str(REPO/'2d-gaussian-splatting'),env.get('PYTHONPATH','')]),
        PATH=str(Path(sys.executable).parent)+os.pathsep+env['PATH'])
    assert rec.ROOT in Path(tempfile.gettempdir()).resolve().parents
    assert env['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.set_num_threads(2);cv2.setNumThreads(1)
def train(scene,pin):
    d=data.dest(scene)/'train';req=rec.verify(d)['request']
    assert req['lock']==pin and req['scene']==scene and req['part']=='train'
    assert len(req['views'])==5 and len(set(v['name'] for v in req['views']))==5
    assert all(v['part']=='input' and v['member'].split('/')[-2]=='images' for v in req['views'])
    return d,req['views'],rec.sha(d/'verified.json')
def sources(scene,pin):
    d,views,seal=train(scene,pin)
    src=data.base()/'input'/scene
    req=dict(train=seal,scene=scene,lock=pin,names=[v['name'] for v in views],format='five-pinhole-v1')
    if not (src/'verified.json').exists():
        cams=bytearray(struct.pack('<Q',5));ims=cams.copy()
        files=[]
        for j,v in enumerate(views):
            im=cv2.imread(str(d/v['name']),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            assert im.shape==(v['height'],v['width'],3) and im.dtype==np.uint8
            name=f'{j:06d}.png';p=src/'images'/name
            ok,buf=cv2.imencode('.png',im,[cv2.IMWRITE_PNG_COMPRESSION,1]);assert ok
            with rec.produce(p) as f:f.write(buf.tobytes())
            assert np.array_equal(cv2.imread(str(p)),im);files.append(p)
            K=np.array(v['K']);E=np.array(v['E']);cid=j+1
            x,y,z,w=Rotation.from_matrix(E[:3,:3]).as_quat()
            cams.extend(struct.pack('<iiQQ4d',cid,1,v['width'],v['height'],K[0,0],K[1,1],K[0,2],K[1,2]))
            ims.extend(struct.pack('<i7di',cid,w,x,y,z,*E[:3,3],cid)+name.encode()+b'\0'+struct.pack('<Q',0))
        for key,content in [('cameras',cams),('images',ims),('points3D',struct.pack('<Q',0))]:
            p=src/'sparse/0'/(key+'.bin')
            with rec.produce(p) as f:f.write(content)
            files.append(p)
        rec.put(src/'input.json',req);files.append(src/'input.json')
        rec.seal(src,req,files)
    rec.verify(src,req)
    assert sorted(q.name for q in (src/'images').iterdir())==[f'{i:06d}.png' for i in range(5)]
    check=data.colmap(src/'sparse/0',training_only=True)
    assert len(check)==5
    for p,v in zip(check,views):
        assert np.allclose(p['E'],v['E'],rtol=0,atol=1.e-12) and p['K']==v['K']
    return src,views
inventory=up.artifact_paths
def outputs(stage,out):
    if stage!='sfm':return inventory(stage,out)
    files=['cameras.json','sparse/0/cameras.bin','sparse/0/images.bin','sparse/0/points3D.bin','points.ply']
    files+=[f'{p}/{i:06d}.{ex}' for p,ex in [('pointmaps','json'),('images','png')] for i in range(5)]
    assert all((out/key).stat().st_size>0 for key in files)
    return {key:rec.sha(out/key) for key in files}
def call(stage,src,out):
    a=argparse.Namespace(root=rec.ROOT,repo=REPO,scene=src,out=out,model=None,stage=stage,initial_count=None,resume_from=None)
    real=subprocess.run;t=time.monotonic()
    def simple(args,*aa,**kw):
        if isinstance(args,list) and len(args)>1 and str(args[1]).endswith('.py'):
            if stage=='refine':
                i=args.index('--checkpoint_iterations')
                assert list(map(int,args[i+1:]))==list(range(1000,7000,1000))
                args=args[:i]
                assert args[args.index('--iterations')+1]=='7000' and '--use_mip_filter' in args
            rec.put(out/('actual-'+stage+'.json'),dict(argv=args))
            print('COMMAND5',stage,args,flush=True)
        return real(args,*aa,**kw)
    with patch.object(subprocess,'run',simple),patch.object(up,'artifact_paths',outputs):
        up.run(a)
    print('STAGE5',stage,out,round(time.monotonic()-t,2),flush=True)
def path(n):
    assert n in data.SCENES
    return rec.checked(data.base()/'M0'/n)
def fit(scene,pin):
    src,views=sources(scene,pin);root=path(scene)
    sfm=root/'sfm';model=root/'model'
    req=dict(scene=scene,lock=pin,source=rec.sha(src/'verified.json'),upstream=up.OFFICIAL_SHA,adapter=rec.sha(Path(up.__file__).resolve()),driver=rec.sha(Path(__file__).resolve()))
    if not (root/'verified.json').exists():
        call('sfm',src,sfm)
        pos=rec.read(sfm/'cameras.json')
        assert len(pos['cams2world'])==5
        assert [Path(k).name for k in pos['filepaths']]==[f'{j:06d}.png' for j in range(5)]
        expected=np.linalg.inv(np.array([r['E'] for r in views]))
        got=np.array(pos['cams2world'])
        error=float(abs(got-expected).max())
        print('POSE5',scene,error,flush=True)
        assert error<1e-3
        call('align',sfm,sfm)
        call('refine',sfm,model)
        files=[model/PLY,model/'cfg_args',sfm/'cameras.json']
        for stage,out in [('sfm',sfm),('align',sfm),('refine',model)]:
            files.extend([out/('round2-'+stage+'.json'),out/('actual-'+stage+'.json')])
        rec.seal(root,req,files,pose_max_abs_error=error)
    rec.verify(root,req)
    print('MODEL5',scene,'M0',rec.sha(root/'verified.json'),(model/PLY).stat().st_size,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['source','fit'])
    p.add_argument('--pin',required=True);p.add_argument('--scenes',nargs='+',choices=data.SCENES,required=True)
    a=p.parse_args();configure()
    assert len(a.pin)==64 and len(set(a.scenes))==len(a.scenes)
    for n in a.scenes:
        print('BEGIN5',n,a.action,time.time(),flush=True)
        if a.action=='source':
            d,_=sources(n,a.pin)
            print('SOURCE5',n,rec.sha(d/'verified.json'),flush=True)
        else:fit(n,a.pin)
