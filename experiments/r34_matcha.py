"""R34M. Use unaltered original sensor RGB for the pinned official MAtCha stages.
All upstream code is read-only. The second initializer uses the existing count-only adapter.
"""
from .r34_photo import *
from e1.prepare import _read
from . import matcha_stage as official
from e1.io import write_json
from pathlib import Path
import os,sys,subprocess,shutil,json
from datetime import datetime,timezone
from scipy.spatial.transform import Rotation
from tempfile import mkdtemp

def prepare(n,root):
    d=root/'input'
    K,E,files,hs=sensor(n,SOURCES)
    if not d.exists():
        p=Path(mkdtemp(prefix='input-pending-',dir=root));(p/'images').mkdir()
        fields={};views=[]
        for i,(v,k,e,f,h) in enumerate(zip(SOURCES,K,E,files,hs[1:])):
            f=io.verified(scoped(Path(f)),h);image=_read(f,3)
            assert image.shape==(1200,1600,3)
            target=p/'images'/f.name;shutil.copyfile(f,target);io.verified(target,h)
            P=np.eye(4);P[:3]=k@e[:3]
            fields['world_mat_'+str(i)]=P;fields['scale_mat_'+str(i)]=np.eye(4)
            views.append(dict(view=v,filename=f.name,K_input=k,world_to_camera_m=e,crop=[0,0,1600,1200]))
        np.savez(p/'cameras.npz',**fields)
        outputs={q.relative_to(p).as_posix():io.sha(q) for q in [p/'cameras.npz',*sorted((p/'images').glob('*.png'))]}
        write_json(p/'input.json',dict(views=views,inputs=hs,outputs=outputs,coordinate_unit='metres',
             camera_convention='opencv',raw_sensor=True,scan=n))
        p.rename(d)
    note=io.read(d/'input.json');assert note['raw_sensor'] and note['inputs']==hs and note['scan']==n
    assert len(note['outputs'])==4
    for f,h in note['outputs'].items():io.verified(scoped(d/f),h)
    return K,E,files,hs

def measure(n,d,trip):
    K,E,paths,hs=trip;q=d/'native';cal=q/'sparse/0'
    rows=[x.split() for x in (cal/'cameras.txt').read_text().splitlines() if 'PINHOLE' in x]
    lenses={int(x[0]):x for x in rows}
    images={int(s[9][:-4]):s for s in [x.split() for x in (cal/'images.txt').read_text().splitlines() if x.endswith('.png')]}
    assert set(images)==set(SOURCES) and len(lenses)==3
    output=[]
    for j,(v,k,e,p) in enumerate(zip(SOURCES,K,E,paths)):
        data=images[v];lens=lenses[int(data[8])]
        r=Rotation.from_quat(list(map(float,[*data[2:5],data[1]]))).as_matrix()
        t=np.array(data[5:8],dtype=float)
        pose=max(float(abs(r-e[:3,:3]).max()),float(abs(t-e[:3,3]).max()))
        assert pose<1.e-6,pose
        file=q/'images'/f'{v:06d}.png';dest=_read(scoped(file),3)
        h,w=dest.shape[:2];assert (w,h)==tuple(map(int,lens[2:4]))
        fx,fy,cx,cy=map(float,lens[4:]);L=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        mx,my=cv2.initUndistortRectifyMap(k,np.zeros(4),None,L,(w,h),cv2.CV_32FC1)
        src=_read(scoped(Path(p)),3)
        rec=cv2.remap(src,mx,my,interpolation=cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE)
        error=abs(rec.astype('i2')-dest.astype('i2'))
        inside=(mx>=0)&(mx<=1599)&(my>=0)&(my<=1199)
        x,y=np.meshgrid(np.arange(1600),np.arange(1200))
        u=(x-k[0,2])*fx/k[0,0]+cx;z=(y-k[1,2])*fy/k[1,1]+cy
        support=(u>=0)&(u<w)&(z>=0)&(z<h)
        assert float(error.mean())<1.,(n,v,error.mean())
        output.append(dict(scan=n,source=v,width=w,height=h,raw_support=float(support.mean()),
           inside=float(inside.mean()),mae=float(error.mean()),pose=pose,fx=fx,fy=fy,cx=cx,cy=cy,
           image=io.sha(file),raw=hs[1+j]))
        print('SENSOR',n,v,w,h,round(float(support.mean()),5),round(float(error.mean()),5),flush=True)
    table(d/'resolved.csv',output)
def identification(n,tag):
    root=base=scoped(home()/tag/f'scan{n}');front=root/'native'
    align=io.read(scoped(front/'round2-align.json'))
    assert align['fingerprint']['official']==official.OFFICIAL_SHA
    charts=io.sha(scoped(front/'charts_data.npz'));cameras=io.sha(scoped(front/'cameras.json'))
    assert charts==align['artifacts']['charts_data.npz']

    pairs={};file='point_cloud/iteration_7000/point_cloud.ply';info={}
    for path,k in [(root,'native'),(base,'shared_native')]:
        model=path/'models'/k;mesh=path/'final_meshes'/k
        rec=io.read(scoped(model/'round2-refine.json'));fp=rec['fingerprint']
        assert fp['charts']==charts and fp['cameras']==cameras
        assert fp['initial_count']==(100000 if k=='shared_native' else None)
        assert fp['official']==official.OFFICIAL_SHA and fp['adapter']==io.sha(Path(official.__file__))
        chk=io.verified(scoped(model/file),rec['artifacts'][file])
        cmd=next(x['argv'] for x in map(json.loads,(model/'round2-refine.jsonl').read_text().splitlines()) if 'argv' in x)
        assert cmd[1].endswith('train_with_charts.py') and cmd[cmd.index('--iterations')+1]=='7000'
        assert '--use_mip_filter' in cmd
        meta=io.read(scoped(mesh/'round2-mesh.json'));fn='tetra_mesh_binary_search_7.ply'
        src=io.verified(scoped(mesh/fn),meta['artifacts'][fn])
        assert meta['fingerprint']['cloud']==rec['artifacts'][file]
        assert meta['fingerprint']['official']==official.OFFICIAL_SHA
        config=scoped(model/'cfg_args')
        data=dict(path=str(src),sha=meta['artifacts'][fn],ckpt=rec['artifacts'][file],config=io.sha(config),name=k,steps=7000)
        with chk.open('rb') as f:
            number=int(next(l for l in f if l.startswith(b'element vertex ')).split()[-1])
        info[k]=dict(**data,count=number,command=cmd,charts=charts,cameras=cameras,initial=fp['initial_count'],
               recipe=io.sha(model/'round2-refine.json'),mesh_recipe=io.sha(mesh/'round2-mesh.json'))
        pairs[k]=data
    assert set(info)=={'native','shared_native'}
    assert info['native']['command'][6:]==info['shared_native']['command'][6:]
    return root,info


def run(n,tag):
    start=time.monotonic()
    if (scene(n,tag)/'sealed.json').exists():
        root,q,h=receipt(n,tag)
        assert q['models']==identification(n,tag)[1]
        for p,v in q['files'].items():io.verified(scoped(root/p),v)
        return
    d=out(n,tag);base=home().parents[1];assert base==Path('/UNICOMFS/sysu_xdliang_5/VRLab')
    repo=scoped(folder('R2')/'src/MAtCha-official')
    os.environ.update(GIT_OPTIONAL_LOCKS='0',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',PYTHONPATH=os.pathsep.join([os.getcwd(),str(repo),
        str(repo/'2d-gaussian-splatting')]),PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH'])
    rates=[]
    def call(stage,src,target,key,extra=()):
        cmd=[sys.executable,'-B','-u','-m','experiments.matcha_stage',stage,'--root',str(base),'--repo',str(repo),
              '--scene',str(src),'--out',str(target),*map(str,extra)]
        f=home()/'logs'/f'{tag}-{n}-{key}-{stage}.log';t=time.monotonic()
        print('RUN',n,key,stage,datetime.now(timezone.utc).isoformat(),flush=True)
        with f.open('ab') as log:p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        sec=time.monotonic()-t
        with (d/'attempts.jsonl').open('a') as w:
            w.write(json.dumps(dict(argv=cmd,rc=p.returncode,log=str(f),duration=sec,utc=datetime.now(timezone.utc).isoformat()))+'\n')
        if p.returncode:print(f.read_text(errors='replace')[-1400:],flush=True);raise RuntimeError((stage,p.returncode))
        rates.append(dict(scan=n,stage=stage,key=key,seconds=sec,log=f.name))
        table(d/'stages_time.csv',rates)
        print('END',n,key,stage,round(sec,2),flush=True)
    trip=prepare(n,d);front=d/'native'
    call('sfm',d/'input',front,'common');measure(n,d,trip)
    call('align',front,front,'common')
    for key in ('native','shared_native'):
        model=d/'models'/key;mesh=d/'final_meshes'/key
        call('refine',front,model,key,() if key=='native' else ['--initial-count','100000'])
        call('mesh',front,mesh,key,['--model',model])
    root,info=identification(n,tag)
    bank={'native':info['native'],'shared':info['shared_native']}
    files={f.relative_to(d).as_posix():io.sha(f) for f in [d/'input/input.json',front/'round2-sfm.json',
        front/'round2-align.json',front/'charts_data.npz',front/'cameras.json',d/'attempts.jsonl']}
    for key in info:
        for f in [d/'models'/key/'point_cloud/iteration_7000/point_cloud.ply',d/'models'/key/'cfg_args',
                   d/'models'/key/'round2-refine.json',d/'final_meshes'/key/'round2-mesh.json',Path(info[key]['path'])]:
            files[f.relative_to(d).as_posix()]=io.sha(f)
    finish(n,tag,d,files,__file__,models=info,bank=bank,raw=trip[-1],arms=list(bank),seconds=time.monotonic()-start)
    print('DONE',n,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--out',required=True);a=p.parse_args()
    cv2.setNumThreads(1)
    for n in a.scan:run(n,a.out)