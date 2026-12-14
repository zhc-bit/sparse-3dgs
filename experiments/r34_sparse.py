"""Dataset-only adapter and cross-kernel audit for the pinned, unmodified Sparse2DGS code.
The parent has no third-party modules from this checkout on its import path.
"""
from .r34_photo import *
from scipy.spatial.transform import Rotation
import codecs,collections,pickle,subprocess,sys,os,shutil,zipfile,pickletools,types
from plyfile import PlyData,PlyElement
SHA='af15587eb186ca7ab12a2cf795775fa0f473f25d'
CKPT='MVS/CLMVSNet/pretrained_model/model.ckpt'

def convert(p,dst):
    # Only the pinned commit, explicit legacy tensor functions and one NumPy scalar tag.
    # No arbitrary Python module imports from pickle. Re-export exclusively tensor data.
    allowed={('numpy.core.multiarray','scalar'):np.core.multiarray.scalar,('numpy','dtype'):np.dtype,
        ('_codecs','encode'):codecs.encode,('collections','OrderedDict'):collections.OrderedDict,
        ('torch._utils','_rebuild_tensor_v2'):torch._utils._rebuild_tensor_v2,
        ('torch','FloatStorage'):torch.FloatStorage,('torch','LongStorage'):torch.LongStorage}
    class Legacy(pickle.Unpickler):
        def find_class(self,m,s):
            if (m,s) not in allowed:raise pickle.UnpicklingError((m,s))
            return allowed[m,s]
    mod=types.ModuleType('tensor_only_legacy')
    mod.Unpickler=Legacy
    with zipfile.ZipFile(p) as f:
        data,=[k for k in f.namelist() if k.endswith('/data.pkl')]
        for op,val,_ in pickletools.genops(f.read(data)):
            if op.name=='GLOBAL':assert tuple(val.split()) in allowed,val
            if op.name in ('STACK_GLOBAL','EXT1','EXT2','EXT4'):raise ValueError(op)
    data=torch.load(p,map_location='cpu',pickle_module=mod,weights_only=False)
    t=dict(data['model'])
    assert t and all(type(k)==str and torch.is_tensor(x) and torch.isfinite(x).all() for k,x in t.items())
    torch.save(dict(model=t),dst)
    test=torch.load(dst,weights_only=True,map_location='cpu')['model']
    assert test.keys()==t.keys() and all(torch.equal(t[k],test[k]) and t[k].dtype==test[k].dtype for k in t)
    print('TENSOR_ONLY',len(t),sum(x.numel() for x in t.values()),io.sha(p),io.sha(dst),flush=True)
    return len(t)
def setup(root,d):
    repo=scoped(root/'upstream');ops=scoped(root/'cudaops')
    git=lambda *a:subprocess.check_output(['git','-C',str(repo),*a],text=True).strip()
    assert git('rev-parse','HEAD')==SHA and git('status','--porcelain')==''
    path=scoped(repo/CKPT)
    assert path.stat().st_size==11286773 and git('hash-object',CKPT)==git('rev-parse','HEAD:'+CKPT)
    ext,=list((ops/'diff_surfel_rasterization').glob('_C*.so'))
    hh=io.sha(ext)
    assert any(l.split()[0]==hh and l.split()[1].lstrip('./')==ext.relative_to(ops).as_posix()
        for l in (root/'ops.sha256').read_text().splitlines())
    dst=d/'model_clmvsnet.ckpt';count=convert(path,dst)
    facts=dict(commit=SHA,checkpoint=io.sha(path),tensors=count,repacked=io.sha(dst),extension=hh,
           cfg=io.sha(repo/'MVS/config.yaml'),train=io.sha(repo/'train.py'))
    return facts
def adapt(n,d):
    (K,E,paths,hs),(h,b),proof=original34(n,True)
    assert (h,b)==(1164,1552) and len(paths)==3 and tuple(SOURCES)==(22,25,28)
    src=d/'DTU_Sparse'/f'scan{n}'
    col=src/'sparse/0';im=src/'images'
    for p in (col,im):p.mkdir(exist_ok=True,parents=True)
    cams=[];images=[];names=[]
    f=lambda v:' '.join(format(float(x),'.17g') for x in v)
    for j,(vid,k,e,path,key) in enumerate(zip(SOURCES,K,E,paths,hs),1):
        name=f'{vid:06d}';names.append(name)
        shutil.copyfile(io.verified(scoped(Path(path)),key),im/(name+'.png'))
        io.verified(im/(name+'.png'),key)
        assert abs(k[0,2]-b/2)<.001 and abs(k[1,2]-h/2)<.001
        cams.append(f'{j} PINHOLE {b} {h} '+f([k[0,0],k[1,1],k[0,2],k[1,2]]))
        q=Rotation.from_matrix(e[:3,:3]).as_quat()[[3,0,1,2]]
        images.append(str(j)+' '+f(q)+' '+f(e[:3,3])+f' {j} {name}.png\n')
        (src/f'cam_{name}.txt').write_text('\n'.join(map(f,[*k,*e]))+'\n0.425 0.935\n')
    (col/'cameras.txt').write_text('\n'.join(cams)+'\n')
    (col/'images.txt').write_text('\n'.join(images)+'\n')
    fields=[(x,'f4') for x in 'x y z nx ny nz'.split()]+[(x,'u1') for x in 'red green blue'.split()]
    PlyData([PlyElement.describe(np.empty(0,dtype=fields),'vertex')]).write(str(col/'points3D.ply'))
    np.savez(d/'protocol.npz',K=np.diag([768/b,576/h,1.])@K,E=E,names=np.asarray(names))
    return hs,proof
def audit(n,d):
    from .r32_paired import depth32
    precise()
    with np.load(d/'s2.npz',allow_pickle=False) as f:
        G=tuple(T(f[j]) for j in 'XQSCA')
    count=len(G[0]);token=digest(G)
    assert count==3*576*768
    assert [tuple(x.shape) for x in G]==[(count,x) for x in [3,4,2,3,1]]
    assert G[2].min()>0 and G[4].max()<=1 and G[4].min()>=0
    rows=[]
    with np.load(d/'protocol.npz',allow_pickle=False) as p,np.load(d/'prior.npz',allow_pickle=False) as w:
        np.testing.assert_allclose(p['K'],w['K'],atol=.0004,rtol=.000001)
        np.testing.assert_allclose(p['E'],w['E'],atol=.000003,rtol=0.)
        assert np.all(np.isfinite(w['z'])) and w['z'].shape==(3,576,768)
        rgb=w['rgb']
        for i,(v,k,e) in enumerate(zip(SOURCES,p['K'],p['E'])):
            r=render(calibration(k,e,576,768),*G)
            with np.load(d/f'replay{i}.npz',allow_pickle=False) as g:
                rec=dict(scan=n,view=v,psnr=-10*np.log10(float((r['rgb']-T(rgb[i])).square().mean())),
                         coverage=float((r['alpha']>=.5).float().mean()))
                for key,a in [('z',depth32(r)),('rgb',r['rgb']),('alpha',r['alpha'])]:
                    delta=(T(g[key])-a).abs()
                    rec['max_'+key]=float(delta.max());rec['mean_'+key]=float(delta.mean())
                    assert torch.isfinite(delta).all()
                rows.append(rec)
    table(d/'replay.csv',rows)
    print('REPLAY',n,len(G[0]),{k:max(q[k] for q in rows) for k in rows[0] if k.startswith('max')},flush=True)
    return dict(count=count,digest=token)
def run(n,tag):
    if (scene(n,tag)/'sealed.json').exists():
        d,q,_=receipt(n,tag)
        for name,h in q['files'].items():io.verified(scoped(d/name),h)
        return
    root=scoped(home()/'competitor')
    d=out(n,tag);tic=time.monotonic()
    if (d/'model').exists():raise RuntimeError('retain interrupted run; use a fresh output name')
    torch.set_num_threads(1)
    facts=setup(root,d);hs,proof=adapt(n,d)
    worker=scoped(Path(__file__).with_name('r34_sworker.py').resolve())
    env=dict(os.environ,HOME=str(root/'home'),XDG_CACHE_HOME=str(root/'cache'),
        XDG_CONFIG_HOME=str(root/'home/config'),CUDA_CACHE_PATH=str(root/'cache/cuda'),
        PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'cache/mpl'),
        TMPDIR=str(root/'tmp'),TMP=str(root/'tmp'),TEMP=str(root/'tmp'),OMP_NUM_THREADS='1',
        PYTHONPATH=str(root/'cudaops')+':'+str(root/'upstream'))
    log=home()/'logs'/f'{tag}-{n}-learn.log'
    cmd=[sys.executable,'-B','-u',str(worker),str(n),str(root),facts['repacked'],facts['extension']]
    io.put(d/'start.json',dict(cmd=cmd,source=hs,commit=SHA,worker=io.sha(worker),facts=facts,created=time.time()))
    print('RUN',n,cmd,flush=True)
    with log.open('ab') as fp:
        p=subprocess.run(cmd,cwd=d,env=env,stdout=fp,stderr=subprocess.STDOUT)
    print('TRAIN',n,p.returncode,round(time.monotonic()-tic,2),flush=True)
    if p.returncode:raise RuntimeError(str(log))
    with torch.no_grad():state=audit(n,d)
    from plyfile import PlyData
    ply=d/'model/point_cloud/iteration_7000/point_cloud.ply'
    assert PlyData.read(str(ply))['vertex'].count==state['count']
    files={x.relative_to(d).as_posix():io.sha(scoped(x)) for x in sorted(d.rglob('*')) if x.is_file()}
    finish(n,tag,d,files,__file__,type='sparse',states={'s2':state},arms=['s2'],photos=hs,proof=proof,
        vendor=facts,worker=io.sha(worker),log=io.sha(log),seconds=time.monotonic()-tic)
    print('DONE',n,round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--out',required=True);a=p.parse_args()
    for n in a.scan:run(n,a.out)