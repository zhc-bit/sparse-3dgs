"""Source-only replay for identifying M1 variation. Never used for timing or selection."""
import os,sys,argparse,tempfile,runpy,shutil,contextlib,inspect,hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch,cv2
from . import r42_prior as q
from .r32_sources import io,folder,SOURCES,DEV
from . import r42_pclock as policy

CASES=('base','same','reset','math1','math2','float1','float2')
class StopBeforeTrain(Exception):pass

def sdpa(math):
    if not math:return contextlib.nullcontext()
    if hasattr(torch.nn,'attention') and hasattr(torch.nn.attention,'sdpa_kernel'):
        return torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
    f=torch.backends.cuda.sdp_kernel
    opts=dict(enable_flash=False,enable_math=True,enable_mem_efficient=False)
    if 'enable_cudnn' in inspect.signature(f).parameters:opts['enable_cudnn']=False
    return f(**opts)
def cpu(t):return t.detach().cpu().contiguous().numpy()
def delta(x,y):
    assert x.shape==y.shape
    a=np.abs(x.astype('f8')-y.astype('f8'))
    assert np.isfinite(a).all()
    return dict(mean=float(a.mean()),max=float(a.max()),changed=int((a!=0).sum()))
def rng():return [q.digest(x) for x in (torch.get_rng_state(),torch.cuda.get_rng_state())]

def replay(n,tag,extended=True):
    assert n in DEV and tag.isalnum()
    root=folder('W');s=root/f'results/42C/scan{n}'
    out=root/f'results/42D/repeat/{tag}-{n}'
    assert out==out.resolve() and s==s.resolve(strict=True)
    rec=io.read(s/'M1/alignment.json')
    ref=io.verified(s/'M1/initial.npz',rec['files']['initial.npz'])
    with np.load(ref,allow_pickle=False) as f:truth={k:f[k] for k in ('disp','z')}
    repo=folder('R2')/'src/MAtCha-official'
    sfm=s/'shared'; meta=io.read(sfm/'round2-sfm.json')
    assert q.official.artifact_paths('sfm',sfm)==meta['artifacts']
    assert rec['identity']['sfm']==io.sha(sfm/'round2-sfm.json')
    req=dict(scan=n,tag=tag,expanded=extended,code=io.sha(Path(__file__)),quality=io.sha(s/'M1/alignment.json'),
          device=os.environ['CUDA_VISIBLE_DEVICES'],precision=policy.state(),reference=io.sha(ref))
    assert req['device'] in ('0','1')
    out.mkdir(parents=True,exist_ok=False)
    io.put(out/'request.json',req)
    with tempfile.TemporaryDirectory(dir=out,prefix='source-') as path:
        v=Path(path);assert v==v.resolve(strict=True) and out in v.parents
        for a in ('pointmaps','images','sparse'):shutil.copytree(sfm/a,v/a)
        for a in ('cameras.json','points.ply','round2-sfm.json'):shutil.copyfile(sfm/a,v/a)
        assert q.official.artifact_paths('sfm',v)==meta['artifacts']
        wd=v/'work';wd.mkdir()
        for name in ('configs','scripts','Depth-Anything-V2','matcha','2d-gaussian-splatting','mast3r'):
            (wd/name).symlink_to(repo/name,target_is_directory=True)
        prev=Path.cwd()
        try:
            os.chdir(wd)
            sys.path[:0]=[str(repo),str(repo/'2d-gaussian-splatting')]
            from matcha.pointmap import depthanythingv2 as mod
            from matcha.dm_trainers import charts_alignment as ca
            fit=mod.fit_depth_to_point_cloud
            q.test();q.seed();policy.choose(True);policy.check(True)
            def load(**kw):
                assert kw['encoder']=='vitl'
                m=q.setup()[0];assert not m.training and not m.model.training
                policy.check(True)
                return m
            seq=CASES if extended else CASES[:3]
            rows=[];done=[];records=[];pending=[]
            @torch.no_grad()
            def pred(model,image):
                i=len(done);info=rec['prior'][i]
                src=(image.flip(dims=(-1,))*255).int().cpu().numpy().astype(np.uint8)
                x,hw=mod.DepthAnythingV2.image2tensor(None,src,518)
                assert q.digest(image)==info['image_hash'] and q.digest(x)==info['tensor']
                assert not pending
                torch_before=torch.get_rng_state();cuda_before=torch.cuda.get_rng_state()
                for label in seq:
                    if label=='reset':
                        torch.set_rng_state(torch_before);torch.cuda.set_rng_state(cuda_before)
                    policy.check(True)
                    before=rng();math=label.startswith('math')
                    with sdpa(math),patch.object(model.model,'_process_camera_estimation',lambda feats,h,w,out:out):
                        opts=dict(extrinsics=None,intrinsics=None,export_feat_layers=[],infer_gs=False,
                                  use_ray_pose=False,ref_view_strategy='first')
                        raw=(model.model if label.startswith('float') else model.forward)(x[:,None],**opts)
                    assert 'extrinsics' not in raw and 'intrinsics' not in raw
                    z=raw['depth'].squeeze().float().clone()
                    assert tuple(z.shape)==tuple(x.shape[-2:]) and (z>0).all()
                    disp=q.invert(z,hw).clone()
                    pending.append((label,before,rng(),cpu(z),disp))
                    assert q.digest(x)==info['tensor']
                return pending[0][-1]
            @torch.no_grad()
            def measure(**kw):
                i=len(done);info=rec['prior'][i]
                j=int(kw['camera_idx']);v0=int(kw['training_cameras'].gs_cameras[j].image_name.split('.')[0])
                assert v0==SOURCES[i]==info['view'] and q.digest(kw['pts'])==info['anchor_hash']
                assert len(pending)==len(seq) and torch.equal(kw['disp'],pending[0][-1])
                maps={}
                for label,before,after,network,disp in pending:
                    d=disp.clone();f=fit(**{**kw,'disp':d});second=fit(**{**kw,'disp':disp.clone()})
                    assert torch.equal(d,disp)
                    arrays=dict(network=network,disp=cpu(disp),z=cpu(f))
                    maps[label]=arrays
                    pair={'math2':'math1','float2':'float1'}.get(label,'base')
                    diff=lambda a,b:{k:delta(a[k],t) for k,t in b.items()}
                    q0=diff(arrays,{k:v[i] for k,v in truth.items()})
                    first=diff(arrays,maps['base']);local=diff(arrays,maps[pair])
                    dup=delta(cpu(f),cpu(second))
                    records.append(dict(view=v0,label=label,rng_start=before,rng_end=after,
                       hashes={k:hashlib.sha256(u.tobytes()).hexdigest() for k,u in arrays.items()},
                       to_frozen=q0,to_first=first,to_matched=local,second_fit=dup,against=pair))
                    row=dict(scan=n,view=v0,mode=label,rng=int(before!=after),raw=local['network']['mean'],
                          disp=local['disp']['mean'],zmm=1000*local['z']['mean'],fit2=1000*dup['max'],
                          base_raw=first['network']['mean'],old_disp=q0['disp']['mean'],old_mm=1000*q0['z']['mean'],
                          old_max=1000*q0['z']['max'])
                    rows.append(row)
                    print('REPEAT42',n,v0,label,row['rng'],*[round(row[k],9) for k in ('raw','disp','zmm','fit2','old_disp','old_mm')],flush=True)
                    if label=='base':first_depth=f
                pending.clear();done.append(v0)
                return first_depth
            def abort(*args,**kw):
                assert done==list(SOURCES) and not pending
                raise StopBeforeTrain()
            cmd=[str(repo/'scripts/align_charts.py'),'--source_path',str(v),'--mast3r_scene',str(v),'--output_path',str(v)]
            with patch.object(sys,'argv',cmd),patch.object(mod,'load_model',load),patch.object(mod,'apply_depthanything',pred),patch.object(mod,'fit_depth_to_point_cloud',measure),patch.object(ca,'align_charts_in_parallel',abort):
                try:runpy.run_path(cmd[0],run_name='__main__')
                except StopBeforeTrain:pass
                else:raise AssertionError('alignment entry not intercepted')
            assert len(rows)==len(records)==3*len(seq)
        finally:os.chdir(prev)
    q.table(out/'checks.csv',rows)
    io.put(out/'verified.json',dict(request=req,records=records,table=io.sha(out/'checks.csv')))
    print('READOUT42',n,tag,len(rows),io.sha(out/'verified.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('n',type=int,choices=DEV)
    p.add_argument('tag');p.add_argument('--short',action='store_true')
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1)
    replay(a.n,a.tag,not a.short)
