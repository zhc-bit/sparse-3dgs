"""29D1. Real CamI2V small pilot. Isolate one new clip per process and keep interrupted receipts."""
import argparse,sys,os,hashlib,json,time
from pathlib import Path
import numpy as np
from e1 import cami

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def scoped(p):
    p=p.resolve(strict=True)
    assert Path('/UNICOMFS/sysu_xdliang_5/VRLab').resolve() in p.parents
    return p
def go(a):
    root=scoped(Path(os.environ['R29']));r1=scoped(Path(os.environ['R1']))
    assert Path.cwd().resolve().is_relative_to(root)
    repo=scoped(r1/'external/CamI2V');ckpt=scoped(r1/'models/256_cami2v.pt')
    if a.check:
        import torch
        q={};cami._verify(repo,ckpt,q)
        print('OFFLINE',torch.__version__,torch.cuda.get_device_name(0),q['checkpoint_sha256'],cami.__file__,sha(Path(cami.__file__)),flush=True)
        return
    base=root/'29D0';lock=base/'pilot.json'
    m=json.loads(lock.read_text());assert sha(base/'qualification.csv')==m['qualify']
    assert m['seeds']==[290601,290607] and m['modes']==['ask','opposite','still','rotate'] and m['maximum']==16
    inp=scoped(base/f'scan{a.scan}'/'inputs.npz')
    assert sha(inp)==m['files'][str(a.scan)]
    with np.load(inp) as f:
        cond=str(f['modes'][a.index%4]);seed=int(f['seeds'][a.index//4])
        assert cond==m['modes'][a.index%4] and seed==m['seeds'][a.index//4]
        ref,K,C=f['reference'],f['K'],f['command'][a.index%4]
    cami._validate(ref,K,C,seed,m['scale'])
    d=root/'29D1'/f'scan{a.scan}';d.mkdir(exist_ok=True,parents=True)
    target=d/f'{seed}_{cond}'
    claim=d/(target.name+'.claim')
    identity=dict(scan=a.scan,index=a.index,condition=cond,seed=seed,input=sha(inp),pilot=sha(lock),script=sha(Path(__file__)),
          adapter=sha(Path(cami.__file__)),reference=hashlib.sha256(ref.tobytes()).hexdigest())
    if claim.exists():
        assert json.loads(claim.read_text())==identity
        status=json.loads((target/'generation.json').read_text())
        assert status['status']=='complete' and status['reference_sha256']==identity['reference']
        print('CACHED',a.scan,cond,seed,status['frames_sha256'],flush=True)
        return
    with claim.open('x') as fp:json.dump(identity,fp,sort_keys=True)
    print('BEGIN',a.scan,cond,seed,str(target),flush=True)
    frames=cami.generate(ref,K,C,repo=repo,checkpoint=ckpt,seed=seed,model_scale=m['scale'],output=target)
    status=json.loads((target/'generation.json').read_text())
    assert status['status']=='complete' and status['frames_sha256']==hashlib.sha256(frames.tobytes()).hexdigest()
    print('GENERATED',a.scan,cond,seed,status['sample_seconds'],status['peak_allocated_bytes'],status['frames_sha256'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,choices=[40,106]);p.add_argument('--index',type=int,choices=range(8))
    p.add_argument('--check',action='store_true');go(p.parse_args())
