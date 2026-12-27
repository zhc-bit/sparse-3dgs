"""Use exactly one of the two assigned A100 slots per worker on the new job.
Apply explicit device-only adaptations to the front end and the scoring router.
No file is overwritten. Log both versions and the real assignment explicitly."""
import os,sys,hashlib,importlib.util,runpy
from pathlib import Path
def sha(b):return hashlib.sha256(b).hexdigest()
def launch():
    import torch
    root=Path(os.environ['J']).resolve()/'src'
    assert __debug__ and root.is_relative_to(Path('/UNICOMFS/sysu_xdliang_5/VRLab'))
    _,slot,script,pin,*args=sys.argv
    assert slot in ('0','1') and os.environ['CUDA_VISIBLE_DEVICES']==slot
    assert torch.cuda.device_count()==1 and torch.cuda.current_device()==0
    assert 'A100' in torch.cuda.get_device_name(0)
    p=Path(script).resolve()
    assert p.is_relative_to(root) and p.suffix=='.py' and sha(p.read_bytes())==pin
    sys.path.insert(0,str(p.parent))
    spec=importlib.util.find_spec('r48_front');path=Path(spec.origin).resolve()
    assert path.is_relative_to(root)
    src=path.read_bytes()
    assert sha(src)=='2a4a40bf055f0d06ab94729504ea880c51831eb0434e4f49f3aa1f3772c2cd17',sha(src)
    before=b"assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'"
    after=before.replace(b"=='0'",b" in ('0','1') and torch.cuda.device_count()==1")
    assert src.count(before)==1
    data=src.replace(before,after)
    print('DEVICE',slot,torch.cuda.get_device_name(),repr(torch.cuda.get_device_properties(0)),
           'script',p.name,pin,'original_front',sha(src),'slot_front',sha(data),'adapter',sha(Path(__file__).read_bytes()),flush=True)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    exec(compile(data,str(path),'exec'),module.__dict__)
    spec=importlib.util.find_spec('r48_score');path=Path(spec.origin).resolve()
    assert path.is_relative_to(root)
    src=path.read_bytes()
    assert sha(src)=='70ec50da5fcec9be8405a91ab7083734845b7d9c02040e50711d479bd24df6b1'
    guard=b"E.GPU=='0'";router=b"E.PART={'0':tuple(records)}"
    assert src.count(guard)==src.count(router)==1
    data=src.replace(guard,b"E.GPU in ('0','1') and E.GPU==os.environ['CUDA_VISIBLE_DEVICES']").replace(router,b"E.PART={E.GPU:tuple(records)}")
    print('EVAL_ROUTE',slot,sha(src),sha(data),flush=True)
    score=importlib.util.module_from_spec(spec);sys.modules[spec.name]=score
    exec(compile(data,str(path),'exec'),score.__dict__)
    assert score.E.GPU==slot
    sys.argv=[str(p),*args]
    runpy.run_path(str(p),run_name='__main__')
if __name__=='__main__':launch()
