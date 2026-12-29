"""Independent R174 same-forward repeatability check, never part of an author run.
Use one original first-step forward for scan40. Call the same compiled rasterizer
backward 4 times with the exact same arguments and no optimizer steps. Compare to
the first result, verify argument digests before and after and unchanged RNG.
Run after the official queue under its GPU lock. Exports V J DP Q CAP required.
"""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import time

CAP = 'e0d4b31a21d8c17324545da67b21ae01d44b56e0c6b713432ad2e5416af4b3db'
BWD = '33542480e6b58d530a323a0e8cee53874024cbafe415ca68ebdb47ec98b851db'
WRAPPER = 'a41eb7784070a8d124e0bf8111a72198643feea4e08a8a2495c344a2532c6c9a'
FIELDS = ('mean2d','mean2d_abs','color','opacity','mean3d','cov3d','sh','scaling','rotation','other_map')
SCRIPT = Path(__file__).absolute()


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def delta(a, b):
    import torch
    need(a.shape == b.shape and a.dtype == b.dtype == torch.float32, 'unexpected gradient shape or type')
    need(torch.isfinite(a).all() and torch.isfinite(b).all(), 'nonfinite at first backward')
    x, y = a.contiguous().reshape(-1), b.contiguous().reshape(-1)
    diff = (x.double()-y.double()).abs()
    return dict(elements=a.numel(), different=int((x != y).sum()),
                different_bits=int((x.view(torch.int32) != y.view(torch.int32)).sum()),
                opposite_sign=int(((x.sign()*y.sign()) < 0).sum()),
                maximum=float(diff.max()) if diff.numel() else 0., l1_sum=float(diff.sum()))


def repeats(fn, args, digest, rng):
    import torch
    args_id, rng_id = digest(args), rng()
    ref, rows = None, []
    for rep in range(4):
        with torch.no_grad():
            out = fn(*args)
            need(len(out) == len(FIELDS), 'unrecognized extension')
            need(digest(args) == args_id and rng() == rng_id, 'arguments or RNG changed')
            if ref is None:
                ref = tuple(x.detach().clone() for x in out)
            d = {k: delta(a, b) for k,a,b in zip(FIELDS,ref,out)}
            rows.append(dict(index=rep, out=digest(out), fields=d))
            if rep == 0:
                need(all(v['different_bits']==0 for v in d.values()), 'self comparison')
            del out
    return dict(inputs=args_id, rng=rng_id, samples=rows)


def inject(src):
    anchor = '        loss.backward()\n'
    need(src.count(anchor) == 1, 'loss anchor')
    return src.replace(anchor, '        _only_once(locals())\n        return\n')


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--verify',action='store_true')
    options = a.parse_args()
    v, j, path = [Path(os.environ[k]) for k in ('V','J','CAP')]
    need(v.name == 'VRLab' and v.is_absolute() and v.resolve() == v and j.parent == v
         and j in path.parents and path.resolve() == path and j in SCRIPT.parents
         and SCRIPT.resolve()==SCRIPT and sha(path)==CAP, 'job or capture code')
    spec=importlib.util.spec_from_file_location('capture',path)
    c=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    root,dp,q,m=c.configure()
    src=j/'data/small_overlap/scan40'
    need(root==j and src.resolve()==src,'source')
    inputs=q.verify_data(src,40)
    ext=dp/'submodules/diff-plane-rasterization'
    need(sha(c.safe(ext/'cuda_rasterizer/backward.cu',dp))==BWD and
         sha(c.safe(ext/'diff_plane_rasterization/__init__.py',dp))==WRAPPER, 'extension sources')
    code=compile(inject((dp/'train.py').read_text(encoding='utf8')),str(dp/'train.py'),'exec')
    print('PROBE_INPUT',sha(SCRIPT),inputs,flush=True)
    if options.verify:
        return
    import fcntl
    with c.safe(j/'logs/r173.lock',j).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        wd=c.safe(j/'out/R174/repeat40'/str(time.time_ns()),j)
        wd.mkdir(parents=True)
        sys.path.insert(0,str(dp))
        os.chdir(dp)
        sys.argv=[str(dp/'train.py'), *q.train_options(src,wd/'model')]
        record=dict(probe=sha(SCRIPT),start=time.time(),source=inputs,commit=q.DP_PIN,
                    argv=sys.argv,output=str(wd),scope='scan40 first backward only')
        q.save(wd/'start.json',record)

        def observe(d):
            import torch
            import numpy as np
            import diff_plane_rasterization as dr
            need(d['iteration']==1 and torch.initial_seed()==0 and not d['gaussians'].optimizer.state,'step')
            so=c.safe(Path(dr._C.__file__).resolve(),j)
            py=c.safe(Path(dr.__file__).resolve(),j)
            need(sha(py)==WRAPPER,'loaded extension wrapper')
            record.update(extension=sha(so),extension_path=str(so),torch=torch.__version__,
                          device=torch.cuda.get_device_name(), view=d['viewpoint_cam'].image_name,
                          points=len(d['gaussians']._xyz),loss=float(d['loss'].detach()),
                          l1=float(d['Ll1'].detach()),image=c.state_hash(d['image'].detach()))
            def rng():
                return c.state_hash(c.rng_state(torch,np))
            call=dr._C.rasterize_gaussians_backward
            def wrapped(*args):
                need('result' not in record,'multiple rasterizers')
                record['result']=repeats(call,args,c.state_hash,rng)
                raise ProbeComplete
            dr._C.rasterize_gaussians_backward=wrapped
            try:
                d['loss'].backward()
            finally:
                dr._C.rasterize_gaussians_backward=call
            raise ValueError('rasterizer not called')

        class ProbeComplete(Exception):
            pass
        ns=dict(__file__=str(dp/'train.py'),__name__='__main__',_only_once=observe)
        try:
            exec(code,ns)
            raise ValueError('unexpected return from training')
        except ProbeComplete:
            need(len(record['result']['samples'])==4,'incomplete')
            record['end']=time.time()
            q.save(wd/'complete.json',record)
            print('REPEAT40',wd,record['view'],record['points'],record['l1'],record['loss'])
            for sample in record['result']['samples']:
                f=sample['fields']
                print('BACKWARD',sample['index'],'value_diff',sum(x['different'] for x in f.values()),
                      'xyz',f['mean3d']['different'],f['mean3d']['maximum'],
                      'opacity',f['opacity']['different'],f['opacity']['maximum'])
        except BaseException as ex:
            q.save(wd/'failure.json',dict(error=repr(ex),time=time.time()))
            raise


if __name__ == '__main__':
    main()
