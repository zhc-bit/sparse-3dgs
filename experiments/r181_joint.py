"""Native A100 port of the all-camera R177 paired Pile build.

Source the existing env48.sh, select one GPU and add the pinned source folders
to PYTHONPATH. J is the historical job; R is a fresh direct child of V.
Run python -Bu "$R/r181_joint.py" 24 5. Scoring is a separate process.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

ROOT = Path('/UNICOMFS/sysu_xdliang_5/VRLab')
HERE = Path(__file__).absolute()
PINS = {
    'r176_inputs': '538f89ca7324c2b48e9246a5bd91efd4cf9f9c93b6bf80f0a2b7c2cd61266e0b',
    'r177_views': 'a76ea725c5ff73d60bd636debb40645fbce292408a6b7f75e2b2edebdcdcf4fa',
    'r177_front': '4cb60c5c0cdd807efc7974303eaf361feb365de1e92d7cc68b6c73e00c4c0225',
    'r177_consensus': '3981fb07f6a22d994195912c4b8740bfa68117bfd587010e1eb5602cca75dbfd',
    'r177_motion': 'eebd4af9200e801d585e78c3939616321ffa4bab7febe042afefe458de2b2ec7',
    'r177_optics': 'f6036fcb4a14a159af34e1611951cc1b650201ec341b6f7ab1e5165296058712',
    'r177_sh': '44f72dafea5172feb0163d51b7b61d7129b4bbffbcae63bfa3f74cd2813a9325',
    'r177_appearance': '1517237ff5bde1202273920500d8ae30a2af550a017f5eff8b721ce44c3142fc',
}


def need(ok, what):
    if not ok:
        raise ValueError(str(what))


def safe(p, parent=ROOT):
    need(parent in p.parents and p.resolve() == p, p)
    return p


def engine():
    """Same one-card device check as r58_slot; leave the archived files alone."""
    j = safe(Path(os.environ['R']))
    old = safe(Path(os.environ['J']))
    need(__debug__ and Path(os.environ['V']) == ROOT and j.parent == ROOT and
         safe(HERE, j) == HERE and old == ROOT/'sparse-round48/job-26122025', 'workspace')
    import torch
    slot = os.environ['CUDA_VISIBLE_DEVICES']
    need(slot in ('0', '1') and torch.cuda.device_count() == 1 and
         'A100' in torch.cuda.get_device_name(), 'A100 worker')
    sha = lambda b: hashlib.sha256(b).hexdigest()
    src = list((old/'src').glob('*/r48_front.py'))
    path = next(p for p in src if sha(safe(p, old).read_bytes()) ==
                '2a4a40bf055f0d06ab94729504ea880c51831eb0434e4f49f3aa1f3772c2cd17')
    spec = importlib.util.spec_from_file_location('r48_front', str(path))
    source = path.read_bytes()
    key = b"os.environ['CUDA_VISIBLE_DEVICES']=='0'"
    need(source.count(key) == 1, 'slot check')
    actual = source.replace(key, b"os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1') and torch.cuda.device_count()==1")
    print('DEVICE', slot, torch.cuda.get_device_name(), 'r48_front', sha(source), sha(actual), flush=True)
    front = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = front
    exec(compile(actual, str(path), 'exec'), front.__dict__)
    import r168_pair15 as C
    need(C.P == '1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0' and
         C.A.VERSION == '3413035fa11fb1e933a5f777a8c9ec02559e688f0569fbcda0be2b4d9d5e42f4' and
         C.J == old and C.R.ROOT == ROOT, 'pinned Pile engine')
    C.A.init()
    C.k.precise()
    C.k.reset39()
    C.J = j
    os.environ['J'] = str(j)
    C.release181 = dict(driver=C.R.sha(HERE), modules=PINS, front=sha(source),
                        adapted=sha(actual), upstream=C.P, msa=C.A.VERSION, plan=front.PIN)
    return C


def run(C, d, a, event):
    import r177_front as F
    import r177_motion as M
    import r177_optics as O
    import r177_appearance as A
    R = C.R
    for name, pin in PINS.items():
        R.match(safe(Path(sys.modules[name].__file__), C.J), pin)
    n, N = a.scan, a.views
    cfg = dict(scan=n, N=N, variant=a.strategy, sources=N, strategy=a.strategy,
               steps=60*N, branch='sparse', third=False, optics='Pile', fresh=True,
               seed=601, size=[504,672], windows=[7,5], fraction=.70, fit=[48,24])
    R.put(d/'manifest.json', dict(config=cfg, release=C.release181, args=vars(a)))
    _,trip,_,g = F.read(C,n,N,a.strategy)
    ids = list(g['source'])
    need(len(ids)==N and tuple(ids)==F.ORDER[:N] and not set(ids).intersection(F.V.TEST), 'source cameras')
    R.put(d/'graph.json',g)
    event('input',ids)
    model,api,_ = C.k.setup()
    net = C.k.getnet()
    C.k.reset39()
    C.k.precise()
    event('weights')
    w,summary,peak = F.estimate(C,trip,api,model,net,d,g)
    event('front',dict(anchors=int(summary['anchors']),peak=int(peak)))
    del model,net
    u,motion = M.motion(C,n,w,steps=cfg['steps'])
    R.put(d/'motion.json',motion)
    event('motion',dict(steps=cfg['steps'],control=motion['parameters']))
    data,cache,obs = M.prep(C,n,w,trip,u,g,branch='sparse',evidence={})
    R.put(d/'observations.json',obs)
    event('measure_and_solve',dict(measured=obs['measured'],direct=obs['direct']))
    C.save(d/'targets.npz',**data)
    front = {k:C.k.rawsha(v) for k,v in w.items()}
    request = dict(config=cfg,parents={},front=front,graph=F.V.signature(g),
                   observations=R.sha(d/'observations.json'),motion=R.sha(d/'motion.json'),
                   release=C.release181,engine=C.A.PIN,upstream=C.P,weights=C.k.base.FILES,raft=C.k.SHA)
    R.put(d/'request.json',request)
    event('checkpoint')
    C.torch.cuda.empty_cache()
    field,info = O.solve(C,w,data,cache,d/'calibration',ids=ids,event=event,
                         cuda_cache_gib=a.device_gib,host_cache_gib=a.host_gib)
    R.put(d/'optics.json',info)
    event('optics')
    fd = d/'Pile'
    proof = A.build(C,w,trip,field,ids,fd,request,max_cache_gib=a.device_gib)
    event('appearance_mesh')
    count = N*504*672
    need(info['points']==count and info['source']==ids and proof['fit']['steps']==24,'solver scope')
    meta = R.read(fd/'field.json',proof['field_sha'])
    need(meta['count']==count and meta['camera_ids']==ids and meta['degree']==3,'source table')
    for name,fn in [('three','surface.ply'),('all','surface_all.ply' if N>3 else 'surface.ply')]:
        part = proof['mesh'][name]
        need(part['vertices']>0 and part['faces']>0 and part['sha']==R.sha(fd/fn),'mesh readback')
    depth = C.load(fd/'median.npz')
    need(depth['z'].shape==(N,504,672) and C.np.isfinite(depth['z']).all() and
         all(C.np.array_equal(depth[k],w[k]) for k in ('K','E')),'median grid')
    need(proof['angular']['bound']<=1.e-5 and proof['field_sha']==proof['mesh']['field'],'field identity')
    event('verified',dict(count=count,field=proof['field_sha']))
    return dict(config=cfg,front=front,motion=motion,proof=proof,parents={},points=count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scan',type=int)
    p.add_argument('views',type=int,choices=(3,5,10))
    p.add_argument('--strategy',choices=('nearest','information'),default='nearest')
    p.add_argument('--device-gib',type=float,default=16.)
    p.add_argument('--host-gib',type=float,default=40.)
    a = p.parse_args()
    need(0<=a.device_gib<=32 and 0<=a.host_gib<=60,'cache budgets')
    start = time.monotonic()
    C = engine()
    need(a.scan in C.SCANS,'DTU scan')
    d = safe(C.J/'out/R177'/f'scan{a.scan}-n{a.views}'/a.strategy/f'attempt-{time.time_ns()}',C.J)
    d.mkdir(parents=True,exist_ok=False)
    print('ATTEMPT',d,flush=True)
    cuda = C.torch.cuda
    cuda.reset_peak_memory_stats()
    with (d/'events.jsonl').open('x') as log:
        def event(name,detail=None):
            cuda.synchronize()
            entry = dict(stage=name,elapsed=time.monotonic()-start,utc_ns=time.time_ns(),
                         allocated=cuda.memory_allocated(),reserved=cuda.memory_reserved(),
                         rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,detail=detail)
            print(json.dumps(entry,allow_nan=False),file=log,flush=True)
            print('STAGE',name,round(entry['elapsed'],3),detail,flush=True)
        try:
            event('setup')
            result = run(C,d,a,event)
            event('finish')
        except BaseException:
            with (d/'failure.log').open('x') as f:
                traceback.print_exc(file=f)
            raise
    files = {f.relative_to(d).as_posix():C.R.sha(f) for f in sorted(d.rglob('*')) if f.is_file()}
    peaks = dict(allocated=cuda.max_memory_allocated(),reserved=cuda.max_memory_reserved(),
                 rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result.update(release=C.release181,engine=C.A.PIN,peaks=peaks,files=files,
                  seconds=time.monotonic()-start,device=cuda.get_device_name())
    C.R.put(d/'complete.json',result)
    print('DONE181',d,C.R.sha(d/'complete.json'),result['seconds'],peaks,flush=True)


if __name__ == '__main__':
    main()
