"""R174 exploratory within-update observations on a private replay of a D1 rolling snapshot.

No scores, modifications to author checkout or original runs. Source run.env
and export Q, CAP, J, V, DP. Pass a single scan, e.g. 122. --verify checks
source and software without requiring an existing D1 run. Under the GPU lock
replay the last completed structural update before the first fault (or 9900).
Keep all intervening updates, including those with no visible disturbance.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

FILE = Path(__file__).absolute()
CAP = 'e0d4b31a21d8c17324545da67b21ae01d44b56e0c6b713432ad2e5416af4b3db'
ORDER = ('before', 'decay', 'clone', 'split', 'cull', 'optimizer')


def need(condition, what):
    if not condition:
        raise ValueError(str(what))


def install(src):
    anchor = '            if args.opacity_decay and iteration > opt.densify_from_iter and iteration < args.opacity_decay_end_iter:'
    need(src.count(anchor)==1,'opacity anchor')
    end = '            _obs.finish(locals())\n'
    need(src.count(end)==1,'termination anchor')
    src = src.replace(anchor, '            _obs.probe(locals(), render)\n'+anchor)
    return src.replace(end,end+'            if _obs.observed:\n                return\n')


def choose(first, snapshots):
    limit = first if first is not None else 10000
    need(0 < limit <= 10000, 'bad failure step')
    target = (limit-1)//100*100
    valid = [x for x in snapshots if x['step'] < target]
    need(target > 500 and valid, 'no earlier rolling checkpoint')
    closest = max(valid, key=lambda x:x['step'])
    need(closest['step'] == ((target-1)//250)*250,'missing closest checkpoint')
    return closest, target


def select(j, n, c, q):
    base = c.safe(j/f'out/D1/scan{n}', j)
    sealed = c.safe(base/'complete.json',base)
    info = json.loads(sealed.read_text())
    need(info['scan']==n and info['mode']=='D1' and info['commit']==q.DP_PIN and
         info['source']==q.SCANS[str(n)] and info['monitor']==q.MONITOR and
         info['queue']==c.QUEUE and info['r174']['sha256']==CAP and
         info['trace']['steps']==10000 and info['status']=='exported_unscored','D1 identity')
    wd = c.safe(Path(info['attempt']), base)
    log = c.safe(wd/'events.jsonl',wd)
    ref, slots, errors = {}, {}, []
    with log.open() as f:
        for line in f:
            x = json.loads(line)
            if x['event']=='checkpoint':
                slots[x['path']] = x
            if x['event']=='step':
                need(x['step']==len(ref)+1, 'reference steps')
                ref[x['step']] = comparable(x)
            if x['event'] in ('first_nonfinite','bad_initial'):
                errors.append(x['step'])
    first = info['trace']['first']
    need(x['event']=='complete' and len(ref)==10000 and
         errors==([] if first is None else [first]),'D1 events')
    shot, stop = choose(first,list(slots.values()))
    ck = c.safe(Path(shot['path']),wd)
    need(ck.parent==wd and ck.name in ('events.jsonl.0.pt','events.jsonl.1.pt') and
         c.sha(ck)==shot['sha256']==c.safe(ck.with_suffix('.sha256'),wd).read_text().strip(),'snapshot identity')
    return dict(scan=n, d1=c.sha(sealed), log=str(log), log_sha=c.sha(log), first=first,
                start=shot['step'], checkpoint=str(ck), checkpoint_sha=shot['sha256'], target=stop),ref


def comparable(x):
    return dict(view=x['view'],near=x['near'],n=x['n'],n_after=x['n_after'],
                counts=x['counts'], **{k:x['metrics'].get(k) for k in
                ('image_loss','loss','pre','denom','depth_smooth_loss','normal_guided_depth_loss')})


def inspect_views(d, render, torch):
    scene, g = d['scene'], d['gaussians']
    values = {}
    with torch.no_grad():
        for cam in scene.getTrainCameras():
            gt = cam.get_image()[0]
            p = render(cam, g, d['pipe'], d['background'], app_model=d['app_model'],
                       return_plane=True, return_depth_normal=False)
            rgb = p['render']
            depth = p['plane_depth']
            valid = torch.isfinite(depth) & (depth>0)
            need(bool(torch.isfinite(rgb).all() & torch.isfinite(gt).all()), 'nonfinite rgb')
            values[cam.image_name] = dict(l1=float((rgb-gt).abs().mean()), positive=int(valid.sum()),
                                          pixels=valid.numel(), bad_depth=int((~torch.isfinite(depth)).sum()),
                                          contributors=int((p['out_observe']>0).sum()))
    need(len(values)==3, 'camera count')
    return dict(n=len(g._xyz), views=values)


def observer(c, m, meta, ref, out):
    base = c.diagnostic(m, 'replay', 0, 0)

    class Watch(base):
        def setup(self,d):
            step = super().setup(d)
            need(step==meta['start'] and self.fault is None, 'restored step')
            need(self.opt.densification_interval==100 and d['args'].opacity_decay, 'protocol')
            self.reads = None
            self.drift = None
            self.observed = False
            return step

        def probe(self, d, render):
            if self.iteration % 100:
                return
            g = self.g
            need(self.did_restore and self.reads is None and self.iteration < self.opt.densify_until_iter, 'set up')
            self.reads = {}
            self.d, self.render_fn = d, render
            self.record('before')
            self.original = {}
            # Pinned densify_and_prune calls clone, split (includes parent removal),
            # then a final low-opacity prune with max_screen_size=None.
            def wrap(fn, name):
                def observe_stage(*args, **kwargs):
                    result = fn(*args, **kwargs)
                    self.record(name)
                    return result
                return observe_stage
            for method, name in [('opacity_decay','decay'),('densify_and_clone','clone'),
                                 ('densify_and_split','split'),('densify_and_prune','cull')]:
                need(method not in vars(g), 'existing hook')
                self.original[method] = getattr(g,method)
                setattr(g,method,wrap(self.original[method],name))

        def record(self,key):
            need(key==ORDER[len(self.reads)], 'order '+key)
            rng = lambda: c.state_hash(c.rng_state(m.torch,m.np))
            before = rng()
            self.reads[key] = inspect_views(self.d, self.render_fn, m.torch)
            need(before==rng(), 'readout changed RNG')

        def emit(self, event, **attrs):
            if event=='step':
                got = comparable(attrs)
                old = ref[self.iteration]
                if got!=old and self.drift is None:
                    self.drift = self.iteration
                    super().emit('drift', reference=old, got=got)
            super().emit(event,**attrs)

        def finish(self,d):
            super().finish(d)
            need(self.fault is None, 'nonfinite during short replay')
            if self.reads is not None:
                self.record('optimizer')
                for name in self.original:
                    delattr(self.g,name)
                need(tuple(self.reads)==ORDER, 'stage coverage')
                row = dict(step=self.iteration, stages=self.reads, first_drift=self.drift)
                out.append(row)
                self.emit('views', stages=self.reads, first_drift=self.drift)
                self.d, self.reads, self.render_fn = None, None, None
            if self.iteration==meta['target']:
                self.observed = True

    return Watch


def brief(meta, updates):
    print('STAGES',meta['scan'],meta['start'],meta['target'],'drift',updates[-1]['first_drift'])
    for row in updates:
        for key in ORDER:
            rec=row['stages'][key]
            cams=list(rec['views'].values())
            print(row['step'],key,rec['n'], 'l1',round(sum(x['l1'] for x in cams)/3,7),
                  'Z+',sum(x['positive'] for x in cams),'badZ',sum(x['bad_depth'] for x in cams))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan',type=int,choices=(122,65,83,110,40))
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    j, v, cap = [Path(os.environ[k]) for k in ('J','V','CAP')]
    need(v.name=='VRLab' and v.is_absolute() and v.resolve()==v and j.parent==v and
         j in FILE.parents and FILE.resolve()==FILE and cap.resolve()==cap and j in cap.parents
         and hashlib.sha256(cap.read_bytes()).hexdigest()==CAP,'driver')
    spec=importlib.util.spec_from_file_location('capture',cap)
    c=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    root, dp, q, m = c.configure()
    need(root==j,'root')
    src=c.safe(j/f'data/small_overlap/scan{a.scan}',j)
    src_hash=q.verify_data(src,a.scan)
    orig=m.instrument
    m.instrument=lambda source,mode: install(c.trace_code(orig(source,mode)))
    compile(m.instrument((dp/'train.py').read_text(),'D1'),'stages','exec')
    if a.verify:
        print('STAGE_PROBE_INPUT',a.scan,src_hash,c.sha(FILE))
        return
    import fcntl
    with c.safe(j/'logs/r173.lock',j).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        wd=c.safe(j/f'out/R174/structure/scan{a.scan}/{time.time_ns()}',j)
        wd.mkdir(parents=True)
        print('OUT',wd,flush=True)
        meta = dict(probe=c.sha(FILE), source=src_hash, commit=q.DP_PIN, started=time.time(),
                    formula='raw rendered RGB L1, positive finite depth counts, original train cameras')
        try:
            job, ref=select(j,a.scan,c,q)
            meta.update(job)
            sys.path.insert(0,str(dp))
            os.chdir(dp)
            os.environ.update(R173_LOG=str(wd/'events.jsonl'), R173_REPLAY=meta['checkpoint'],
                              R173_MODE='D1', R173_EVERY='0')
            sys.argv=[str(dp/'train.py'),*q.train_options(src,wd/'model')]
            meta['argv']=list(sys.argv)
            q.save(wd/'start.json',meta)
            updates=[]
            m.Monitor=observer(c,m,meta,ref,updates)
            m.main()
            expected=list(range((meta['start']//100+1)*100,meta['target']+1,100))
            need([x['step'] for x in updates]==expected,'missed update')
            need(c.sha(Path(meta['checkpoint']))==meta['checkpoint_sha'] and
                 c.sha(Path(meta['log']))==meta['log_sha'],'D1 materials changed')
            q.save(wd/'complete.json',dict(**meta, updates=updates, ended=time.time(),
                                          events=c.sha(wd/'events.jsonl')))
            brief(meta,updates)
        except BaseException as exc:
            q.save(wd/'failure.json',dict(**meta, error=repr(exc), ended=time.time()))
            raise


if __name__=='__main__':
    main()
