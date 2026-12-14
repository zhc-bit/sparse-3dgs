"""Bound temporary storage for long scoring stages.
A complete, sealed scan is a sufficient immutable unit. Leave the final pair to the
pre-existing whole-stage compactor. Never look at a scene with no complete receipt.
"""
from . import r34_cache as base
import fcntl,time,sys,os
from pathlib import Path
def locate(k):
    assert k==34
    root=base.HERE
    for tag in ['34TResolvedDTU','34TWideDTU','34UDTU','34VDTU','34YFDTU','34YDDTU']:
        d=root/tag
        if not d.is_dir() or d.is_symlink() or base.scope(d)!=d:continue
        def valid():
            return not (root/'meta'/(tag+'.rc')).exists() and len(list(d.glob('scan*/sealed.json')))<=4
        if not valid():continue
        for done in sorted(d.glob('scan*/sealed.json')):
            if not valid():break
            stamp=base.load(base.plain(done))
            n=stamp['scan']
            assert n in base.TRANS and stamp['stage']==tag
            assert done.parent==d/('scan'+str(n))
            assert stamp['seed']==23 and len(stamp['arms'])>=5
            assert base.sha(done.parent/'formal.csv')==stamp['files']['formal.csv']
            assert len(list(done.parent.glob('*/verified.json')))==stamp['runs']
            for path in done.parent.glob('*/output'):
                v=path.parent/'verified.json'
                assert base.sha(base.plain(v))==stamp['files'][path.parent.name+'/verified.json']
                if (base.STORE/(base.key(path)+'.done')).is_file():continue
                if valid():yield path,v
def main():
    base.setup();args=sys.argv[1:];assert not args or args==['--run']
    with (base.HERE/'meta/COMPACT-SCENES.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        sys.argv=[sys.argv[0],'--rounds','34','--part','transfer','--workers','3','--action','compact' if args else 'audit']
        base.locate=locate
        base.main()
if __name__=='__main__':main()