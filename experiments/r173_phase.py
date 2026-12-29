"""Decode validation for r173_turn, which starts at an endpoint.
Keep all original bitstream, PTS, source, seam, identity and motion checks.
Only the stationary-frame windows and matched pose indices change phase.
"""
import hashlib
import os
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
HERE=Path(__file__).absolute()
TURN='dd6a276ab2e96d39c45d5d0e7b5c4c456b13e37842716cc0fb7c5ec64ecbeba6'
CODEC='db3d7fa18e8aaf9295ba234204f31bf3e2db6a2ec31711d1a7b9fa45aafa0b1d'


def check(q,name):
    if not q:
        raise ValueError(name)


def validator(codec):
    raw=Path(codec.__file__).read_bytes()
    check(hashlib.sha256(raw).hexdigest()==CODEC,'original decoder pin')
    rules=[(b'(60, 61, 180, 181)',b'(0, 1, 120, 121, 240, 241)'),
           (b'samples[0] - samples[120]).mean()) < 5',b'samples[60] - samples[180]).mean()) < 5'),
           (b'samples[60] - samples[180]).mean()) > .15',b'samples[0] - samples[120]).mean()) > .15')]
    for original,other in rules:
        check(raw.count(original)==1,'validation anchor')
        raw=raw.replace(original,other,1)
    m=ModuleType('turn_validation')
    m.__file__=codec.__file__
    exec(compile(raw,codec.__file__,'exec'),vars(m))
    return m.verify,hashlib.sha256(raw).hexdigest()


def main():
    j=Path(os.environ['J'])
    p=Path(os.environ['TURN'])
    check(j.parent.name=='VRLab' and Path('/XYAIFS00/HOME') in j.parents and j.resolve()==j and
          all(j in f.parents and f.resolve()==f for f in [p,HERE]),'scope')
    raw=p.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==TURN,'turn source')
    t=ModuleType('turn')
    t.__file__=str(p)
    exec(compile(raw,str(p),'exec'),vars(t))
    show=t.display
    def display(h,c,base,b,a,out,opt):
        check(a.phase in ('render','verify'),'requires existing turn preview')
        curve=b.video.read(out/'cameras/local.json')
        check(curve['script']==TURN and curve['source_order']==[28,25,22,25,28],'trajectory')
        seq=curve['frames']
        check(len(seq)==240 and all(abs(seq[i]['degrees']-target)<1e-6 for i,target in
              [(0,-a.angle),(60,0),(120,a.angle),(180,0)]),'turning points')
        verify,source=validator(b.video.codec)
        print('TURN_VALIDATION',t.sha(HERE),source,flush=True)
        with patch.object(b.video.codec,'verify',verify):
            show(h,c,base,b,a,out,opt)
        pin=dict(script=t.sha(HERE),validator=source,codec=CODEC,turn=TURN,curve=b.video.sig(curve),
                 matched=[60,180],extremes=[0,120],decoded=t.sha(out/'deliver/verified.json'))
        b.video.save(out/'deliver/turn_validation.json',pin)
    with patch.object(t,'display',display):
        t.main()


if __name__=='__main__':
    main()
