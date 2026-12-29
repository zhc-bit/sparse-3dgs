"""Re-evaluate exactly the turne86p0 camera sequence on the less restrictive cleanb selection.
No geometry, input, camera sample, shader or colour fit changes.
Export BALANCE TURN TURNREEL PHASE REEL HOUSE CLEAN FILM WIDEREEL and optionally EDGE.
Run preview, render, verify, audit, pack, check with --clip v100wideturnf86p0.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType

HERE=Path(__file__).absolute()
BALANCE='fbd9abc21777e05aa04ea12366eeee3b88764b9440121f7f0b5ec6ee9bd41386'
EDGE='8b53ce5f93231ca3a84178eef403d9271ff1e37e88190d96118185d6c676d7d1'
OLD='v100wideturne86p0'
TAG='v100wideturnf86p0'


def need(c,why):
    if not c:
        raise ValueError(why)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(j,path):
    need(j in path.parents and path.resolve(strict=True)==path,'scope')
    return json.loads(path.read_bytes())


def adapted(j,key,pin,edits=(),adapter=False):
    p=Path(os.environ[key])
    need(j in p.parents and p.resolve(strict=True)==p,key)
    raw=p.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==pin,key)
    src=raw.decode('utf-8')
    for a,b in edits:
        need(a in src,(key,a))
        src=src.replace(a,b)
    m=ModuleType(key.lower())
    m.__file__=str(HERE if adapter else p)
    exec(compile(src,str(p),'exec'),vars(m))
    return m


def main():
    j=Path(os.environ['J'])
    need(j.parent.name=='VRLab' and Path('/XYAIFS00/HOME') in j.parents and
         j.resolve(strict=True)==j and j in HERE.parents and HERE.resolve()==HERE and __debug__,'job')
    action=sys.argv[1]
    need(sys.argv[sys.argv.index('--clip')+1]==TAG,'selection tag')
    home=j/'out/video-v100'
    prior=home/('scan24-p1-'+OLD)
    root=home/('scan24-p1-'+TAG)
    before=fetch(j,prior/'cameras/local.json')
    proof=fetch(j,prior/'deliver/turn_validation.json')
    manifest=fetch(j,prior/'deliver/manifest.json')
    need(proof['script']==before['bound_script']==BALANCE and
         manifest['curve_sha256']==sha(prior/'cameras/local.json') and
         manifest['decoder_check']==proof['decoded']==sha(prior/'deliver/verified.json'),'camera reference')
    clean=home/'scan24-p1-v100widecleanb'
    cfg=fetch(j,clean/'manifest/build.json')['foreground']['vertices']['config']
    orig=fetch(j,prior/'manifest/build.json')['foreground']['vertices']['config']
    need(cfg==dict(orig,minimum=1) and orig['minimum']==12,'only minimum support changed')
    b=adapted(j,'BALANCE',BALANCE,[('v100wideturne','v100wideturnf'),
        ('for direction in [0,-6,6,-12,12]:','for direction in [0]:'),
        ('for idx in [78,82,86,90,94]:','for idx in [86]:')],True)
    old,pin=b.check_old(j)
    q=dict(before,bound_script=sha(HERE),selection_parent='v100widecleanb',
           camera_receipt=manifest['curve_sha256'],controller=BALANCE)
    b.validate(q,old,pin)
    if action!='preview':
        need(fetch(j,root/'cameras/local.json')==q,'frozen camera samples')
    if action=='audit':
        e=adapted(j,'EDGE',EDGE,[(OLD,TAG),('v100widecleana','v100widecleanb')],True)
        e.BALANCE=sha(HERE)
        sys.argv=[str(HERE),'--out',str(j/'out/edgefaces-r2')]
        return e.main()
    load=b.load
    def controller(job,key,digest):
        if key in ('TURN','TURNREEL'):
            return adapted(job,key,digest,[('v100widecleana','v100widecleanb')],key=='TURNREEL')
        return load(job,key,digest)
    def frozen(t,old0,pin0):
        need(pin0==pin and old0==old,'changed parent')
        def reuse(bank,view,target,angle,zoom,cloud,options):
            need((view,angle,zoom)==(25,35,1) and
                 (options.margin,options.sweep,options.lift)==(q['margin'],q['sweep'],q['lift']),
                 'same projection settings')
            b.np.testing.assert_allclose(target,b.np.array(q['anchor']),atol=1e-8,rtol=0)
            return q
        return reuse
    b.load,b.bounded_turn=controller,frozen
    b.main()
    need(fetch(j,root/'cameras/local.json')==q,'camera identity')
    if action in ('render','verify','pack','check'):
        result=fetch(j,root/'deliver/manifest.json')
        need(all(result[k]==manifest[k] for k in ('field','field_sha256','mesh_sha256','median_sha256',
             'verified_sha256','pose_list','scan','sources')),'field and all 240 poses must match')
    print('IDENTICAL_POSES',action,manifest['pose_list'],flush=True)


if __name__=='__main__':
    main()
