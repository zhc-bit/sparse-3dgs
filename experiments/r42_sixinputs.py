"""R42E. Source-only authorization and provenance checks for the six seen transfer scenes.

Never inspect held-out cameras, RGB, depth, scores or references in this module.
M0 is the frozen R34MT native triplet. K is Atlas as used in the R41 paper
and K_rebuilt is the independently seeded R41 handoff.
"""
import os,sys,json,platform,re,shutil,argparse,time,subprocess
from pathlib import Path
from unittest.mock import patch
import torch,cv2,numpy as np
from .r32_sources import TRANSFER,SOURCES,raw,folder,scoped,io
from . import r41_triplet as k,r42_camera as cal,r34_matcha as mm,matcha_stage as off
from . import r39_state as r39,r34_points as pts
ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
SIX=(55,63,65,69,83,97)
assert TRANSFER==SIX and SOURCES==(22,25,28) and __debug__
ORIGINAL='01caac5e35aa13d6d3999192f1d58c1e5aa640e1'
REPO=folder('R2')/'src/MAtCha-official'
W=folder('W');E=folder('W42E')
assert ROOT in Path(__file__).resolve().parents and ROOT in REPO.parents
assert E==W/'results/42E' and folder('C')==E/'42C' and ROOT in W.parents
assert E==E.resolve(strict=True) and E.parent==E.parent.resolve(strict=True)
def revision():
    code=Path(__file__).resolve().parents[1]
    rev=(code/'source-commit.txt').read_text().strip()
    assert re.fullmatch('[0-9a-f]{40}',rev) and code==W/'src'/rev[:9]
    return rev
def path(n):
    assert n in SIX
    return scoped(E/'42C'/f'scan{n}')
def config(n):
    assert n in SIX
    return scoped(E/'42B/calibration'/f'scan{n}')
def native(n):
    assert n in SIX
    return scoped(E/'42B/main/Native'/f'scan{n}/K')
def independent(n):
    assert n in SIX
    return scoped(folder('R41')/'handoff/exports'/f'scan{n}/K')
def historical_m(n):
    assert n in SIX
    return scoped(folder('R34')/'34MT'/f'scan{n}')
def historic_k(n):
    return r39.sealed39(n,'39KT','Atlas.npz')
def verified(p,h):
    assert p==p.resolve(strict=True) and ROOT in p.parents
    return io.verified(p,h)
def save(p,q):
    assert E in p.parents and p.resolve()==p
    if p.exists():assert io.read(p)==json.loads(json.dumps(q)) and p.is_file(),p
    else:p.parent.mkdir(parents=True,exist_ok=True);io.put(p,q)
    return io.sha(p)
def verify_files(d,key='complete.json'):
    v=io.read(d/key)
    for file,h in v['files'].items():
        assert '..' not in Path(file).parts and not Path(file).is_absolute()
        verified(d/file,h)
    return v
def git_preflight():
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0')
    def git(*args):return subprocess.check_output(['git','-C',str(REPO),*args],text=True,env=env).strip()
    assert git('rev-parse','HEAD')==off.OFFICIAL_SHA
    assert not git('status','--porcelain','--untracked-files=no')
    return off.OFFICIAL_SHA
def profile():
    code=Path(__file__).resolve().parent
    orig=W/'src'/ORIGINAL[:9];assert (orig/'source-commit.txt').read_text().strip()==ORIGINAL
    source={}
    for file in sorted((orig/'experiments').glob('*.py')):
        if file.name.startswith(('r41_','r42_')) or file.name in ('r34_matcha.py','matcha_stage.py','r32_sources.py','r34_points.py','r39_input.py'):
            digest=io.sha(file);verified(code/file.name,digest);source[file.name]=digest
    assert len(source)>=20
    synthetic=io.read(W/'results/42B/calibration/synthetic.json')
    assert max(synthetic.values())<.05
    cfg=['configs/charts_alignment/default.yaml','configs/free_gaussians_refinement/default.yaml',
         '2d-gaussian-splatting/train_with_charts.py','matcha/pointmap/depthanythingv2.py']
    return dict(original=ORIGINAL,source=source,repo=git_preflight(),configs={s:io.sha(REPO/s) for s in cfg},
         protocol=io.sha(Path(__file__)),K_commit=k.base.UPSTREAM_SHA,RAFT=k.SHA,K_weights=k.base.FILES,
         baseline_weights=off.WEIGHTS,synthetic=synthetic,gpus=subprocess.check_output(['nvidia-smi',
         '--query-gpu=index,uuid,name,memory.total,driver_version','--format=csv,noheader'],text=True).strip(),
         env=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=str(torch.version.cuda),
         numpy=str(np.__version__),cv2=cv2.__version__),seen=list(SIX),sources=list(SOURCES),seed=601,
         budget=dict(K=[180,49,48,24],M=[1000,7000]),depth='three single DA3 inferences, inverse camera z, no pose',
         primary_K='39KT Atlas',secondary_K='41 handoff independent',M0='34MT native; if chart arrays drift, also train matched M0',
         failure='keep failed provenance, rerun unchanged with corrected I/O only, no fallback or scene deletion',
         scoring='all models locked first, 25 cameras, common and native mesh, DTU seed 23; development decisions frozen')

def prepare(n):
    assert n in SIX
    h=folder('R41')/'handoff/inputs'/f'scan{n}.json'
    request=io.read(h)
    assert request['aperture']=='matched'
    K,E0,paths,hs=raw(n,SOURCES)
    assert [x['file'] for x in request['photos']]==paths
    assert [x['sha256'] for x in request['photos']]==list(hs[1:])
    desc=config(n);desc.mkdir(exist_ok=True,parents=True)
    with patch.object(cal,'DEV',SIX):name,trip,masks,info,A=cal.input42(n,'Masked',desc)
    assert name==f'scan{n}' and info['parent']==io.sha(h) and np.array_equal(trip[1],E0)
    # float32 camera manifest conversion is preserved where the old reader uses it.
    np.testing.assert_allclose(trip[0],K,atol=.0003,rtol=0)
    payload=dict(K=trip[0],E=trip[1],A=A,**masks)
    ap=desc/'aperture.npz'
    if not ap.exists():io.npz_atomic(ap,**payload)
    with np.load(ap,allow_pickle=False) as z:
        assert set(z.files)==set(payload) and all(np.array_equal(v,z[k0]) for k0,v in payload.items())
    out=independent(n);known=io.read(out/'complete.json')
    assert known['identity']['manifest']==io.sha(h) and known['video']==0 and known['mode']=='K'
    assert known['field']['count']==1016064
    for key in ('field.npz','median.npz','surface.ply'):
        verified(out/key,known['files'][key])
    holder=historic_k(n);main=r39.receipt39(n,'39KT')[1]['states']['Atlas']
    assert main['sha']==io.sha(holder) and main['count']==known['field']['count']
    assert len(pts.read(holder)['xyz'])==1016064
    base=historical_m(n);s=base/'native'
    assert (base/'input/input.json').is_file()
    k0,e0,files,digs=mm.prepare(n,base)
    assert np.array_equal(k0,K) and np.array_equal(e0,E0) and files==paths and digs==hs
    item=io.read(s/'round2-sfm.json');f=item['fingerprint']
    assert f['official']==off.OFFICIAL_SHA and f['manifest']==io.sha(base/'input/input.json')
    assert f['adapter']==io.sha(Path(off.__file__))
    assert off.artifact_paths('sfm',s)==item['artifacts']
    images=[z.split() for z in (s/'sparse/0/images.txt').read_text().splitlines() if z.endswith('.png')]
    assert [(int(z[0]),int(z[8]),int(z[9][:-4])) for z in images]==[(i+1,i+1,v) for i,v in enumerate(SOURCES)]
    assert all(cv2.imread(str(s/f'images/{v:06d}.png')).shape==(1164,1552,3) for v in SOURCES)
    # The shared historical alignment is never used as an input to DA3.
    old=io.read(s/'round2-align.json')
    assert old['fingerprint']['sfm']==io.sha(s/'round2-sfm.json')
    md=base/'models/native';fd=base/'final_meshes/native'
    tr=io.read(md/'round2-refine.json');ex=io.read(fd/'round2-mesh.json')
    assert all(x['fingerprint']['official']==off.OFFICIAL_SHA for x in [old,tr,ex])
    assert tr['fingerprint']['initial_count'] is None
    assert tr['fingerprint']['charts']==old['artifacts']['charts_data.npz']==io.sha(s/'charts_data.npz')
    assert tr['fingerprint']['cameras']==io.sha(s/'cameras.json')
    assert tr['artifacts']==off.artifact_paths('refine',md) and ex['artifacts']==off.artifact_paths('mesh',fd)
    cloud,=tr['artifacts'].values();mesh,=ex['artifacts'].values()
    assert ex['fingerprint']['cloud']==cloud
    argv=next(x['argv'] for x in map(json.loads,(md/'round2-refine.jsonl').read_text().splitlines()) if 'argv' in x)
    assert argv[argv.index('--iterations')+1]=='7000' and '--use_mip_filter' in argv
    cfg=(md/'cfg_args').read_text()
    assert 'sh_degree=3' in cfg and 'white_background=False' in cfg
    z=dict(scan=n,triplet=io.sha(h),sources=hs,aperture=io.sha(ap),metadata=info,
         independent=io.sha(out/'complete.json'),K=main['sha'],K_rerun=known['field']['sha'],
         M0=cloud,M0mesh=mesh,M0cfg=io.sha(md/'cfg_args'),prior=io.sha(s/'charts_data.npz'),
         sfm=io.sha(s/'round2-sfm.json'),M0request=io.sha(md/'round2-refine.json'),
         convention='22 25 28, declared focal lengths and principal points retained',codes=io.sha(Path(__file__)))
    save(desc/'check.json',z)
    print('INPUT42E',n,z['K'][:10],cloud[:10],z['sfm'][:10],info['valid']['std'],flush=True)
    return io.sha(desc/'check.json')

def sign():
    request=profile()
    files={}
    for n in SIX:files[str(n)]=prepare(n)
    p=E/'transfer-inputs.json'
    digest=save(p,dict(request=request,scenes=files))
    print('SOURCELOCK42E',len(files),digest,flush=True)
def locked(n):
    assert n in SIX
    q=io.read(E/'transfer-inputs.json')
    assert q['request']['protocol']==io.sha(Path(__file__)) and q['request']['seen']==list(SIX)
    assert q['request']['original']==ORIGINAL
    item=io.read(verified(config(n)/'check.json',q['scenes'][str(n)]))
    assert item['scan']==n
    verified(config(n)/'aperture.npz',item['aperture'])
    return item
def shared(n):
    item=locked(n)
    p=path(n);p.mkdir(exist_ok=True,parents=True)
    s=historical_m(n)/'native';dst=p/'shared'
    v=io.read(verified(s/'round2-sfm.json',item['sfm']))
    assert off.artifact_paths('sfm',s)==v['artifacts']
    # A private snapshot in 42E. Never link a writable experiment to a
    # hardlink in an earlier round. Exclude every chart and model.
    dst.mkdir(exist_ok=True)
    members={}
    for name in ['pointmaps','images','sparse','cameras.json','points.ply','round2-sfm.json']:
        base=s/name
        for f in (sorted(base.rglob('*')) if base.is_dir() else [base]):
            if f.is_dir():continue
            assert f.is_file() and f.resolve()==f and s in f.parents
            rel=f.relative_to(s)
            dest=dst/rel
            assert dst in dest.resolve().parents
            h=io.sha(f)
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True,parents=True)
                tmp=dest.with_name('.'+dest.name+'.pending')
                assert tmp.resolve()==tmp
                shutil.copyfile(f,tmp);verified(tmp,h)
                os.link(tmp,dest);tmp.unlink()
            verified(dest,h)
            members[str(rel)]=h
    assert off.artifact_paths('sfm',dst)==v['artifacts']
    assert not (dst/'charts_data.npz').exists()
    size=sum((dst/r).stat().st_size for r in members)
    save(p/'shared-check.json',dict(scan=n,sfm=item['sfm'],files=members,size=size))
    print('SHARED42E',n,len(members),size,item['sfm'][:12],flush=True)
def main():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['verify','shared','sample'])
    p.add_argument('--scan',nargs='+',choices=SIX,type=int,default=list(SIX))
    q=p.parse_args()
    print('INPUT_WORK42E',revision(),q.action,flush=True)
    if q.action=='verify':sign()
    elif q.action=='sample':
        profile()
        for n in q.scan:prepare(n)
    else:
        for n in q.scan:shared(n)
if __name__=='__main__':main()
