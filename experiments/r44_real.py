"""R44A. Source observations for a frozen R43 prediction and a zero-edit replay.
All data dependencies are the K input triplet, its fixed camera calibration, the K
parent and an explicitly pinned source prediction. No scoring tables are read.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,os,time,re,hashlib
import numpy as np
import torch
from . import r43_record as rec,r43_points as sh,r43_submit as sub,r43_equiv as eq
from . import r44_layer as L,r44_probe as P,r44_split
from . import r42_serve as renderer,r32_sources as src,r33_adapt as blend
from .r22_surfel import calibration
from .r32_motion import precise

def setup():
    assert __debug__ and rec.base(44)==Path(os.environ['W44'])
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8' and len(os.environ['CUDA_VISIBLE_DEVICES'])==1
    torch.set_num_threads(2);precise();torch.manual_seed(601);np.random.seed(601)
    assert not torch.backends.cuda.matmul.allow_tf32
def location(n,tag,group='44A-support'):
    assert n in rec.DEV and all(re.fullmatch('[a-zA-Z0-9_-]+',x) for x in [tag,group])
    return rec.checked(rec.base(44)/'results'/group/f'scan{n}'/tag)
def meta(*extra):
    here=Path(__file__).resolve();assert here.parents[2].parent==rec.base(44)
    rev=rec.checked(here.parents[1]/'source-commit.txt').read_text().strip()
    assert re.fullmatch('[a-f0-9]{40}',rev) and here.parents[1].name==rev[:9]
    code=[__file__,*(x.__file__ for x in [P,L,sh,sub,eq,rec,renderer,blend,src,r44_split]),*extra]
    return dict(commit=rev,code={Path(p).name:rec.sha(Path(p).resolve()) for p in code})
def digest(x):
    a=sh.numpy(x)
    return hashlib.sha256(a.tobytes()).hexdigest()
def now():torch.cuda.synchronize();return time.monotonic()
def gpu(s):
    # Layer states are read-only. Copy before allowing any tensor to reference them.
    return sh.tensors({k:v.copy() for k,v in s.field.items()})
def input_data(n,book,key,sha):
    from . import r43_anchor as anchor
    assert n in rec.DEV
    b=sub.book_read(book)
    assert b['stamp']==sha and b['request']['arm']=='K'
    scene=b['scenes'][str(n)];spec=scene['base']
    info=scene['candidates'][key]
    assert info['scan']==n and info['mode'] in ('parent','split','cross')
    d,q,h,K,E,Z=eq.state(n,'K')
    assert spec['field']==h['field'] and list(P.VIEW)==list(rec.INPUTS)
    base,_,obs=sub.reference(b,n)
    obj=(anchor.identity if info['mode']=='parent' else sub.candidate)(info,base,obs)
    state=L.start({k:sh.numpy(v) for k,v in obj.items()})
    assert sh.geo_digest(state.field)==spec['geometry'] and len(state.field['xyz'])==1016064
    rgb=eq.lowres(n,'K',q)
    full,ee,im,_=eq.gettrip(n,'K')
    assert np.array_equal(ee,E) and all(v.shape==(1164,1552,3) for v in im)
    sensor,ext=src.camera(n,P.VIEW)
    np.testing.assert_allclose(ext,E,rtol=0.,atol=2.e-6)
    # The raw camera supplies calibration only. Scoring and sorting see no RGB outside K.
    actual=list(P.actual(K,full,sensor,E));virtual=list(P.virtual(K,E,Z))
    assert len(actual)==12 and len(virtual)==72 and sum(v.role=='near' for v in virtual)==24
    calib=L.digest(dict(work=K,matched=full,sensor=sensor,w2c=E,virtual=np.stack([x.e for x in virtual])))
    req=dict(scan=n,book=book,prediction=key,lock=sha,stage=info['sha'],proof=info['receipt'],
             parent=h,geometry=spec['geometry'],field=state.fingerprint,calibration=calib)
    return SimpleNamespace(n=n,req=req,s=state,obj=obj,rgb=rgb,K=K,E=E,Z=Z,
            actual=actual,virtual=virtual,work=[x for x in actual if x.key.startswith('work-')])

@torch.no_grad()
def render(obj,v):
    r=renderer.capture(lambda:sh.rays(obj,v.k,v.e,v.height,v.width),v.height,v.width,len(obj['xyz']))
    assert set(r)=={'id','rgb','z','alpha'}
    return r
def cpu(r):
    return {k:sh.numpy(v) for k,v in r.items()}
def forward(obj,v):
    cam=calibration(v.k,v.e,v.height,v.width);X=obj['xyz']
    a=blend.material(obj['axis'].T.contiguous(),blend.blend(cam,X,obj['reference']))
    d=torch.nn.functional.normalize(cam.raster_settings.campos[None]-X,dim=1)
    c=sh.raw(obj,d).clamp(0.,1.)
    return cam,(X,obj['quat'],obj['scale'],c.contiguous(),a[:,None].contiguous())
@torch.enable_grad()
def credit(obj,v,photo,exact):
    # A single compositing Jacobian gives both positive visibility and footprint-weighted
    # RGB residual. Independently differentiate 1/2 ||rgb-target||^2 w.r.t. screenspace.
    cam,(X,Q,S,c,a)=forward(obj,v)
    x=torch.zeros_like(X,requires_grad=True);col=c.detach().requires_grad_(True)
    y,_,m=cam(means3D=X,means2D=x,scales=S,rotations=Q,opacities=a,colors_precomp=col)
    y=y.permute(1,2,0)
    assert torch.equal(y,exact['rgb']) and torch.equal(m[1],exact['alpha'])
    assert torch.equal(torch.where((m[5]>.01)&(m[1]>=.5),m[5],0.),exact['z'])
    delta=y.detach()-torch.as_tensor(photo,device=y.device).float()/255.
    rms=delta.square().mean(2).sqrt()
    one=torch.ones_like(rms)
    g=torch.stack((one,rms,one-m[1].detach()),2)
    t,=torch.autograd.grad(y,col,g.contiguous(),retain_graph=True)
    u,=torch.autograd.grad(y,x,delta.contiguous())
    assert torch.isfinite(t).all() and torch.isfinite(u).all()
    assert float(t.min())>=-1.e-6 and (t[:,1:]<=t[:,0:1]*1.0001+1.e-6).all()
    # Check the adjoint on the whole image, including pixels without a median.
    left=t.double().sum(0);right=(m[1].detach().double()[...,None]*g).sum((0,1))
    err=(left-right).abs()/right.clamp_min(1.)
    assert float(err.max())<1.e-4,err
    return dict(weight=sh.numpy(t[:,0]),error=sh.numpy(t[:,1]),gap=sh.numpy(t[:,2]),
                gradient=sh.numpy(u[:,:2].norm(dim=1))),float(err.max())
def paircheck(before,after,s,u,stable,complete):
    report=P.compare(before,after,s,u,stable,complete)
    z=report['whole']
    return dict(ok=report['passed'],stable_count=report['stable']['pixels'],
        stable_depth=report['stable']['z_changes'],stable_ids=report['stable']['identity_changes'],
        stable_hit=report['stable']['hit_flips'],stable_rgb=report['stable']['maxima']['rgb'],
        stable_alpha=report['stable']['maxima']['alpha'],hit_flips=z['hit_flips'],
        lost=z['lost'],gained=z['gained'],swaps=z['swaps'],z_changes=z['z_changes'],
        rgb_max=z['maxima']['rgb'],alpha_max=z['maxima']['alpha'])
def cameras(S):return S.actual+[x for x in S.virtual if x.role=='near']
def camera_stats(v,p,s,stable):
    idx=p['id'];hit=idx>=0;locked=np.zeros_like(hit);locked[hit]=stable[idx[hit]]
    physical=P.physical(p,s)
    return dict(name=v.key,bundle=v.role,n=int(idx.size),hit=int(hit.sum()),locked=int(locked.sum()),
      locked_mask=digest(np.packbits(locked)),uid=digest(physical),**{k:digest(x) for k,x in p.items()})
@torch.no_grad()
def observe(S):
    credit0=[];labels=[];rows=[]
    for i,v in enumerate(S.work):
        r=render(S.obj,v);p=cpu(r);ref=S.rgb[i]
        assert p['z'].tobytes()==S.Z[i].tobytes()
        score,err=credit(S.obj,v,ref,r)
        credit0.append(score)
        a=P.assess(S.s.field['xyz'],v.k,v.e,p,ref);labels.append(a)
        rows.append(dict(source=v.source,adjoint=err,contributes=int((score['weight']>0).sum()),
            stable=int(a['stable'].sum()),flat=int(a['flat'].sum()),occluded=int(a['occluded'].sum()),
            **{k:int((a['kind']==j).sum()) for j,k in enumerate(P.NAMES)}))
    weights={k:np.stack([x[k] for x in credit0]) for k in credit0[0]}
    part=P.summarize(labels,(weights['weight']>0).any(0));part.update(weights)
    return part,rows
@torch.no_grad()
def verify_empty(S,U,stable):
    other=gpu(U);rows=[]
    for v in cameras(S):
        a=cpu(render(S.obj,v));b=cpu(render(other,v))
        r=camera_stats(v,a,S.s,stable);r.update(paircheck(a,b,S.s,U,stable,True))
        assert r['ok'] and r['stable_count']==r['locked']>0 and r['swaps']==0
        for k in a:assert r[k]==digest(b[k]),(k,v.key)
        rows.append(r)
    assert len(rows)==36
    return rows
def load_saved(d):
    q=rec.verify(d);u=L.reload(d/'zero',q['zero'])
    assert u.fingerprint==q['request']['field']
    with np.load(d/'source.npz',allow_pickle=False) as f:part={k:f[k] for k in f.files}
    assert L.digest(part)==q['partition']
    return q,u,part
@torch.no_grad()
def run(n,args):
    torch.cuda.reset_peak_memory_stats();t=now()
    S=input_data(n,args.book,args.key,args.seal)
    d=location(n,args.tag);req=dict(**S.req,**meta())
    if (d/'verified.json').exists():
        q=rec.verify(d,req);load_saved(d);print('REUSE44A',n,args.tag,flush=True);return
    rec.put(d/'request.json',req)
    part,rows=observe(S)
    counts={k:int(v.sum()) for k,v in part.items() if v.dtype==bool and v.ndim==1}
    print('SUPPORT44A',n,counts,flush=True)
    rec.table(d/'sources.csv',rows)
    with rec.produce(d/'source.npz') as f:np.savez_compressed(f,**part)
    saved=d/'zero'
    zero=L.sha(saved/'receipt.json') if (saved/'receipt.json').exists() else L.export(saved,S.s)
    u=L.reload(saved,zero);assert u.fingerprint==S.s.fingerprint
    io=now()
    check=verify_empty(S,u,part['stable2'])
    rec.table(d/'replay.csv',check)
    names=['request.json','sources.csv','source.npz','replay.csv','zero/receipt.json','zero/field.npz','zero/ids.npz']
    elapsed=now()-t
    rec.seal(d,req,[d/k for k in names],zero=zero,counts=counts,seconds=elapsed,replay=now()-io,
             peak=torch.cuda.max_memory_allocated(),partition=L.digest(part),rays=sum(i['locked'] for i in check))
    load_saved(d)
    print('REPLAY44A',n,len(check),sum(i['locked'] for i in check),round(elapsed,3),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,required=True)
    for j in ('book','key','seal','tag'):p.add_argument('--'+j,required=True)
    args=p.parse_args();setup();renderer.check_id()
    for n in args.scan:run(n,args)
