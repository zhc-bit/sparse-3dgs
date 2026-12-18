"""One-way R43 protocol. Source-only preparation -> immutable four-scene
prediction manifest -> independent readout. No scoring files are read here.
"""
import os,sys,time,hashlib,argparse,re
from pathlib import Path
import torch,numpy as np
from torch.nn.functional import normalize
from . import r43_record as rec,r43_points as sh,r43_linear as la
def tensor_sha(x):return hashlib.sha256(sh.numpy(x).tobytes()).hexdigest()
def rel(p):return rec.checked(p).relative_to(rec.base()).as_posix()
def resolve(name):
    assert '..' not in Path(name).parts and not Path(name).is_absolute()
    return rec.checked(rec.base()/name)
def book_dir(tag):
    assert re.fullmatch('[A-Za-z0-9_-]+',tag)
    return rec.checked(rec.base()/'predictions'/tag)
def ranks(n,a,tag):
    return rec.path('43C-observe-'+tag,n,a)
@torch.no_grad()
def prepare(n,a,tag):
    from . import r43_color as color
    from .r32_motion import precise
    precise();torch.manual_seed(601);np.random.seed(601)
    d=ranks(n,a,tag)
    torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    if (d/'verified.json').exists():
        v=rec.verify(d);assert v['request']['scan']==n and v['request']['arm']==a
        assert v['request']['code'][Path(__file__).name]==rec.sha(Path(__file__).resolve())
        print('REUSE43',n,'rank');return
    s=color.setup(n,a);directions,v=s.pairs
    cameras=torch.stack([x['cam'].raster_settings.campos for x in s.s[0][:3]])
    assert torch.equal(directions,directions_for(s.field,cameras))
    spec=dict(scan=n,arm=a,field=s.inputs['base_file'],centers=tensor_sha(cameras),
              geometry=s.inputs['geometry'],directions=tensor_sha(directions),**rec.metadata(__file__,la.__file__,sh.__file__))
    rec.put(d/'request.json',spec)
    all_ranks={}
    rows=[]
    for L in (1,2,3):
        data=la.prepare(directions,v,L,.035,bar1=s.s[2])
        diag=la.effective(data,s.s[1]);rows.append(dict(scan=n,arm=a,degree=L,**diag))
        sv=data['eig'].sqrt()
        for k,t in [('ridge',1.),('numeric',1.e-3)]:
            all_ranks[k+str(L)]=sh.numpy((sv>=t).sum(1).byte())
        del data
    with rec.produce(d/'support.npz') as f:
        np.savez(f,**all_ranks,centers=sh.numpy(cameras),visibility=sh.numpy(v),
                 sources=sh.numpy((v>0.).sum(dim=1).byte()))
    rec.table(d/'effect.csv',rows)
    rec.seal(d,spec,[d/'effect.csv',d/'request.json',d/'support.npz'],seconds=time.monotonic()-start,
        peak=torch.cuda.max_memory_allocated(),effect=rows)
    rec.verify(d,spec)
    print('OBSERVE43',n,a,*(round(r['mean_angular'],7) for r in rows),
          *(rows[0]['ridge_rank'+str(i)] for i in range(3)),flush=True)
def directions_for(obj,centers):
    return torch.stack([normalize(x[None]-obj['xyz'],dim=1) for x in centers],dim=1)
def submission(d):
    v=rec.verify(d)
    f=d/'verified.json';return dict(proof=rel(f),receipt=rec.sha(f)),v
def matrix(n,a,args,base):
    rows={};alias={}
    for method in args.arms:
        d=rec.path('43C-'+args.bank,n,a+'-'+method)
        proof,v=submission(d);p=v['request']
        assert p['scan']==n and p['arm']==a and p['method']==method
        assert p['inputs']['base_file']==base['field'] and p['inputs']['geometry']==base['geometry']
        for t in args.steps:
            r,=[h for h in v['history'] if h['step']==t]
            name=method+'-'+str(t)
            def describe(step):
                snap=v['snapshots'][str(step)];assert snap['schema']['geometry']==base['geometry']
                assert snap['sha']==v['files'][snap['relative']]
                return dict(**proof,mode='split',file=rel(d/snap['relative']),sha=snap['sha'],scan=n,method=method,
                   step=step,degree=p['degree'],budget=t,selected=r['selected'],fit=r['fit'],wall=v['total'],
                   prep=r['prep'],probe=r['probe'],peak=v['peak'],effective=v['diagnostics']['local_eff'],
                   parameters=v['diagnostics']['params'],full=r['full'],std=r['std'])
            rows[name]=describe(t)
            if method=='Legacy':
                alias['Historical-'+str(t)]=name
                if r['selected']!=t:
                    short='Legacy-early-'+str(r['selected'])
                    alias['Historical-'+str(t)]=short
                    if short not in rows:
                        rows[short]=describe(r['selected'])
                        s,=[h for h in v['history'] if h['step']==r['selected']]
                        rows[short].update(full=s['full'],std=s['std'])
    return rows,alias
def crossed(n,a,args,base):
    assert a=='K'
    rows={}
    for L in (1,3):
        for t in (24,384):
            key=f'SH{L}to{4-L}-{t}'
            d=rec.path('43C-x-'+args.bank,n,key)
            proof,v=submission(d);q=v['request']
            assert v['passed'] and q['source_degree']==L and q['target']==4-L and q['step']==t
            assert q['inputs']['base_file']==base['field'] and q['scan']==n
            src=rec.path('43C-'+q['donor_tag'],n,a+'-SH'+str(L))
            rec.match(src/'verified.json',q['donor'])
            ref=rec.read(src/'verified.json');snap=ref['snapshots'][str(t)]
            assert snap['schema']['geometry']==base['geometry']
            rows[key]=dict(**proof,mode='cross',file=rel(src/snap['relative']),sha=snap['sha'],scan=n,
                donor=q['donor'],source=L,degree=4-L,step=t,recipe=rel(d/'recipe.npz'),
                recipe_sha=v['files']['recipe.npz'],out=v['output'],directions=q['inputs']['centers'],
                equivalent=v['checks'],active=v['active'],support=v['total'])
    return rows,{}
def lock(args,provider=None):
    a=args.aperture;dest=book_dir(args.tag);scenes={}
    if provider is None:provider=matrix if args.action=='matrix' else crossed
    for n in rec.DEV:
        d,q=rec.parent(n,a)
        rec.match(d/'field.npz',q['field']['sha'])
        rank=ranks(n,a,args.rank);pin,r=submission(rank)
        assert r['request']['scan']==n and r['request']['field']==q['field']['sha']
        base=dict(field=q['field']['sha'],geometry=r['request']['geometry'],directions=r['request']['directions'],
                  support=rel(rank/'support.npz'),support_sha=r['files']['support.npz'],**pin)
        candidates,aliases=provider(n,a,args,base)
        assert len(candidates)>0
        for key,c in candidates.items():
            assert re.fullmatch(r'[A-Za-z0-9_-]+',key) and c['scan']==n
            rec.match(resolve(c['file']),c['sha'])
        scenes[str(n)]=dict(base=base,candidates=candidates,alias=aliases)
    if args.action=='matrix':
        expected=set(args.arms)
        assert len(expected)==len(args.arms)
        for scene in scenes.values():
            assert all(f'{arm}-{t}' in scene['candidates'] for arm in expected for t in args.steps)
    request=dict(arm=a,tag=args.tag,bank=args.bank,action=args.action,rank=args.rank,scans=list(rec.DEV),
                 **rec.metadata(__file__,sh.__file__,la.__file__))
    rec.put(dest/'inventory.json',dict(request=request,scenes=scenes))
    rec.seal(dest,request,[dest/'inventory.json'])
    book=book_read(args.tag)
    print('LOCK43',args.tag,{n:len(s['candidates']) for n,s in book['scenes'].items()},book['stamp'],flush=True)
def book_read(tag):
    dest=book_dir(tag);q=rec.verify(dest);b=rec.read(dest/'inventory.json')
    assert q['request']==b['request'] and b['request']['tag']==tag
    assert set(b['scenes'])==set(map(str,rec.DEV))
    b['stamp']=rec.sha(dest/'verified.json')
    return b
def reference(b,n):
    scene=b['scenes'][str(n)];spec=scene['base']
    d,q=rec.parent(n,b['request']['arm'])
    v=sh.read(rec.match(d/'field.npz',spec['field']))
    assert sh.geo_digest(v)==spec['geometry']
    with np.load(rec.match(resolve(spec['support']),spec['support_sha']),allow_pickle=False) as f:
        obs={s:f[s] for s in f.files}
    obj=sh.tensors(v)
    obs['directions']=directions_for(obj,torch.as_tensor(obs['centers'],device='cuda'))
    assert tensor_sha(obs['directions'])==spec['directions']
    return v,obj,obs
def candidate(info,geometry,obs):
    rec.match(resolve(info['proof']),info['receipt'])
    p=rec.match(resolve(info['file']),info['sha'])
    if info['mode']=='full':return sh.tensors(sh.read(p))
    assert info['mode'] in ('split','cross')
    y=sh.tensors(sh.read(p,geometry))
    if info['mode']=='split':return y
    with np.load(rec.match(resolve(info['recipe']),info['recipe_sha']),allow_pickle=False) as f:
        weights=torch.as_tensor(f['vis'],device='cuda')
        allow=f['eligible']
    assert tensor_sha(obs['directions'])==info['directions']
    y,mask,_=la.cross(obs['directions'],weights,y,info['degree'])
    assert np.array_equal(np.packbits(sh.numpy(mask)),allow)
    assert {k:tensor_sha(y[k]) for k in sh.COLOR}==info['out']
    return y
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['support','matrix','cross'])
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,default=list(rec.DEV))
    p.add_argument('--aperture',default='K',choices=['K','Native'])
    p.add_argument('--bank',default='v1');p.add_argument('--tag',required=True)
    p.add_argument('--rank',default='support')
    p.add_argument('--arms',nargs='+',default=['Legacy','SH0','SH1','SH2','SH3'])
    p.add_argument('--steps',nargs='+',type=int,default=[24,96,384])
    q=p.parse_args()
    if q.action=='support':
        for n in q.scan:prepare(n,q.aperture,q.tag)
    else:lock(q)
