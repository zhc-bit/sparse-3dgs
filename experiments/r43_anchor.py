"""R43 matched parent. Preserve the R42 field byte for byte and evaluate the
new RGB side metrics using the same observation code as every alternative.
The source-side receipt refers to the sealed R42 geometry & color; no copy.
"""
import os,gc,argparse
from unittest.mock import patch
import numpy as np,torch
from . import r43_record as rec,r43_points as sh,r43_submit as sub,r43_fitter as opt

def location(n,a,bank):return rec.path('43C-reference-'+bank,n,a)
@torch.no_grad()
def observe(n,q):
    from . import r43_color as col
    from .r32_motion import precise
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    precise();torch.manual_seed(601);np.random.seed(601)
    a=q.aperture;d=location(n,a,q.bank)
    check=col.chain(n,a,q.proof)
    torch.cuda.reset_peak_memory_stats()
    s=col.setup(n,a);t=col.stopwatch()
    rgbhash=col.reference_sha(s.field)
    req=dict(**col.request(s,'Parent',q.bank),parent_color=rgbhash,refit=check,
        rank=q.rank,observer=rec.metadata(__file__,sub.__file__,opt.__file__))
    with patch.object(col,'setup',lambda m,b:s):sub.prepare(n,a,q.rank)
    rankdir=sub.ranks(n,a,q.rank)
    r=rec.verify(rankdir);assert r['request']['field']==s.inputs['base_file']
    if (d/'verified.json').exists():rec.verify(d,req);print('REUSE43',n,a,'parent');return
    rec.put(d/'request.json',req)
    r0,views=opt.metrics(s.s[0],col.op,col.photo(s.field),s.c0,.035,.035,24)
    rec.table(d/'sources.csv',views)
    rec.seal(d,req,[d/'request.json',d/'sources.csv'],row=r0,rank=rec.sha(rankdir/'verified.json'),
        io=s.io_s,operator=s.operator_s,elapsed=col.stopwatch()-t,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('ANCHOR43',n,a,r0['full'],r0['std'],r0['frac_clip'],flush=True)

def fixed(n,a,q,base):
    d=location(n,a,q.bank);proof,r=sub.submission(d)
    p=r['request']
    assert p['scan']==n and p['arm']==a and p['inputs']['base_file']==base['field']
    assert p['inputs']['geometry']==base['geometry'] and r['rank']==base['receipt']
    j=r['row']
    x=dict(**proof,mode='parent',file=sub.rel(d/'request.json'),sha=r['files']['request.json'],scan=n,
        method='Parent',degree=1,budget=24,parameters=1016064*12,step=24,full=j['full'],std=j['std'])
    return {'Parent':x},{}

def identity(info,geometry,obs):
    assert info['mode']=='parent'
    r=rec.read(sub.resolve(info['proof']),info['receipt'])
    pin=rec.read(sub.resolve(info['file']),info['sha'])
    assert r['request']==pin and pin['inputs']['geometry']==sh.geo_digest(geometry)
    assert all(sub.tensor_sha(geometry[key])==pin['parent_color'][key] for key in sh.COLOR)
    return sh.tensors(geometry)

def score(book,n):
    from . import r43_score as score43,r42_serve
    r42_serve.check_id()
    assert list(book['scenes'][str(n)]['candidates'])==['Parent']
    with patch.object(sub,'candidate',identity):score43.score(n,book,None)
    want=book['request']['arm']
    d=score43.scorepath(book['request']['tag'],n,'Parent')
    v=rec.verify(d)
    assert v['request']['base']==want
    p=rec.base(42)/f'results/views42/scan{n}'/want
    b=rec.read(p/'verified.json');ct=0
    for f,h in v['files'].items():
        if f.endswith('/verified.json'):
            x=rec.read(d/f,h);old=rec.read(p/f,b['files'][f])
            assert x['sha']==old['sha']
            for a in x['metrics']:
                z,=[m for m in old['metrics'] if m['part']==a['part']]
                assert all(a[k]==z[k] for k in ('psnr','mse','ssim','pixels','n','miss','L5','L200'))
            assert all(abs(x0['delta'])==0 for x0 in x['bands'])
            ct+=1
    assert ct==25
    print('PARENT_OK43',want,n,ct,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['observe','seal','score'])
    p.add_argument('--aperture',default='K',choices=['K','Native'])
    p.add_argument('--rank',default='support');p.add_argument('--proof',default='v1')
    p.add_argument('--bank',default='anchor1');p.add_argument('--tag',default='anchor')
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    q=p.parse_args()
    if q.action=='seal':sub.lock(q,fixed);return
    assert q.scan and len(q.scan)==len(set(q.scan))
    for n in q.scan:
        if q.action=='observe':observe(n,q)
        else:score(sub.book_read(q.tag),n)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
