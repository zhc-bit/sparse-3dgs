"""R43C paired residual check. No evaluation data imported during fitting."""
import os,gc,argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np,torch
from . import r43_piece as piece,r43_record as rec,r43_points as sh,r43_submit as sub
from . import r43_fitter as opt,r43_linear as la

def piece_path(q,n):
    return rec.path('43C-groups-'+q.bank,n,q.aperture)
def arms(L):
    assert L in (2,3)
    return ['PieceLow','PieceHigh'+str(L)]
def proof():
    return rec.metadata(__file__,piece.__file__,opt.__file__,sh.__file__,la.__file__)
def get_sources(q):
    book=sub.book_read(q.main)
    assert book['request']['arm']==q.aperture
    lo,hi=[f'SH{v}-{q.steps[0]}' for v in (1,q.degree)]
    matches={}
    for n in rec.DEV:
        items=book['scenes'][str(n)]['candidates']
        matches[str(n)]={x:items[x]['sha'] for x in (lo,hi)}
        assert items[lo]['budget']==items[hi]['budget']==q.steps[0]
    return dict(lock=book['stamp'],main=q.main,match=matches)
def choice(q):
    req=dict(arm=q.aperture,steps=q.steps[0],degree=q.degree,compare=arms(q.degree),
        bank=q.bank,scans=list(rec.DEV),**get_sources(q),**proof())
    target=rec.base()/'results'/('43C-groups-'+q.bank)/'protocol.json'
    if q.action=='protocol':
        rec.put(target,req)
    assert rec.read(target)==req
    return rec.sha(target)

@torch.no_grad()
def fit(q,n,protocol):
    from . import r43_color as col
    from .r32_motion import precise
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    precise();torch.manual_seed(601);np.random.seed(601)
    t=q.steps[0];L=q.degree
    sign=col.chain(n,q.aperture,q.proof)
    s=col.setup(n,q.aperture)
    ids=arms(L);dest=piece_path(q,n)
    pre=dict(scan=n,arm=q.aperture,pair=ids,parent=s.inputs['base_file'],
             geometry=s.inputs['geometry'],refit=sign,degree=L,steps=t,protocol=protocol,**proof())
    complete=(dest/'verified.json').exists()
    if complete:rec.verify(dest,pre)
    if complete and all((col.root_for(n,s.aperture,k,q.bank)/'verified.json').exists() for k in ids):
        for k in ids:rec.verify(col.root_for(n,s.aperture,k,q.bank))
        print('REUSE43',n,'both piece models',flush=True);return
    rec.put(dest/'request.json',pre)
    torch.cuda.reset_peak_memory_stats();start=col.stopwatch()
    p,low,high,data=piece.prepare(s.field,s.s,L)
    prep=col.stopwatch()-start;hiwater=torch.cuda.max_memory_allocated()
    if not complete:
        with rec.produce(dest/'modes.npz') as f:np.savez_compressed(f,**data)
        rec.seal(dest,pre,[dest/'request.json',dest/'modes.npz'],prep=prep,peak=hiwater,
            summaries=[piece.stats(p,x,s.s[1]) for x in (low,high)])
    else:
        with np.load(dest/'modes.npz',allow_pickle=False) as f:
            for name,x in data.items():assert np.array_equal(f[name],x),name
    seal=rec.verify(dest,pre);print('MODES43',n,low.seg.num,int(low.rank.sum()),int((data['rank']>0).sum()),
        round(prep,3),hiwater,flush=True)
    del data
    for name,method in zip(ids,(low,high)):
        d=col.root_for(n,s.aperture,name,q.bank)
        req=dict(**col.request(s,name,q.bank),piece_code=proof(),degree=method.L,reg=.035,steps=[t],
            proof=sign,protocol=protocol,group=rec.sha(dest/'verified.json'),rank_sha=seal['files']['modes.npz'])
        if (d/'verified.json').exists():rec.verify(d,req);print('REUSE43',name,n);continue
        rec.put(d/'request.json',req)
        torch.cuda.reset_peak_memory_stats();start=col.stopwatch()
        def note(step):print('PIECE_STEP43',n,name,step,flush=True)
        snap,hist,src,diag,shared=piece.run(s.s,s.c0,col.op,p,method,t,prep=prep,notify=note,
              checkpoints=tuple(u for u in opt.STEPS if u<t))
        st=col.stopwatch();item=col.materialize(s,d/f'step{t}.npz',snap)
        with rec.produce(d/'shared.npy') as f:np.save(f,sh.numpy(shared),allow_pickle=False)
        diag['save_s']=col.stopwatch()-st
        files=[d/'request.json',d/item['relative'],d/'shared.npy']
        for fn,table in [('training',hist),('sources',src),('solver',[diag])]:
            out=d/(fn+'.csv');rec.table(out,table);files.append(out)
        rec.seal(d,req,files,snapshots={str(t):item},history=hist,diagnostics=diag,
            peak=max(hiwater,torch.cuda.max_memory_allocated()),io=s.io_s,operator=s.operator_s,
            total=prep+col.stopwatch()-start,torch_reserved=torch.cuda.max_memory_reserved())
        rec.verify(d,req)
        z=hist[-1]
        print('PAIRED43',n,name,t,diag['params'],diag['accepted'],z['fit'],z['full'],z['recovery_error'],flush=True)
        del snap,shared;gc.collect();torch.cuda.empty_cache()

def seal(n,a,args,base):
    md=piece_path(args,n)
    r=rec.verify(md);assert r['request']['parent']==base['field'] and r['request']['protocol']==args.hash
    rows,_=sub.matrix(n,a,args,base)
    assert len(rows)==2 and len(set(x['parameters'] for x in rows.values()))==1
    for x in rows.values():
        path=sub.resolve(x['proof'])
        req=rec.read(path,x['receipt'])['request']
        assert req['group']==rec.sha(md/'verified.json') and req['rank_sha']==r['files']['modes.npz']
        x.update(modes=sub.rel(md/'modes.npz'),modes_sha=r['files']['modes.npz'],protocol=args.hash)
    return rows,{}

def evaluate(q,n):
    from . import r43_score as scoring,r42_serve as renderer
    renderer.check_id()
    book=sub.book_read(q.tag);scene=book['scenes'][str(n)]
    cand=list(scene['candidates'].values());assert len(cand)==2
    assert all(x['protocol']==q.hash and x['modes_sha']==cand[0]['modes_sha'] for x in cand)
    path=rec.match(sub.resolve(cand[0]['modes']),cand[0]['modes_sha'])
    with np.load(path,allow_pickle=False) as f:rank=f['rank']
    regular=scoring.regions
    def augment(info,y,im,sets,ref,obs,zone):
        modes,band=regular(info,y,im,sets,ref,obs,zone)
        seg=piece.array(ref['id'])[piece.array(sets['fg'][0])].astype('i8')
        s=np.zeros_like(seg);ok=seg>=0
        s[ok]=rank[seg[ok]]+1
        assert set(np.unique(s)).issubset({0,1,3,4})
        modes['shared_rank']=(s,('miss','0','1','2','3'))
        return modes,band
    with patch.object(scoring,'regions',augment):scoring.score(n,book,None)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['protocol','fit','seal','score'])
    p.add_argument('--main',default='main');p.add_argument('--aperture',default='K',choices=['K','Native'])
    p.add_argument('--degree',type=int,required=True,choices=[2,3])
    p.add_argument('--steps',type=int,nargs=1,choices=opt.STEPS,required=True)
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    p.add_argument('--tag',default='piece');p.add_argument('--bank',default='piece1')
    p.add_argument('--rank',default='support');p.add_argument('--proof',default='v1')
    q=p.parse_args();q.arms=arms(q.degree)
    assert q.bank.isalnum() and q.tag.isalnum()
    q.hash=choice(q)
    if q.action=='protocol':print('CHOSEN_PAIR43',q.degree,q.steps,q.hash,flush=True)
    elif q.action=='seal':sub.lock(q,seal)
    else:
        assert q.scan and len(set(q.scan))==len(q.scan)
        for n in q.scan:
            if q.action=='fit':fit(q,n,q.hash)
            else:evaluate(q,n)
            gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
