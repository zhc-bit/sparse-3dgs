"""44G3c. Append SH3 donors physically. The secondary-layer switch is a separate renderer.
Use a continuous, camera-centre-based source gate with no test-view parameters.
"""
from . import r44_sparsepick as S,r44_backlayer as B
from .r44_sparsepick import A,R,L,P,sh,eq,rec,torch,np,Path,DEV,time,gc,csv,argparse,ORDERS
from unittest.mock import patch
MODE=('Local',)
def subset(obj,i):
    return {k:t[i].contiguous() for k,t in obj.items()}
def anchors(E):
    a=np.stack([P.center(e) for e in E])
    w=float(np.linalg.norm(a[None]-a[:,None],axis=-1).max())
    assert a.shape==(3,3) and w>0.
    return a,w
def ease(x):
    s=max(0.,min(1.,4.*x))
    return s*s*(3.-2.*s)
def amplitude(ctx,v):
    c,m=ctx
    y=ease(np.linalg.norm(c-P.center(v.e),axis=-1).min()/m)
    if v.role=='source':assert y==0.
    return float(y)
def bound(n,a,ids):
    i=B.move(ids.copy());z=i.float()*0.
    assert i.ndim==1 and i.dtype==torch.long
    return dict(row=i,ix=i,base=z,proxy=z[None],layer=tuple(a[k][i] for k in ('xyz','quat','scale','color','axis')),f=0.,scan=n)
def frozen(ctx,donor):
    def weights(a,v,mode):
        assert mode==MODE
        if len(a['row']):
            _,a['layer']=R.forward(subset(donor,a['row']),v)
        w=amplitude(ctx,v)
        return dict(Local=torch.full_like(a['base'],w))
    return weights
def joint(v,cam,G,other,ctx):
    if not len(other['xyz']):return B.render(v,cam,G)
    _,layer=R.forward(other,v);w=amplitude(ctx,v)
    a=dict(layer=layer,row=other['xyz'])
    return B.render(v,cam,B.combine(G,a,torch.full_like(layer[-1][:,0],w)))
def reserve(v,main,obj,ctx):
    # Independent layer. Only replace rays with no parent median.
    if not len(obj['xyz']):return main
    w=amplitude(ctx,v)
    if not w:return main
    cam,(x,q,s,c,op)=R.forward(obj,v)
    aux=B.render(v,cam,(x,q,s,c,(op*w).contiguous()))
    mask=(main['id']<0)&(aux['id']>=0)
    out={k:torch.where(mask[:,:,None] if k=='rgb' else mask,aux[k],main[k]) for k in main}
    return out
def blob(p,donor,ids,kept):
    # Self-contained SH3 rows. One copy of raw donors plus a mask for the joint pass.
    live=np.isin(ids,kept)
    assert np.array_equal(ids[live],kept)
    raw={k:sh.numpy(x) for k,x in subset(donor,B.move(ids)).items()}
    assert sh.inspect(raw)==(len(ids),3)
    with rec.produce(p) as f:np.savez_compressed(f,row=ids,keep=live,**raw)
    with np.load(p,allow_pickle=False) as f:
        assert np.array_equal(ids,f['row']) and np.array_equal(live,f['keep'])
        data={k:f[k] for k in raw}
        assert all(x.tobytes()==data[k].tobytes() for k,x in raw.items())
    return L.digest(data),sum(x.nbytes for x in raw.values()),sum(x.nbytes//len(x)*len(kept) for x in raw.values())
def recover(p,donor,idx):
    with np.load(p,allow_pickle=False) as f:
        raw=dict(f)
    keep=raw.pop('keep');old=raw.pop('row')
    assert keep.dtype==bool and len(old)==len(keep) and np.array_equal(idx,old)
    assert sh.inspect(raw)==(len(idx),3)
    raw=sh.tensors(raw);ix=B.move(idx.copy())
    assert all(torch.equal(raw[k],v[ix]) for k,v in donor.items())
    return raw,subset(raw,B.move(keep)),old[keep]
def dirs(t,n,key):
    assert n in DEV and key in ORDERS
    return S.root(t)/'guard'/f'scan{n}'/key
def request(n,key,t,src,h):
    return dict(scan=n,key=key,tag=t,source=src,selection=h,training=S.PIN,gate='min-centre/baseline,smoothstep,quarter',
                **R.meta(__file__,S.__file__,B.__file__,B.rollback.__file__,B.masks.__file__,B.guard.__file__,B.aperture.__file__,A.__file__))
def one(n,key,t,src,h,idx,X,stable,donor,dev,ctx):
    ts=R.now();torch.cuda.reset_peak_memory_stats()
    out=dirs(t,n,key);req=request(n,key,t,src,h)
    if (out/'verified.json').exists():rec.verify(out,req);return
    rec.put(out/'request.json',req)
    a=bound(n,donor,idx)
    trace=[];history=[]
    with patch.object(B,'weights',frozen(ctx,donor)):
        for j in range(3):
            a,changes,log=B.guardall(dev,X,stable,a,MODE)
            trace+=[dict(phase=j,**r) for r in changes]
            history+=[dict(phase=j,**r) for r in log]
            ok,virtual,data=B.admits(X,a,MODE)
            if ok.all():break
            if j==2:ok.zero_()
            trace.append(dict(phase=j,reason='inactive' if j!=2 else 'inactive-limit',rejected=sh.numpy(a['row'][~ok]).tolist()))
            a=B.reduced(a,torch.where(ok)[0])
        else:
            assert not len(a['row'])
            ok,virtual,data=B.admits(X,a,MODE)
        assert len(a['row'])==len(ok) and ok.all()
        ids=sh.numpy(a['row']);removed=[i for z in trace for i in z['rejected']]
        np.testing.assert_array_equal(np.sort(np.r_[ids,np.asarray(removed,'i8')]),idx)
        sha,bs,bb=blob(out/'delta.npz',donor,idx,ids)
        raw,post,kept=recover(out/'delta.npz',donor,idx)
        assert np.array_equal(ids,kept)
        check=B.replay(X,stable,bound(n,donor,kept),MODE)
        assert all(x['passed'] for x in check) and len(check)==36
    files=[out/'request.json',out/'delta.npz']
    rec.put(out/'trace.json',dict(rounds=trace,history=history));files.append(out/'trace.json')
    # Disjoint, locally indexed auxiliary ids suffice here. Preserve every original hit.
    aux=[]
    for v in R.cameras(X):
        main=R.render(X.obj,v);w=amplitude(ctx,v);mask=main['id']>=0
        r=dict(view=v.key,release=w,role=v.role,total=int((~mask).sum()))
        for name,z in [('before',raw),('after',post)]:
            y=reserve(v,main,z,ctx)
            for k in ('id','alpha','z','rgb'):assert torch.equal(y[k][mask],main[k][mask])
            r[name]=int((~mask&(y['id']>=0)).sum())
            if v.role=='source':assert not r[name] and all(torch.equal(y[k],main[k]) for k in main)
        aux.append(r)
    for k,rows in [('replay',check),('virtual',virtual),('alternate',aux)]:
        p=out/(k+'.csv');rec.table(p,rows);files.append(p)
    stats=dict(scan=n,arm=key,chosen=len(idx),kept=len(kept),removed=len(removed),
        median=int((data['median_Local'].max(0)>0).sum()),new=sum(r['new'] for r in virtual),
        lost=sum(r['lost'] for r in virtual),swaps=sum(r['flips'] for r in virtual),moved_old=sum(r['raised_old'] for r in virtual),
        reserve=sum(r['before'] for r in aux),reserve_kept=sum(r['after'] for r in aux),violations=sum(r['bad'] for r in check),
        initial=sum(r['bad'] for r in history if r['phase']==0 and r['iteration']==0),
        size=bs,raw_kept=bb,packed=(out/'delta.npz').stat().st_size,seconds=R.now()-ts,peak=torch.cuda.max_memory_allocated())
    rec.seal(out,req,files,stats=stats,data=sha,ptx=dev.sha,parent=X.s.fingerprint);rec.verify(out,req)
    print('SPARSE_KEEP',n,key,len(idx),len(kept),stats['new'],stats['lost'],round(stats['seconds'],2),flush=True)
def run(n,t,src):
    d,h=S.load(n,src)
    X,donor,z=A.load(n,'pair1',S.PIN);u=z['Full'];stable=u['legacy']|u['dual']
    ctx=anchors(X.E)
    dev=B.aperture.engine(n,t)
    for key in ORDERS:
        one(n,key,t,src,h,d[key],X,stable,donor,dev,ctx);gc.collect();torch.cuda.empty_cache()
def seal(t,src):
    pins={};records=[]
    for n in DEV:
        ix,h=S.load(n,src);p={}
        for k in ORDERS:
            d=dirs(t,n,k);q=rec.verify(d)
            a=q['request'];r=q['stats']
            assert a['source']==src and a['selection']==h and a['training']==S.PIN and a['tag']==t
            assert r['scan']==n and r['arm']==k and r['violations']==0 and r['chosen']==len(ix[k])
            for fn,dg in a['code'].items():rec.match(Path(__file__).parent/fn,dg)
            p[k]=rec.sha(d/'verified.json');records.append(r)
        pins[str(n)]=p
    d=S.root(t)/'sealed';req=dict(tag=t,source=src,training=S.PIN,pins=pins,**R.meta(__file__,S.__file__,B.__file__))
    rec.table(d/'guard.csv',records);rec.seal(d,req,[d/'guard.csv']);rec.verify(d,req)
    print('SPARSE_LOCK',rec.sha(d/'verified.json'),flush=True)
def test():
    assert ease(0)==0. and ease(.25)==1. and ease(.125)==.5
    E=np.repeat(np.eye(4)[None],3,axis=0);E[0,0,3]=-1;E[1,1,3]=1
    ctx=anchors(E)
    for e in E:assert not amplitude(ctx,P.View('src',np.eye(3),e,504,672,'source',0))
    z=E[2].copy();z[0,3]=1.
    assert amplitude(ctx,P.View('mid',np.eye(3),z,504,672,'near',0))==1.
    print('SPARSE_GUARD_TEST',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=('test','run','seal'))
    p.add_argument('--tag',default='guard1');p.add_argument('--src',default='rank1')
    p.add_argument('--scan',nargs='+',type=int,choices=DEV,default=list(DEV))
    a=p.parse_args();assert __debug__
    if a.step=='test':test()
    elif a.step=='seal':seal(a.tag,a.src)
    else:
        R.setup();R.renderer.check_id()
        for n in a.scan:run(n,a.tag,a.src);gc.collect();torch.cuda.empty_cache()
