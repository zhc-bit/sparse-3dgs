"""46I worker. Corresponding three-view estimates at the color operator boundary.
Six permutations, equal warm-up, identical two-scale ray operators. No held data.
"""
from . import r46_kerneltrain as A,r46_directcuda as U,r46_checkmem as G
from .r46_kerneltrain import W,Z,D,K,C,R,sh,rec,la,opt,DEV,np,torch,Path,gc,argparse
import time,tempfile,hashlib,itertools,os
OLD='169cd490ac9b93eb3fa85496029dd4a3a3b8a1827644c0e995a01239d0589646'
ARMS=('Dense','Post','Kernel')
def bind(n,t,pin):
    p=A.root(t)/'sealed'
    rec.match(p/'verified.json',pin);q=rec.verify(p)['request']
    for name,h in q['code'].items():rec.match(Path(__file__).parent/name,h)
    assert q['config']==K.profile() and q['tag']==t and n in DEV
    r=A.root(t)/f'scan{n}';rec.match(r/'verified.json',q['pins'][str(n)])
    files=rec.verify(r);assert files['request']['scan']==n
    d=D.root('order1');rec.match(d/'sealed/verified.json',OLD)
    b=rec.verify(d/'sealed')['request'];u=d/f'scan{n}';rec.match(u/'verified.json',b['pins'][str(n)])
    signals=rec.read(r/'front.json')
    assert signals==rec.verify(u)['request']['signals']
    return signals,{'Kernel':files['files']['angles.bin'],'Dense':rec.verify(u/'SH3')['files']['angular.bin']}
def read_dense(f,n,dev):
    a=np.fromfile(f,dtype='<f4',count=n*48).reshape(n,16,3)
    assert not f.read(1) and np.isfinite(a).all()
    x=torch.from_numpy(a).to(device=dev)
    return (x[:,0].contiguous(),x[:,1:].contiguous())
def clocks():
    torch.cuda.synchronize();return time.perf_counter()
@torch.no_grad()
def numerical(m,f,xyz,geom):
    f.seek(0)
    if m=='Dense':
        dc,angular=read_dense(f,len(xyz),xyz.device)
    else:
        q,s,c=Z.decode(f,xyz,geom);dc,angular=q['color'],q['coeff']
        assert s['literal']==0 or m=='Post'
    worst=0.;over=0;total=0.;over2=0;different=0;ma=0.
    with PRIOR.open('rb') as ref:
        for sl in W.slices(len(xyz)):
            p=dc[sl];y=angular[sl]
            x=np.fromfile(ref,dtype='<f4',count=len(p)*48).reshape(-1,16,3)
            assert len(x)==len(p) and np.isfinite(x).all()
            x=torch.as_tensor(x,device=xyz.device)
            c=(x[:,0].double()-p.double()).abs()
            r=x[:,1:].double()-y.double()
            cap=c+sum(torch.linalg.vector_norm(r[:,i:j],dim=1) for i,j in ((0,3),(3,8),(8,15)))
            err=cap.amax(1)
            assert torch.isfinite(err).all()
            worst=max(worst,float(err.max()));over+=int((err>1.e-5).sum());over2+=int((err>2.e-5).sum())
            ma=max(ma,float(c.max()));total+=float(err.sum());different+=int((err>0.).sum())
        assert not ref.read(1)
    return dict(worst=worst,average=total/len(xyz),over=over,over2=over2,dc=ma,different=different)
def one(m,S,c0,center,xyz,geom,folder):
    gc.collect();torch.cuda.synchronize()
    b0=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    with tempfile.NamedTemporaryFile(mode='w+b',dir=folder,prefix='trial-',delete=True) as f:
        a0=clocks()
        if m=='Kernel':
            data,h,y,d=A.fit(S,c0)
            prep,update,probe,pack=d['prep'],d['iterate'],d['probe'],d['pack']
        else:
            obj={}
            def out(t,photo,chosen,*args):
                assert t==24;obj.update(photo)
            h,y,d=opt.run('SH3',S,c0,C.op,out,steps=(24,),reg=.035)
            prep,update,probe,pack=d['prep'],d['iters_s'],d['probes_s'],0.
        assert len(h)==6 and h[-1]['step']==24 and len(y)==36
        a1=clocks();p1=torch.cuda.max_memory_allocated()
        if m=='Kernel':
            stat=W.store(f,data,center,geom)
            del data
        elif m=='Post':
            q=sh.fold(obj)
            stat=Z.encode(f,xyz,center,q['color'],q['coeff'],geom)
            del obj,q
        else:
            fold=sh.fold(obj)
            # Same 16x3 ordered FP32 records as D.pieces, without indexing a
            # second copy of an identically sized all-degree-3 array.
            a=np.concatenate((sh.numpy(fold['color'])[:,None],sh.numpy(fold['coeff'])),axis=1)
            assert a.shape==(len(xyz),16,3) and a.dtype==np.float32 and np.isfinite(a).all()
            f.write(a.astype('<f4',copy=False).tobytes())
            stat={'size':192*len(xyz)};del obj,fold,a
        f.flush();a2=clocks();os.fsync(f.fileno());a3=clocks()
        p2=torch.cuda.max_memory_allocated()
        assert f.tell()==stat['size']
        f.seek(0);path=Path(f.name)
        torch.cuda.reset_peak_memory_stats();r0=torch.cuda.memory_allocated()
        a4=clocks()
        if m=='Dense':q=read_dense(f,len(xyz),xyz.device)
        else:q=U.stream(path,len(xyz),geom,device=xyz.device)
        a5=clocks();r1=torch.cuda.max_memory_allocated()
        size=U.nbytes(q);del q
        digest=rec.sha(path);errors=numerical(m,f,xyz,geom)
    return dict(arm=m,init=b0,fit_extra=p1-b0,through_extra=p2-b0,read_extra=r1-r0,gpu_appearance=size,
        prep=prep,updates=update,probe=probe,final=pack,solve=a1-a0,encode=a2-a1,sync=a3-a2,
        durable=a3-a0,read=a5-a4,ready=a3-a0+a5-a4,bytes=stat['size'],digest=digest,
        train=h[-1]['full'],obj=h[-1]['obj'],fallback=stat.get('literal',0),**errors)
@torch.no_grad()
def run(n,t,h,out):
    assert out==out.resolve() and out.parent.parent==rec.base(46)/'results/46I-fit-time'
    global PRIOR
    signals,hashes=bind(n,t,h)
    PRIOR=D.root('order1')/f'scan{n}/SH3/angular.bin';rec.match(PRIOR,hashes['Dense'])
    first={}
    s=C.setup(n,K.NATIVE);assert s.inputs==signals
    xyz=s.field['xyz'];S=s.s;c0=s.c0;g=s.inputs['geometry'];center=A.centers(S,xyz)
    del s;gc.collect();torch.cuda.empty_cache()
    seq=list(itertools.permutations(ARMS));offset=DEV.index(n)
    seq=[seq[offset]]+seq[offset:]+seq[:offset]
    rows=[]
    for j,order in enumerate(seq):
        for i,m in enumerate(order):
            r=one(m,S,c0,center,xyz,g,out)
            if m not in first:first[m]=r['digest']
            rows.append(dict(scan=n,repeat=j,position=i,old=int(r['digest']==hashes[m]) if m in hashes else -1,
                same=int(r['digest']==first[m]),**r))
        print('FIT_CLOCK',n,j,round(sum(r['durable'] for r in rows[-3:]),3),flush=True)
    rec.table(out/'raw.csv',rows)
    assert len(rows)==21 and all(len({r[k] for r in rows if r['arm']==m})==1 for m in ('Dense','Kernel') for k in ['bytes','gpu_appearance'])
    for r in rows:assert len(r['digest'])==64 and r['bytes']>0 and r['gpu_appearance']>0 and r['over']>=r['over2']
    assert len({r['init'] for r in rows if r['repeat']>0})==1,{r['init'] for r in rows}
    a=G.challenge(259);assert G.verify(a,259)
    rec.put(out/'identity.json',a)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scan',type=int,choices=DEV)
    p.add_argument('tag');p.add_argument('seal');p.add_argument('out',type=Path)
    a=p.parse_args();assert __debug__;R.setup();run(a.scan,a.tag,a.seal,a.out)
