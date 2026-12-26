"""51A. Sealed event decoder plus score-only first-error routing.
Full events use a deterministic recipe with a digest over every byte and
a second independent process replay. Retain dense decisions for D2S audit.
"""
from r51_layers import *
import r51_layers as L,r48_mesh as Mesh
from collections import defaultdict
from statistics import mean
ROOT=J/'results/51A'
SELF=sha(Path(__file__).resolve())
KEYS='empty misplaced missed early late extraction right unresolved'.split()
PARTS='whole inframe outside partial hidden single multi fg common'.split()
TOLS=[1,5,20]
FIELDS='count L200 field_valid field_abs mesh_L200 mesh_valid mesh_abs upper_L200 p5 pre late5 transmittance closestT first5 mode5'.split()
def view_of(kv,ex):return eng.P.View('score',kv,ex,1200,1600,'readout',-1)
def folder(n,v):return ROOT/f'scan{n}/v{v}'
def mesh_depth(scene,kv,ex,idx):
    c,q=D.rays(kv,ex,idx)
    ray=Mesh.o.core.Tensor.from_numpy(torch.cat([c.expand_as(q),q],1).float().contiguous().cpu().numpy())
    t=Mesh.cast(scene,ray)[0]
    zm=torch.as_tensor(t.numpy(),device='cuda').double()*1000.
    assert (zm>1).all()
    return zm
def classify(b,ne,y,z,zm,tol):
    empty=b['ptr'].diff()==0
    absent=(ne[:,0]>tol)
    miss=~z.isfinite()
    err=(z-y).abs()>tol
    extraction=(zm-y).abs()>tol
    kind=torch.full_like(b['pix'],6,dtype=torch.uint8)
    kind[extraction]=5;kind[err]=4;kind[z<y-tol]=3
    kind[miss]=2;kind[absent]=1;kind[empty]=0
    # Single-precision z and millimetre conversion differ at tolerance ties.
    kind[b['disagree']|(absent&~err)]=7
    return kind
def parts(l):
    fg,vis,common=l[:3]
    return [torch.ones_like(vis).bool(),vis>0,vis==0,vis==1,vis==2,vis==3,vis==4,fg.bool(),(fg*common).bool()]
def measure(n,v,lab,b,ne,truth,z,zm):
    ps=parts(lab);tr=b['trace']
    fe=(z-truth).abs();me=(zm-truth).abs();fv=fe.isfinite();mv=me.isfinite()
    terms=torch.stack([torch.ones_like(fe),fe.clamp_max(200),fv,fe.masked_fill(~fv,0),me.clamp_max(200),mv,me.masked_fill(~mv,0),
              ne[:,0].clamp_max(200),ne[:,2],ne[:,3],ne[:,4],tr[:,0],ne[:,5],(tr[:,3]-truth).abs()<=5,(tr[:,4]-truth).abs()<=5]).double()
    assert len(FIELDS)==len(terms)
    assert (ne[:,0][fv].double()<=fe[fv]+.1).logical_or(b['disagree'][fv]).all()
    assert (terms[8:12].sum(0)-1.).abs().max()<2.e-5
    rows=[];codes=[]
    for t in TOLS:
        kind=classify(b,ne,truth,z,zm,t)
        codes.append(kind)
        bins=torch.arange(len(KEYS),device='cuda')[:,None]==kind[None,:]
        # Dgemm avoids imprecise large float32 histograms. No TF32 reduction.
        for part,mask in zip(PARTS,ps):
            xx=((bins&mask[None,:]).double()@terms.T).cpu().tolist()
            ct=sum(int(a[0]) for a in xx);assert ct==int(mask.sum())
            for name,a in zip(KEYS,xx):
                rows.append(dict(scan=n,camera=v,part=part,tol=t,cause=name,denom=ct,**dict(zip(FIELDS,a))))
    return rows,torch.stack(codes)
def arr(x):return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
def capture(e,f,kv,ex,idx):
    r,buf=recorded(f,view_of(kv,ex));b=stream(e,idx,r,buf)
    return r,b,digest(saved(b))
def decode(e,f,n,v):
    d=folder(n,v);note=R.verify(d)
    with np.load(d/'camera.npz') as ar:
        idx=torch.as_tensor(np.flatnonzero(np.unpackbits(ar['valid'])),device='cuda')
        r,b,mem=capture(e,f,ar['K'],ar['E'],idx)
        assert mem==note['stream'] and note['layers']==len(b['uid']),(mem,note['stream'],n,v)
    return b
def perview(n,v,kv,ex,y,src,req,e,f,scene):
    loc=folder(n,v)
    valid=y>0;idx=valid.flatten().nonzero().flatten()
    fixed=D.OUT/f'field/scan{n}/labels{v}.npz'
    note=dict(req,view=int(v),fixed=sha(fixed))
    if (loc/'verified.json').exists():return R.verify(loc,note)
    with np.load(fixed) as h:
        assert np.array_equal(h['valid'],np.packbits(arr(valid)))
        lab=k.T(h['label'],torch.uint8)
        assert lab.shape==(8,len(idx))
    R.put(loc/'request.json',note)
    r,b,mem=capture(e,f,kv,ex,idx)
    z=D.states(r,idx);zm=mesh_depth(scene,kv,ex,idx)
    truth=y.flatten()[idx].double()
    ne,best=nearest(e,b,truth)
    rows,codes=measure(n,v,lab,b,ne,truth,z,zm)
    sample_event(loc,v,b,1024)
    ix=torch.arange(0,len(idx),1024,device='cuda')
    with R.produce(loc/'camera.npz') as a:
        np.savez_compressed(a,K=arr(kv),E=arr(ex),valid=np.packbits(arr(valid)))
    with R.produce(loc/'audit.npz') as a:
        np.savez_compressed(a,code=arr(codes),closest=arr(ne[ix]),ordinal=arr(best[ix]),y=arr(truth[ix]),mesh=arr(zm[ix]))
    R.table(loc/'parts.csv',rows)
    return R.seal(loc,note,B.allfiles(loc),stream=mem,pixels=len(idx),layers=len(b['uid']),maxlayers=int(b['ptr'].diff().max()),
        discrepancy=int(b['disagree'].sum()),normalization=float(b['err'].max()),alpha=float(b['drift'].max()),
        reordered=int((b['trace'][:,6]>0).sum()),peak=torch.cuda.max_memory_allocated())
def stat(n,bank):
    acc=defaultdict(list)
    for v,*_ in bank:
        loc=folder(n,v);R.verify(loc)
        for a in D.table(loc/'parts.csv'):
            if int(a['denom']):acc[(a['part'],int(a['tol']),a['cause'])].append(a)
    ret=[]
    for (p,t,c),a in acc.items():
        r=dict(scan=n,part=p,tol=t,cause=c,cameras=len(a),denom=sum(int(x['denom']) for x in a))
        r.update({k:mean(float(x[k])/int(x['denom']) for x in a) for k in FIELDS})
        r['total']=sum(int(float(x['count'])) for x in a)
        ret.append(r)
    return ret
def summary(rows,part='inframe',t=5):
    a={x['cause']:x for x in rows if x['part']==part and x['tol']==t}
    assert set(a)==set(KEYS) and abs(sum(x['count'] for x in a.values())-1)<1e-8
    total=sum(x['L200'] for x in a.values())
    return dict(share=(a['empty']['L200']+a['misplaced']['L200'])/total,total=total,
        blank=a['empty']['count'],misplaced=a['misplaced']['count'],miss=a['missed']['count'],early=a['early']['count'],
        late=a['late']['count'],extraction=a['extraction']['count'],right=a['right']['count'],unknown=a['unresolved']['count'],
        bestL=sum(x['upper_L200'] for x in a.values()),meshL=sum(x['mesh_L200'] for x in a.values()))
@torch.no_grad()
def run(group,mode='write'):
    assert group in ('dev','six') and mode in ('write','replay')
    start=time.monotonic();torch.set_num_threads(2);eng.setup()
    e=engine();pin,pack=E.records(J/'results/48B',group,['111'])
    protocol=dict(program=SELF,raster=L.VERSION,readout=sha(D.HERE),mesh=sha(Mesh.SELF),parent=pin,group=group,
        primary=5,tols=TOLS,unit='mm along camera Z',order=KEYS,threshold='.86*footprint>=1/255. include behind renderer termination',
        layout='first geometric, then misses, median displacement, mesh conditional on correct median, otherwise correct. Ties or mismatches unresolved',
        cap=200,gate='mean per-scene share of empty+misplaced in vis>0 field L200 > .5 AND > .5 on 3/4 dev. 1,20 sensitivity only.',
        events='pix,ptr,uid,table[z,raw alpha,effective alpha,T before,p,cdf],trace[Tend,cdf,median,first,mode,active,reversals],median[id,order],official id',
        decoder='decode(e,M.fetched(...),n,v); own camera,mask,immutable field,original rasterizer. Hash over every layer, store each 1024th full stack',
        torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name())
    plan=ROOT/(group+'.json');R.put(plan,protocol)
    tall=[];counts=[];sums=[];locks={}
    for n in sets[group]:
        torch.cuda.reset_peak_memory_stats()
        q,src=pack['111'][n];f=M.fetched(src,q['model'])
        base=D.OUT/'field'/f'scan{n}';R.verify(base);d=ROOT/f'scan{n}'
        note=dict(plan=sha(plan),scan=n,field=q['model'],mesh=q['mesh'],ground=sha(base/'verified.json'))
        if mode=='write':
            bank,_=E.A.E.bank(n);assert len(bank)==25
            _,w,_=B.inputs(n);scene=Mesh.build(src,w)
            cams=[int(b[0]) for b in bank]
        else:
            reg=read(ROOT/(group+'-sealed.json'))
            cams=read(d/'index.json',reg[str(n)])['cameras']
        docs={}
        for i,v in enumerate(cams):
            loc=folder(n,v)
            if mode=='write':
                _,kv,ex,_,y,_=bank[i]
                h=perview(n,v,kv,ex,y,src,note,e,f,scene)
            else:
                h=R.verify(loc);assert h['request']['field']==q['model']
                b=decode(e,f,n,v)
                assert (len(b['pix']),len(b['uid']))==(h['pixels'],h['layers']);del b
            docs[str(v)]=sha(loc/'verified.json')
            counts.append(dict(scan=n,camera=v,**{x:h[x] for x in ('pixels','layers','maxlayers','discrepancy','normalization','alpha','reordered','peak','stream')}))
            if i==0 or (i+1)%5==0:print('EVENT',mode,n,v,i+1,h['layers'],h['discrepancy'],round(time.monotonic()-start,1),flush=True)
        R.put(d/'index.json',dict(request=note,cameras=cams,hashes=docs));locks[str(n)]=sha(d/'index.json')
        if mode=='write':
            a=stat(n,bank);tall+=a
            for part in ['inframe','whole','single','multi','fg','common']:
                for t in TOLS:
                    if any(x['part']==part for x in a):sums.append(dict(scan=n,part=part,tol=t,**summary(a,part,t)))
            s=summary(a);print('LOCATION',n,*[round(x,7) for x in s.values()],flush=True)
            del bank,w,scene,y
        del f;gc.collect();torch.cuda.empty_cache()
    R.table(ROOT/(group+'-events.csv'),counts)
    if mode=='write':
        R.table(ROOT/(group+'-causes.csv'),tall);R.table(ROOT/(group+'-summary.csv'),sums)
        keys=[x for x in sums[0] if x not in ('scan','part','tol')]
        rows=[]
        for p in ('inframe','whole','single','multi','fg','common'):
            for t in TOLS:
                sub=[x for x in sums if x['part']==p and x['tol']==t]
                if sub:rows.append(dict(part=p,tol=t,scenes=len(sub),**{k:mean(x[k] for x in sub) for k in keys}))
        R.table(ROOT/(group+'-means.csv'),rows)
        a=[x for x in sums if x['part']=='inframe' and x['tol']==5]
        m=mean(x['share'] for x in a);cnt=sum(x['share']>.5 for x in a)
        assert len(a)==len(sets[group])
        gate=dict(mean=m,above=cnt,group=group,open51C=(m>.5 and cnt>=3) if group=='dev' else None)
        R.put(ROOT/(group+'-decision.json'),gate)
        print('PRIMARY',group,gate,flush=True)
        for r in rows:
            if r['tol']==5:print('R51',r['part'],*[round(r[k],7) for k in keys],flush=True)
    R.put(ROOT/(group+'-sealed.json'),locks)
    meta=dict(cameras=len(counts),rays=sum(x['pixels'] for x in counts),layers=sum(x['layers'] for x in counts),
        disagreement=sum(x['discrepancy'] for x in counts),worst_mass=max(x['normalization'] for x in counts),
        plan=sha(plan),event_hash=sha(ROOT/(group+'-events.csv')),indices=sha(ROOT/(group+'-sealed.json')))
    R.put(ROOT/(group+'-'+mode+'.json'),meta);print('COMPLETE',group,mode,meta,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
