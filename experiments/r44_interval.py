"""R44G1. Error attribution and order-preserving opacity bounds on a sealed parent.
Readout only. No GT-dependent action, point or prediction is exported.
"""
from . import r44_limits as M
from .r44_limits import rec,R,N,B,ind,base,reg,LOCKS,SETS,aperture,sh,L,gc,torch,np,time,argparse
from statistics import mean
from pathlib import Path
import csv,itertools,hashlib
O=B.O
DIMS=16
SOURCE=aperture.PROGRAM+r"""
extern "C" __global__ void possible44(const int *ptr,const int *ids,const float *h,const float *z,
    const float *a,const int *fixed,const float *y,float *out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float *v=out+16*i;
    v[0]=-1.f;v[1]=-1.f;
    for(int k=2;k<8;k++)v[k]=1.e7f;
    for(int k=8;k<16;k++)v[k]=-1.f;
    if(y[i]<=0.f)return;
    float tr=1.f;
    double low=1.,wlo=1.,whi=1.;
    float q[6]={1.f,1.f,1.f,1.f,1.f,1.f};
    const float cut=1.f/255.f;
    for(int j=ptr[i];j<ptr[i+1];j++){
       int id=ids[j];bool lock=fixed[id]!=0;
       float k=h[j],s=a[id],p=s*k; if(p<cut)p=0.f;
       float alt=.86f*k;double old=tr;
       double hi=whi;
       low*=1.-(double)alt;
       wlo*=1.-(double)(lock?p:alt);
       whi*=1.-(double)(lock?p:0.f);
       tr*=1.f-p;
       float d=fabsf(z[j]-y[i]);
       // 2,3,4 = only increase, only decrease, both. 5,6,7 additionally freeze all stable material.
       if(low<=.50001){
          if(old>=.49999)v[2]=fminf(v[2],d);
          v[4]=fminf(v[4],d);
       }
       if(p>0.f && tr<=.50001f)v[3]=fminf(v[3],d);
       if(!lock||p>0.f){
          if(wlo<=.50001 && old>=.49999)v[5]=fminf(v[5],d);
          if(tr<=.50001f && hi>=.49999 && p>0.f)v[6]=fminf(v[6],d);
          if(wlo<=.50001 && hi>=.49999)v[7]=fminf(v[7],d);
       }
       if(old>.5 && tr<=.5f){v[0]=z[j];v[1]=(float)id;}
       if(p>0.f)v[14]=fminf(v[14]<0?1.e7f:v[14],d);
       v[15]=fminf(v[15]<0?1.e7f:v[15],d);
       float r=1.f-s,r2=r*r;
       float f[3]={1.f-sqrtf(r),fminf(.86f,1.f-r2),fminf(.86f,1.f-r2*r2)};
       for(int b=0;b<6;b++){
          if(q[b]<=.5f)continue;
          float w=b>=3&&lock?p:k*f[b%3];
          if(w<cut)continue;
          q[b]*=1.f-w;
          if(q[b]<=.5f)v[8+b]=z[j];
       }
    }
}
"""
def engine(n,t):
    return O.Device(R.location(n,t,'44G-interval-engine'),SOURCE,('collect','budgets','levy35','clip44','possible44'))
def solve(dev,events,alpha,fixed,y):
    m=y.numel()
    assert len(events['ptr'])==m+1 and fixed.numel()==alpha.numel()
    buf=y.new_empty(m,DIMS,dtype=torch.float32)
    dev('possible44',m,events['ptr'],events['ids'],events['g'],events['z'],alpha.flatten().contiguous(),
        fixed.flatten().int().contiguous(),y.flatten().float().contiguous(),buf,m)
    assert torch.isfinite(buf).all()
    return buf
def test(dev):
    # Exhaustive small cases. Every discrete assignment reaching a depth must lie within the envelope.
    rng=np.random.default_rng(6071);events=[];truth=[];fixed=[];alpha=[];ptr=[0]
    for n in [0,1,1,2,2,3,4,5]*6:
        occ=rng.choice([0.,.003,.03,.12,.26,.56,.8],n)
        h=rng.choice([.6,.9,1.,.01,.8],n)
        dep=600.+rng.permutation(n)*7
        truth.append(596.+rng.integers(0,40))
        events+=list(zip(h,dep));alpha+=list(occ);fixed+=list(rng.integers(0,2,n));ptr.append(len(alpha))
    T=lambda a,dt=torch.float32:torch.as_tensor(a,dtype=dt,device='cuda').contiguous()
    full=dict(ptr=T(ptr,torch.int32),ids=T(np.arange(len(alpha)),torch.int32),
              g=T([r[0] for r in events]),z=T([r[1] for r in events]))
    y=T(truth);a=T(alpha);x=solve(dev,full,a,T(fixed),y).cpu().numpy()
    tests=0
    for i,(u,v) in enumerate(zip(ptr,ptr[1:])):
        k=np.array([r[0] for r in events[u:v]]);z=np.array([r[1] for r in events[u:v]])
        w=np.array(alpha[u:v]);s=np.array(fixed[u:v],bool)
        def read(values):
            p=values*k;p[p<1/255]=0
            ids,=np.where(np.cumprod(1.-p)<=.5)
            return z[ids[0]] if len(ids) else -1
        assert x[i,0]==read(w)
        for j in range(6):
            typ=j%3
            choices=[(q,) if j>=3 and f else (q,.86) if typ==0 else (0.,q) if typ==1 else (0.,q,.86) for q,f in zip(w,s)]
            for y0 in itertools.product(*choices):
                h=read(np.asarray(y0));tests+=1
                if h>=0:assert x[i,2+j]<=abs(h-truth[i])+1.e-4,(i,j,x[i],h,y0)
            t=(.5,2.,4.)[typ];m=np.minimum(.86,1.-(1.-w)**t)
            if j>=3:m[s]=w[s]
            assert x[i,8+j]==read(m),(i,j)
    print('INTERVAL_TEST',len(truth),tests,dev.sha,flush=True)

BOUNDS=('up','down','free','weakup','weakdown','weak')
RULES=('half','double','four','weakhalf','weakdouble','weakfour')
def compare(dev,n,v,G,pred,proof,y,mask,zone,stable):
    assert set(proof['sha'])==set(pred)
    assert all(N.msha(pred[k])==h for k,h in proof['sha'].items()),(n,v.key,'replay')
    target,=[x for x in proof['metrics'] if x['part']=='fg']
    mask=mask.bool();size=int(mask.sum());yy=y[mask].double()
    assert len(zone)==size==target['n'] and int((zone%8).max())<6
    events,check=O.incidence(dev,v.k,v.e,v.height,v.width,G,1)
    assert check['changed']<.001*v.height*v.width and check['mean_c']<.0001
    assert G[4].min()>=0 and G[4].max()<=.860001
    assert torch.equal(events['aa'],pred['alpha'].flatten())
    assert torch.equal((events['aa']>=.5).reshape(mask.shape),pred['id']>=0)
    same=events['aa']>=.5
    assert torch.equal(events['za'][same],pred['z'].flatten()[same]*1000.)
    out=solve(dev,events,G[-1],stable,torch.where(mask,y,0.))[mask.flatten()]
    del events
    original=pred['z'][mask].double()*1000.;old=pred['id'][mask].long()
    m=old<0;locked=(~m)&stable[old.clamp_min(0)]
    gap=original-yy;err=gap.abs().clamp_max(200.);err[m]=200.
    mismatch=(old!=out[:,1].long())|((~m)&((out[:,0].double()-original).abs()>.05))
    assert int(m.sum())==target['miss'] and abs(float(err.mean())-target['L200'])<1.e-5
    assert int((err<=5).sum())==int(target['within5'])
    energy=pred['alpha'][mask]
    selectors={'all':torch.ones_like(m)}
    selectors.update({'area'+str(i):(zone%8)==i for i in range(6)})
    selectors.update(miss=m,early=(~m)&(gap< -20.),late=(~m)&(gap>20.),inside=err<=20,
        protected=locked,unprotected=~locked,approx=mismatch,stableMismatch=mismatch&locked)
    # Fixed-footprint feasibility, cap=.86. Blank, too thin, wrong layer, or a plausible hit.
    overlap=out[:,15]>=0;possible=out[:,4]<1.e6
    assert not (possible&~overlap).any()
    g=dict(no_event=m&~overlap,insufficient=m&overlap&~possible,
        misplaced=m&possible&(out[:,4]>5),layer5=m&possible&(out[:,4]<=5))
    assert torch.equal(sum(x.int() for x in g.values()),m.int())
    selectors.update(g)
    for i,(a,b) in enumerate(zip([0.,.01,.10,.25,.40],[.01,.10,.25,.40,.5])):
        selectors['alpha'+str(i)]=m&(energy>=a)&(energy<b)
    dct=dict(n=torch.ones_like(err),l200=err,l5=err.clamp_max(5.),good=err<=5,miss=m,unsafe=mismatch,
             lostmass=err*mismatch,unlockedmass=err*mismatch*~locked,locked=locked)
    for j,k in enumerate(BOUNDS):
        candidate=out[:,2+j].double()
        best=torch.minimum(err,candidate)
        base=torch.where(mismatch,err,best)
        keep=torch.where(locked,err,base)
        diffs={k+'_on':err-keep,k+'_off':err-base,k+'_plus':torch.where(mismatch&~locked,err,err-keep),
               k+'_good':(err>5)&(keep<=5),k+'_20':(err>20)&(keep<=20),
               k+'_reach':m&(~mismatch)&(candidate<1.e6)}
        dct.update(diffs)
    for j,k in enumerate(RULES):
        z=out[:,8+j].double();unknown=z<0
        candidate=torch.where(unknown,200.,(z-yy).abs().clamp_max(200.))
        trial=torch.where(mismatch|locked,err,candidate)
        fails=torch.where(mismatch|locked,m,unknown)
        dct.update({k+'_gain':err-trial,k+'_saved':(trial<=5)&(err>5),k+'_damage':(trial>5)&(err<=5),
            k+'_miss':fails,k+'_H20':(trial>20)&(err<=20),k+'_fix':(trial<=20)&(err>20),
            k+'_at5':m&(trial<=5),k+'_badfill':m&~fails&(trial>5),k+'_serious':m&~fails&(trial>20)})
    for a,b in [('up','free'),('down','free'),('weakup','weak'),('weakdown','weak'),('weak','free')]:
        assert (dct[a+'_on']<=dct[b+'_on']+1.e-7).all(),(n,v.key,a,b)
    sets=torch.stack(list(selectors.values())).double()
    # Frame totals in float64, including units that had no actions.
    vals=[]
    for i in range(0,len(dct),22):
        block=list(dct.values())[i:i+22]
        vals.append(sets@torch.stack(block,1).double())
    table=sh.numpy(torch.cat(vals,1))
    assert np.isfinite(table).all() and abs(table[0][0]-size)<1.e-6
    data=dict(scan=n,camera=target['camera'],N=size)
    stats=[dict(**data,group=k,**{t:float(x) for t,x in zip(dct,row)}) for k,row in zip(selectors,table)]
    for group in [[1,2,3,4,5,6],[7,8,9,10],[11,12]]:
        np.testing.assert_allclose(table[group].sum(0),table[0],rtol=2e-10,atol=1.e-4)
    return stats,dict(**data,**check,disagree=stats[0]['unsafe'],L200=target['L200'])
def location(n,t):return R.location(n,t,'44G-feasible')
@torch.no_grad()
def run(n,t):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    X,part,pin=ind.parent(n)
    k='Low' if n==37 else 'Mid';sub=SETS[k];book=base.read(sub,LOCKS[sub])
    main=N.sub.book_read('anchor');scene=main['scenes'][str(n)];sc=book['scenes'][str(n)]
    assert sc['base']==X.s.fingerprint and sc['parent']['parent']==pin
    p,index=N.read_parent(n,'K',scene['base']);assert main['stamp']==ind.ORIGIN
    a=N.scorepath(sub,n,'CapLive');doc=rec.verify(a)
    assert doc['request']['lock']==LOCKS[sub] and doc['request']['parent']==scene['base']['field']
    rt=N.target(rec.DEV);assert N.ready(rec.DEV)==rec.read(rt/'eligibility.json')
    bank,_,_,hh=N.bank34(n,rec.DEV,rt);assert hh==index['request']['proof'] and len(bank)==25
    g=N.geo.Zones(n);assert g.hashes==index['request']['source']
    req=dict(scan=n,tag=t,arm=k,baseline=rec.sha(a/'verified.json'),book=LOCKS[sub],parent=pin,field=X.s.fingerprint,
        zones=g.hashes,cameras=hh,kernel=hashlib.sha256(SOURCE.encode()).hexdigest(),abstain='stable2',
        **R.meta(__file__,O.__file__,B.__file__,reg.__file__,N.__file__,M.__file__,aperture.__file__,ind.__file__))
    d=location(n,t)
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    dev=engine(n,t)
    if n==24:test(dev)
    s=reg.load(book,n,'CapLive');aperture.attach(s,X.obj,part['stable2'],dev)
    lock=torch.as_tensor(np.concatenate([part['stable2'],np.zeros(len(s['row']),bool)]),device='cuda')
    rows=[];stats=[];frames=[]
    for j,(camera,kk,e,im,y,sets) in enumerate(bank):
        fn=f'v{camera:02d}/verified.json';view=rec.read(a/fn,doc['files'][fn])
        mask=sets['fg'][0]&(y>0);zone=g.camera(kk,e,y.double(),mask)
        v=R.P.View('score',kk,e,1200,1600,'readout',-1);cam,source=R.forward(X.obj,v)
        u=B.weights(s,v,B.modes('CapLive'))['Local']
        combined=B.combine(source,s,u);pred=B.render(v,cam,combined)
        scores,meta=compare(dev,n,v,combined,pred,view,y,mask,zone,lock)
        assert meta['camera']==camera and len(scores)>16
        rows+=scores;stats.append(meta);frames.append(dict(camera=camera,**view['sha']))
        if j%5==4:print('G1_FRAME',n,j+1,round(R.now()-start,1),flush=True)
        del pred,combined,source
    files=[d/'request.json']
    for name,array in [('intervals',rows),('views',stats),('replay',frames)]:
        f=d/(name+'.csv');rec.table(f,array);files.append(f)
    rec.seal(d,req,files,driver=dev.sha,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    subrows=[x for x in rows if x['group']=='all']
    print('G1_SCENE',n,*[round(mean(x[f]/x['N'] for x in subrows),6) for f in
        ('l200','up_on','down_on','weak_on','free_on','double_gain','double_H20')],rec.sha(d/'verified.json'),flush=True)

def finish(t):
    allstats=[];refs={};checked=[]
    for n in rec.DEV:
        d=location(n,t);v=rec.verify(d);r=v['request']
        assert r['arm']==('Low' if n==37 else 'Mid') and r['scan']==n
        assert r['kernel']==hashlib.sha256(SOURCE.encode()).hexdigest()
        refs[str(n)]=rec.sha(d/'verified.json')
        def load(p):
            with p.open() as f:return list(csv.DictReader(f))
        frames=load(d/'views.csv');rows=load(d/'intervals.csv')
        old=M.path(n,'rays2');rec.verify(old)
        prior={int(q['camera']):q for q in load(old/'limits.csv') if q['arm']==r['arm']}
        assert len(frames)==len(prior)==25 and set(prior)=={int(f['camera']) for f in frames}
        groups=list(dict.fromkeys(q['group'] for q in rows))
        assert len(groups)==24 and len(rows)==25*len(groups)
        def sub(tag):return [x for x in rows if x['group']==tag]
        for u in sub('all'):
            a=prior[int(u['camera'])]
            assert u['N']==a['n'] and float(u['n'])==float(u['N'])
            assert abs(float(u['l200'])-float(a['global_loss']))<.02
            assert float(u['miss'])==float(a['miss'])
            for f in BOUNDS:
                assert -.0001<=float(u[f+'_on'])<=float(u[f+'_off'])<=float(u['l200'])+.01
                assert float(u[f+'_plus'])<=float(u[f+'_on'])+float(u['lostmass'])+.001
        for tag in groups:
            cells=sub(tag)
            assert len(cells)==len(set(k['camera'] for k in cells))==25
            z=dict(scan=n,group=tag)
            for k in list(rows[0])[4:]:z[k]=mean(float(u[k])/int(u['N']) for u in cells)
            allstats.append(z)
        checked+=frames
    summary=[]
    for group in groups:
        cells=[v for v in allstats if v['group']==group]
        assert len(cells)==4
        item={k:mean(a[k] for a in cells) for k in cells[0] if k not in ('scan','group')}
        summary.append(dict(group=group,**item))
    dest=rec.checked(rec.base(44)/'results/44G-feasible-lock'/t)
    req=dict(tag=t,refs=refs,**R.meta(__file__,O.__file__,aperture.__file__))
    files=[]
    for name,tab in [('scenes',allstats),('mean',summary),('cameras',checked)]:
        f=dest/(name+'.csv');rec.table(f,tab);files.append(f)
    rec.seal(dest,req,files);rec.verify(dest,req)
    a=summary[0];assert a['group']=='all' and abs(a['l200']-7.417149)<1.e-6
    print('G1_BOUND',*(round(a[k],6) for k in ['l200','up_on','down_on','weak_on','free_on','free_off','free_plus','lostmass']),flush=True)
    print('G1_LOCK',rec.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV);p.add_argument('--seal',action='store_true')
    p.add_argument('--test',action='store_true');p.add_argument('--cpu',action='store_true')
    a=p.parse_args();assert __debug__
    if a.seal:finish(a.tag)
    elif a.cpu:
        import inspect
        assert 'possible44' in SOURCE and len(BOUNDS)==len(RULES)==6
        for n in rec.DEV:
            f=M.path(n,'rays2');rec.verify(f)
            sub=SETS['Low' if n==37 else 'Mid']
            bank=base.read(sub,LOCKS[sub]);assert bank['scenes'][str(n)]['candidates']['CapLive']['release']=='Local'
        print('G1_DEPS',len(SOURCE),len(LOCKS))
    else:
        R.setup();N.cv2.setNumThreads(1);N.renderer.check_id()
        if a.test:test(engine(24,a.tag))
        else:
            for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
