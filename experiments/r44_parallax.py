"""D6. Corroborate metric predictions using only the two raw, extra source pairs."""
from . import r44_rgbwrite as M
from .r44_rgbwrite import H,V,J,D,C,rec,R,rk,L,I,DEV,sh,task,B,W,Path,np,torch,argparse,gc,A
from torch.nn import functional as F
SIGN='ddce57a4efca1e08c262a998a21f99bd87827130cb6d787e52691a7e3db75433'
TAG='photoA'
KEYS=H.KEYS
MODES=('Photo','Unique','Within','Recheck')
DELTA=[0.,-.01,.01,-.02,.02]
SEED=450603
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-parallax'/t)
def sources(n):
    sources={};sig={}
    for phase,cams in H.IDS.items():
        k,e=V.P.cams(n,cams);frames,h=V.P.pictures(n,V.P.target(DEV),cams)
        assert frames.shape==(2,1200,1600,3)
        q=torch.as_tensor(frames,device='cuda').float().permute(0,3,1,2).contiguous()/255.
        sources[phase]=k.astype('f8'),e.astype('f8'),q
        sig[phase]=h
    return sources,sig
def patch(q,u):
    # u has dimensions M x D x 162 x 2. Strict no padding beyond the source centres.
    ok=((u>=0.)&(u<=u.new_tensor([1599.,1199.]))).all(-1).all(-1)
    g=((u+.5)/u.new_tensor([800.,600.])-1.).float()
    samples=F.grid_sample(q[None],g.flatten(0,1)[None],align_corners=False,mode='bilinear',padding_mode='border')
    return samples[0].permute(1,2,0).reshape(len(u),u.shape[1],2,81,3),ok
def compare(a,b):
    def center(x):return x-x.mean(-2,keepdim=True)
    diff=(a-b).abs().clamp_max(60./255.).mean((-1,-2))*(255./20.)
    ca=center(a);cb=center(b)
    sa=ca.square().mean((-1,-2)).sqrt();sb=cb.square().mean((-1,-2)).sqrt()
    ncc=((ca*cb).mean((-1,-2))/(sa*sb).clamp_min(1.e-10)).clamp(-1.,1.)
    loss=(diff+1.-ncc).mean(-1)
    return loss,sa.mean(-1)[:,0]
def project_bank(a,sel,source,j):
    p=a['x'][sel].astype('f8');old=a['id'][sel]%1920000
    k,e,A=source['fit'];l,f,B0=source['check']
    u,z=H.P.project(p,k[j],e[j])
    bare=np.column_stack((old%1600,old//1600))
    assert np.max(abs(u-bare))<.05 and z.min()>.2
    rot=f[j,:3,:3]@e[j,:3,:3].T
    off=f[j,:3,3]-rot@e[j,:3,3]
    cast=lambda t:torch.as_tensor(t,device='cuda',dtype=torch.float64)
    mat=cast(l[j]@rot@np.linalg.inv(k[j]));shift=cast(l[j]@off)
    x=cast(bare);h=cast(z);pp=cast(np.indices((9,9)).reshape(2,-1).T-4)
    delta=torch.cat([pp,pp*2.],0);src=x[:,None]+delta[None]
    ray=torch.cat([src,torch.ones_like(src[:,:,:1])],2)@mat.T
    pt=ray[:,None]*(h[:,None]+cast(DELTA)[None])[:,:,None,None]+shift
    assert pt[...,2].min()>.01
    uv=pt[...,:2]/pt[...,2:]
    check,_=H.P.project(p,l[j],f[j]);gap=abs(sh.numpy(uv[:,0,40])-check)
    assert gap.max()<.15
    base,bvalid=patch(A[j],src[:,None])
    assert (base[:,0,0,40]-cast(a['color'][sel])).abs().max()<.001
    result={}
    for name,i in [('Right',j),('Wrong',1-j)]:
        ans,valid=patch(B0[i],uv);loss,std=compare(base,ans)
        d=loss[:,1:].amin(1)-loss[:,0];ok=bvalid[:,0]&valid.all(1)
        good=ok&(loss[:,0]<=1.5)&(d>=-.1)
        unique=good&(d>=.05)&(std>=4./255.)
        result.update({name+k:sh.numpy(o) for k,o in dict(ok=ok,loss=loss,std=std,good=good,unique=unique).items()})
    return result
def controls(a,native,key,n,src):
    ids=np.flatnonzero(a['chosen'])
    c=dict(ix=ids,task=a['task'][ids],donor=a['donor'][ids],id=a['id'][ids],fresh=a['fresh'][ids])
    assert np.isin(native,ids).all()
    c['Native']=np.isin(ids,native)
    for j in (0,1):
        rows=np.flatnonzero(c['donor']==j)
        for l in range(0,len(rows),384):
            v=rows[l:l+384]
            result=project_bank(a,ids[v],src,j)
            for k,q in result.items():c.setdefault(k,np.zeros((len(ids),)+q.shape[1:],q.dtype))[v]=q
    assert len(ids) and np.isfinite(c['Rightloss']).all()
    c['Photo']=c['Native']&c['Rightgood'];c['Unique']=c['Native']&c['Rightunique']
    c['Recheck']=c['Rightunique'];c['Opposite']=c['Native']&c['Wronggood']
    c['Within']=np.zeros(len(ids),bool)
    rng=np.random.default_rng(SEED+n*100+KEYS.index(key))
    for j in range(24):
        for v in range(2):
            use=(c['task']==j)&(c['donor']==v)
            count=int(c['Photo'][use].sum())
            c['Within'][rng.permutation(np.flatnonzero(use&c['Native']))[:count]]=True
            assert c['Within'][use].sum()==count
    assert (c['Within']<=c['Native']).all()
    return c
def counts(n,key,c):
    rows=[]
    for j in range(24):
        r=c['task']==j
        z=dict(scan=n,policy=key,task=j,count=int(r.sum()),fresh=int(c['fresh'][r].sum()))
        z.update({k:int(c[k][r].sum()) for k in ('Native','Rightok','Rightgood','Wronggood','Wrongunique','Opposite',*MODES)})
        z['common']=int((r&c['Photo']&c['Opposite']).sum())
        z['fromReject']=int((r&c['Recheck']&~c['Native']).sum())
        rows.append(z)
    return rows
def meta(*files):
    return H.meta(__file__,M.__file__,*files)
@torch.no_grad()
def freeze(t):
    z=M.pair(TAG,SIGN);rows=[];pins={}
    for n in DEV:
        src,sig=sources(n);d=root(t)/f'scan{n}'
        obj=dict(scan=n,tag=t,prior=SIGN,seed=SEED,poses=V.P.CAMPIN,delta=DELTA,images=sig,**meta())
        if not (d/'verified.json').exists():
            rec.put(d/'request.json',obj);files=[d/'request.json'];st=R.now();stats=[];identity={}
            torch.cuda.reset_peak_memory_stats()
            for key in KEYS:
                a,ix,o,m=M.read(TAG,key,n,'Native',z)
                c=controls(a,ix,key,n,src);f=d/(key+'.npz')
                rk.pack(f,**c);identity[key]=L.digest(c);assert identity[key]==L.digest(rk.arr(f))
                files.append(f);stats+=counts(n,key,c)
                print('D6_PHOTO',n,key,len(c['ix']),*[int(c[k].sum()) for k in ('Native',*MODES,'Opposite')],flush=True)
            rec.table(d/'tasks.csv',stats);files.append(d/'tasks.csv')
            rec.seal(d,obj,files,identity=identity,seconds=R.now()-st,peak=torch.cuda.max_memory_allocated())
        rec.verify(d,obj);pins[str(n)]=rec.sha(d/'verified.json')
        rows+=C.rows(d/'tasks.csv');del src;gc.collect();torch.cuda.empty_cache()
    d=root(t)/'sealed';assert len(rows)==4*24*len(KEYS)
    rec.table(d/'tasks.csv',rows);rec.seal(d,dict(tag=t,pins=pins,prior=SIGN,**meta()),[d/'tasks.csv'])
    rec.verify(d);print('D6_SEAL',rec.sha(d/'verified.json'),flush=True)
def read(t,h):
    d=root(t)/'sealed';rec.match(d/'verified.json',h)
    r=rec.verify(d)['request'];assert r['prior']==SIGN and r['tag']==t
    for f,g in r['code'].items():rec.match(Path(__file__).parent/f,g)
    return r
def load(t,n,key,info):
    d=root(t)/f'scan{n}';rec.match(d/'verified.json',info['pins'][str(n)])
    r=rec.verify(d);assert r['request']['scan']==n and r['request']['prior']==SIGN
    c=rk.arr(d/(key+'.npz'));assert r['identity'][key]==L.digest(c)
    return c
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='vis1')
    x=p.parse_args();assert __debug__;R.setup();freeze(x.tag)
