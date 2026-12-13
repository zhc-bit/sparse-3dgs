"""29B2. Distinguish site, frequency, polarity and video matching scale in the rendered loss."""
from .r28_joint import *
from .r29_path import out29
import hashlib
NAMES='zero raw plus minus bias low signlow photo photoflip fine fineflip fineperm'.split()
def sha(x):return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
def run_repeat(n,out):
    precision();torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601);test27()
    d=out29(n,out);t=time.monotonic();fields=scene27(n,'27B0')
    rig=r22_fit.views(n);w,gate,agree,old=photos26(n);Z=fields['Z']
    with np.load(verified28(n,'28C7','full.npz')) as a:
        Z['simple']=a['z_init']
        np.testing.assert_array_equal(Z['std'],a['z_std'])
    with np.load(verified28(n,'28C7','evidence.npz')) as q:
        D={k:T(q[k]) for k in ('raw','weight','valid','absolute')}
        D['valid']=D['valid'].bool()
    sel=csvrows(verified28(n,'28C6b','selection.csv'))
    idx,=[j for j,r in enumerate(sel) if r['entry']=='adapter' and r['camera']=='center' and int(r['seed'])==23 and r['kind']=='raw' and r['policy']=='information']
    z,stage,w0=maps28(n,'28C6b',idx)
    ok,a,_=upper28(stage>=3,z,geom28(n),T(Z['simple']))
    D['fine']=torch.where(ok&D['valid'],a.sign(),0.)
    ctx={'28C6b':b28(n,'28C6b')[2],'27B0':b27(n,'27B0')[2],'23A2':old,'code':io.sha(Path(__file__)),'optimizer':io.sha(Path(r23_fit.__file__)),
        '28C7':b28(n,'28C7')[2],'coupling':io.sha(Path(__file__).with_name('r27_train.py'))}
    zc=dict(std=Z['std'],init=Z['simple']);colors={};files=[];A=[];R=[]
    order=[(r,j,k) for r in range(2) for j,k in enumerate(NAMES if r==0 else NAMES[:1]+NAMES[:0:-1])]
    tasks=[k+str(r) for r,j,k in order]
    assert len(tasks)==len(set(tasks))==24
    lock={};evidence={}
    for rep,slot,arm in order:
        k=arm+str(rep)
        TASKS[k]=('simple',None);m=setup_fit(n,k,fields,w,rig,gate,gate)
        m.flow=[];m.added='render'
        start=m.z.cpu().numpy()
        np.testing.assert_array_equal(start,Z['simple'])
        for i in range(3):
            u=D['valid'][i]&m.anchors[i];weight=D['weight'][i][u].clamp(.1,1.)
            v=D['fine' if arm.startswith('fine') else 'raw'][i][u];on=v!=0;g=v.clone()
            seed=2905000+100*n+10*rep+i
            rng=torch.Generator(device='cuda').manual_seed(seed)
            if arm=='zero':g.zero_()
            elif arm=='fineflip':g[on]=-v[on]
            elif arm=='fineperm':g[on]=v[on][torch.randperm(int(on.sum()),generator=rng,device='cuda')]
            elif arm in ('plus','minus'):g[on]=1. if arm=='plus' else -1.
            elif arm=='bias':
                if on.any():g[on]=v[on].mean()
            elif arm in ('low','signlow'):
                box=lambda x:torch.nn.functional.avg_pool2d(x[None,None].float(),31,1,15)[0,0]
                x=torch.zeros_like(u,dtype=torch.float32);x[u]=v
                mu=(box(x)/box(x!=0.).clamp_min(1.e-6))[u]
                g[on]=mu[on] if arm=='low' else mu[on].sign()
            elif arm in ('photo','photoflip'):
                val=D['absolute'][i][u]
                g[on]=val[on].sign()*(1. if arm=='photo' else -1.)
            else:assert arm in ('raw','fine')
            g[g==0.]=0.
            assert int((g[~on]!=0).sum())==0 and torch.isfinite(g).all()
            if arm=='fineperm':assert (g>0).sum()==(v>0).sum()
            sig=sha(u),sha(weight),sha(v),sha(m.z[i])
            assert sig==lock.setdefault((i,arm.startswith('fine')),sig)
            if not rep and not slot:
                evidence['mask'+str(i)]=u.cpu().numpy()
                evidence['weight'+str(i)]=weight.cpu().numpy()
            evidence[k+'_'+str(i)]=g.cpu().numpy().astype('f')
            m.flow.append((u,weight,g))
            R.append(dict(scan=n,arm=k,rep=rep,slot=slot,cam=int(IDS[i]),seed=seed,active=len(g),eligible=int(on.sum()),
                nonzero=int((g!=0.).sum()),plus=int((g>0).sum()),minus=int((g<0).sum()),weight=float(weight.sum()),
                match=int((on&(v==g.sign())).sum()),magnitude=float(g.abs().sum()),mask=sig[0],wsig=sig[1],original=sig[2],initial=sig[3],direction=sha(g)))
        source='zero'+str(rep)
        alias=arm!='zero' and not any(a['nonzero'] for a in R[-3:])
        if alias:
            zc[k]=zc[source];colors[k]=colors[source];done=io.read(d/source/'done.json')
            A.append(dict(scan=n,arm=k,method=arm,rep=rep,slot=slot,active=sum(r['active'] for r in R[-3:]),
                eligible=sum(r['eligible'] for r in R[-3:]),nonzero=0,step=move(zc[k],start),total=move(zc[k],Z['std']),
                seconds=0.,state=done['files']['state.npz'],reuse=source))
            del m
            continue
        with patch.object(r23_fit,'coupling',extra):train(m,d,k,180,ctx)
        done=io.read(d/k/'done.json')
        for f,h in done['files'].items():io.verified(d/k/f,h)
        files.append(k+'/done.json')
        with np.load(d/k/'state.npz') as p:
            zc[k]=start+.001*p['delta'];colors[k]=p['rgb']
        move=lambda a,b:float(abs(a-b).mean()*1000.)
        A.append(dict(scan=n,arm=k,method=arm,rep=rep,slot=slot,active=sum(r['active'] for r in R[-3:]),
            eligible=sum(r['eligible'] for r in R[-3:]),nonzero=sum(r['nonzero'] for r in R[-3:]),
            step=move(zc[k],start),total=move(zc[k],Z['std']),seconds=done['seconds'],state=done['files']['state.npz'],reuse=''))
        table(d/'arms.csv',A);table(d/'updates.csv',R);io.put(d/'trained.json',{a:io.sha(d/a/'done.json') for a in colors if (d/a/'done.json').is_file()})
        print('FIT',n,k,A[-1]['eligible'],A[-1]['nonzero'],round(A[-1]['step'],5),round(time.monotonic()-t,2),flush=True)
        del m
    table(d/'arms.csv',A);table(d/'updates.csv',R)
    io.npz_atomic(d/'evidence.npz',**evidence)
    seal23(n,d,w,zc,dict(priors=ctx,arms=tasks,steps=180,code=io.sha(Path(__file__)),seconds=time.monotonic()-t,
           peak=torch.cuda.max_memory_allocated()),files+['arms.csv','updates.csv','trained.json','evidence.npz'],colors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    a=p.parse_args()
    for n in a.scan:run_repeat(n,a.out)
