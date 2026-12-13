"""29B1. Repeat all 5 directions in a cyclic Latin square with identical support.
No held-out observations. Every replicate includes an explicit no-flow arm.
"""
from .r28_joint import *
from .r29_path import out29
import hashlib
NAMES=('zero','raw','flip','perm','random')
def sha(x):return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
def run_repeat(n,out):
    precision();torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601);test27()
    d=out29(n,out);t=time.monotonic();fields=scene27(n,'27B0')
    rig=r22_fit.views(n);w,gate,agree,old=photos26(n);Z=fields['Z']
    with np.load(verified28(n,'28C7','full.npz')) as a:
        Z['simple']=a['z_init']
        np.testing.assert_array_equal(Z['std'],a['z_std'])
    with np.load(verified28(n,'28C7','evidence.npz')) as q:
        D={k:T(q[k]) for k in ('raw','weight','valid')}
        D['valid']=D['valid'].bool()
    ctx={'27B0':b27(n,'27B0')[2],'23A2':old,'code':io.sha(Path(__file__)),'optimizer':io.sha(Path(r23_fit.__file__)),
        '28C7':b28(n,'28C7')[2],'coupling':io.sha(Path(__file__).with_name('r27_train.py'))}
    zc=dict(std=Z['std'],init=Z['simple']);colors={};files=[];A=[];R=[]
    order=[(r,j,NAMES[(r+j)%5]) for r in range(5) for j in range(5)]
    tasks=[k+str(r) for r,j,k in order]
    assert len(tasks)==len(set(tasks))==25
    lock={};evidence={}
    for rep,slot,arm in order:
        k=arm+str(rep)
        TASKS[k]=('simple',None);m=setup_fit(n,k,fields,w,rig,gate,gate)
        m.flow=[];m.added='render'
        start=m.z.cpu().numpy()
        np.testing.assert_array_equal(start,Z['simple'])
        for i in range(3):
            u=D['valid'][i]&m.anchors[i];weight=D['weight'][i][u].clamp(.1,1.)
            v=D['raw'][i][u];on=v!=0;g=v.clone()
            seed=2905000+100*n+10*rep+i
            rng=torch.Generator(device='cuda').manual_seed(seed)
            if arm=='zero':g.zero_()
            elif arm=='flip':g[on]=-v[on]
            elif arm=='perm':g[on]=v[on][torch.randperm(int(on.sum()),generator=rng,device='cuda')]
            elif arm=='random':g[on]=torch.randint(2,(int(on.sum()),),device='cuda',generator=rng).float()*2.-1.
            else:assert arm=='raw'
            g[g==0.]=0.
            if arm!='zero':assert torch.equal(g.abs(),v.abs())
            if arm=='perm':assert (g>0).sum()==(v>0).sum()
            sig=sha(u),sha(weight),sha(v),sha(m.z[i])
            assert sig==lock.setdefault(i,sig)
            if not rep and not slot:
                evidence['mask'+str(i)]=u.cpu().numpy()
                evidence['weight'+str(i)]=weight.cpu().numpy()
            evidence[k+'_'+str(i)]=g.cpu().numpy().astype('i1')
            m.flow.append((u,weight,g))
            R.append(dict(scan=n,arm=k,rep=rep,slot=slot,cam=int(IDS[i]),seed=seed,active=len(g),eligible=int(on.sum()),
                nonzero=int((g!=0.).sum()),plus=int((g>0).sum()),minus=int((g<0).sum()),weight=float(weight.sum()),
                match=int((on&(v==g)).sum()),mask=sig[0],wsig=sig[1],original=sig[2],initial=sig[3],direction=sha(g)))
        with patch.object(r23_fit,'coupling',extra):train(m,d,k,180,ctx)
        done=io.read(d/k/'done.json')
        for f,h in done['files'].items():io.verified(d/k/f,h)
        files.append(k+'/done.json')
        with np.load(d/k/'state.npz') as p:
            zc[k]=start+.001*p['delta'];colors[k]=p['rgb']
        move=lambda a,b:float(abs(a-b).mean()*1000.)
        A.append(dict(scan=n,arm=k,method=arm,rep=rep,slot=slot,active=sum(r['active'] for r in R[-3:]),
            eligible=sum(r['eligible'] for r in R[-3:]),nonzero=sum(r['nonzero'] for r in R[-3:]),
            step=move(zc[k],start),total=move(zc[k],Z['std']),seconds=done['seconds'],state=done['files']['state.npz']))
        table(d/'arms.csv',A);table(d/'updates.csv',R);io.put(d/'trained.json',{a:io.sha(d/a/'done.json') for a in colors})
        print('FIT',n,k,A[-1]['eligible'],A[-1]['nonzero'],round(A[-1]['step'],5),round(time.monotonic()-t,2),flush=True)
        del m
    io.npz_atomic(d/'evidence.npz',**evidence)
    seal23(n,d,w,zc,dict(priors=ctx,arms=tasks,steps=180,code=io.sha(Path(__file__)),seconds=time.monotonic()-t,
           peak=torch.cuda.max_memory_allocated()),files+['arms.csv','updates.csv','trained.json','evidence.npz'],colors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    a=p.parse_args()
    for n in a.scan:run_repeat(n,a.out)
