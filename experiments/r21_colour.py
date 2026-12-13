"""21C3a. Two competing depths explain one input pixel. No reference data."""
from .r21_ribbon import *
from .r18_exact import camera_specs,tri
from .r19_phase import grid
from .dtu import HASHES,VIEWS
import cv2,torch.nn.functional as fn
STEPS=[.25*i for i in range(1,17)]
FRACTIONS=[.2,.5,.8]
def view(cam,rgb,Z):
    E=to(cam['w2c']).double();K=to(cam['K']).double()
    return dict(I=to(rgb).permute(2,0,1).contiguous().float()[None],Z=to(Z).float(),P=K@E[:3,:3],
                C=-1000.*(E[:3,:3].T@E[:3,3]))
def project(v,X):
    h,w=v['Z'].shape;uv=(X-v['C'])@v['P'].T;z=uv[:,2]
    x,y=(uv[:,:2]/z[:,None].clamp_min(1.e-8)).T
    ok=(z>0)&(x>=0.)&(x<=w-1)&(y>=0.)&(y<=h-1)
    grid0=torch.stack([(x+.5)*(2./w)-1.,(y+.5)*(2./h)-1.],-1)
    rgb=fn.grid_sample(v['I'],grid0[None,None].float(),mode='bilinear',align_corners=False,padding_mode='border')[0,:,0].T
    depth=v['Z'][(y+.5).long().clamp(0,h-1),(x+.5).long().clamp(0,w-1)].double()
    gap=depth-z;valid=depth.isfinite()
    return dict(z=z,I=rgb,gap=gap,Z=depth,ok=ok,known=valid,near=ok&valid&(gap.abs()<=5.),
                visible=ok&(gap>=-5.),conflict=ok&valid&(gap>5.),hole=ok&~valid)
def test():
    k=np.array([[100.,0.,10.],[0.,100.,10.],[0.,0.,1.]])
    y,x=np.indices((21,21));rgb=np.stack([x,y,x+y],2)
    d=np.full((21,21),100.);d[10,14]=np.inf
    v=view(dict(w2c=np.eye(4),K=k),rgb,d)
    a=project(v,to(np.array([[0.,0.,100.],[1.,0.,90.],[2.,0.,110.],[4.,0.,100.]])))
    assert a['conflict'].tolist()==[False,True,False,False]
    assert a['visible'].tolist()==[True,True,False,True] and a['hole'].tolist()==[False,False,False,True]
    assert (a['I'][1]-to(np.array([10.+100./90.,10.,20.+100./90.]))).abs().max()<.0001
def loadcams(n,S):
    cam=[(int(k[3:]),c) for g,k,c,z in camera_specs(n) if g=='native']
    assert [i for i,c in cam]==list(VIEWS)
    out=[];info=[];uv=grid('native',0.,0.)
    for j,(i,c) in enumerate(cam):
        path=io.verified(folder('R1')/f'data/scan{n}/image/{i:06d}.png',HASHES[n][j+1])
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        assert rgb.shape==(1200,1600,3)
        z=np.concatenate([cast(S,io.raw_rays(c,uv[t:t+300000])) for t in range(0,len(uv),300000)]).reshape(1200,1600)
        v=view(c,rgb,z);out.append(v)
        X=io.raw_rays(c,uv[::673]);T=to(X[:,:3]).double()*1000.+to(X[:,3:]).double()*600.
        delta=float(abs(project(v,T)['I']-to(rgb.reshape(-1,3)[::673]).float()).max())
        assert delta<.5
        info.append(dict(cam=i,sha=HASHES[n][j+1],valid=int(np.isfinite(z).sum()),delta=delta))
    return out,info
def err(a,b):return (a-b).abs().mean(1)
def stats(views,X,Q):
    # Q lies inside the actual adjacent triangle at the same along-edge fraction.
    z=[project(v,X) for v in views];inner=[project(v,Q) for v in views]
    totals={};M=len(Q)//len(FRACTIONS);L=len(STEPS)
    def save(k,f):
        a=f.reshape(M,len(FRACTIONS),L).sum(1,dtype=torch.int32)
        if k in totals:totals[k]+=a
        else:totals[k]=a
    for j,a in enumerate(z):
        c=views[j]['C'];other=[i for i in range(3) if i!=j]
        old=c+(X-c)*(torch.where(a['known'],a['Z'],a['z'])/a['z'].clamp_min(1.e-6))[:,None]
        oldviews=[project(views[i],old) for i in other]
        def costs(V,field):
            loss=torch.stack([err(a['I'],b['I']) for b in V]);mask=torch.stack([b[field] for b in V])
            count=mask.sum(0)
            return (count>0),(loss*mask.float()).sum(0)/count.clamp_min(1).float()
        newok,ef=costs([z[i] for i in other],'visible');oldok,eb=costs(oldviews,'near')
        m=a['conflict'];u=m&newok&oldok
        g=inner[j];anchor=g['near'].repeat_interleave(L)
        ea=err(a['I'],g['I'].repeat_interleave(L,dim=0))
        save('visible',a['visible']);save('near',a['near']);save('hole',a['hole']);save('claim',m);save('major',m&(a['gap']>20))
        save('both',u);save('new_only',m&newok&~oldok);save('old_only',m&oldok&~newok);save('neither',m&~oldok&~newok)
        save('win',u&((eb-ef)>6.));save('lose',u&((ef-eb)>6.));save('tie',u&((ef-eb).abs()<=6.))
        save('foreground',m&newok&(ef<=10.));save('mismatch',m&newok&(ef>20.))
        save('background',m&oldok&(eb<=10.));save('anchored',m&anchor)
        save('same',m&anchor&(ea<=10.));save('change',m&anchor&(ea>20.))
        save('hole_agree',a['hole']&newok&(ef<=10.));save('hole_bad',a['hole']&newok&(ef>20.))
        save('surface_pair',a['visible']&newok);save('surface_good',a['visible']&newok&(ef<=10.))
    assert torch.equal(totals['visible'],totals['near']+totals['hole']+totals['claim'])
    assert torch.equal(totals['claim'],sum(totals[k] for k in ['both','new_only','old_only','neither']))
    # three alternatives, including exact floating ties, are exhaustive
    assert torch.equal(totals['both'],sum(totals[k] for k in ['win','lose','tie']))
    return {k:v.byte() for k,v in totals.items()}
@torch.no_grad()
def run(n,out):
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;test()
    t=time.monotonic();d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    (x,_),p,tag,h=load21(n)
    views,meta=loadcams(n,tri(tag['bank'])[1]);print('INPUT',n,meta,round(time.monotonic()-t,1),flush=True)
    T=to(x).double()*1000.;ids=to(p['ids']).long()
    steps=to(np.array(STEPS));fraction=to(np.array(FRACTIONS));rows=[];files={}
    for kind in KINDS:
        allrows={};D=to(p[kind])
        for start in range(0,len(ids),16384):
            key=slice(start,start+16384);A,B,C=[T[j] for j in ids[key].T]
            edge=A[:,None]+(B-A)[:,None]*fraction[None,:,None]
            Q=.65*edge+.35*C[:,None,:]
            pts=edge[:,:,None,:]+D[key,None,None,:]*steps[None,None,:,None]
            f=stats(views,pts.reshape(-1,3),Q.reshape(-1,3))
            for k,a in f.items():allrows.setdefault(k,[]).append(a)
            if start%131072==0:print('SAMPLES',n,kind,start,round(time.monotonic()-t,1),flush=True)
        data={k:torch.cat(a,0) for k,a in allrows.items()}
        for j,l in enumerate(STEPS):
            rows.append(dict(scan=n,arm=kind,width=l,N=len(ids)*9,**{k:int(v[:,j].sum()) for k,v in data.items()}))
        f=kind+'.npz';io.npz_atomic(d/f,**{k:v.cpu().numpy() for k,v in data.items()});files[f]=io.sha(d/f)
        io.put(d/'progress.json',files);table(d/'photo.csv',rows)
    files['photo.csv']=io.sha(d/'photo.csv')
    io.put(d/'sealed.json',dict(scan=n,source=h,views=meta,steps=STEPS,fractions=FRACTIONS,files=files,code=io.sha(Path(__file__)),
      peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a.add_argument('--out',default='21C3a')
    b=a.parse_args()
    for n in b.scan:run(n,b.out)
