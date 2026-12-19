"""R45B1. Test the denoising residual of projected photo candidates.
No decoding, no new images, no refinement, no camera or scanner ground truth.
"""
from . import r45_realfeature as F
from .r45_realfeature import M,P,R,A,rec,SOURCES,path,meta,np,cv2,argparse,torch,sh,tensor
import csv,time,gc
STEPS=np.array([-6.,12.,0.,-12.,6.])
TIME=(261,61)
SEED=(451931,451937)
SL=slice(224,288)
LAT=slice(28,36)
MASK=np.zeros((512,512),bool);MASK[SL,SL]=True
KIND=['seam','cross']+[f't{t}{k}{s}' for t in TIME for k in ('window','all') for s in ('','a','b')]
def where(n,tag):return path(n,tag,'45B-energy')
def registry(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(45)/'results'/'45B-energy-lock'/tag)
def context(image):
    a=image.astype('f4')/127.5-1.;a[MASK]=0.
    return a
def patch(p,f):
    return p[f[1]:f[1]+512,f[0]:f[0]+512].copy()
def library(j,pt,k,e,im,proof):
    plane,d=A.make(pt,e[1]);u,z=P.project((pt+STEPS[:,None]*.001*d),k[1],e[1])
    assert np.max(abs(u-u[2]))<.001 and z.min()>.1
    start=M.crop0(u[2]);orig=patch(im[1],start);row=proof[j,25]
    assert M.sha(orig)==row['gt'] and (start==[int(row['x']),int(row['y'])]).all()
    bg=context(orig);assert (bg[MASK]==0.).all()
    for value in (0,255):
        altered=orig.copy();altered[MASK]=value;assert np.array_equal(bg,context(altered))
    V,U=np.mgrid[224:288,224:288]
    uv=np.stack([U.ravel(),V.ravel()],-1).astype('f8')+start
    xyz=np.concatenate([P.unproject(uv,np.full(len(uv),depth),k[1],e[1]) for depth in z])
    assert np.isfinite(xyz).all()
    p,v=P.project(xyz,k[1],e[1]);warp=float(abs(p.reshape(5,-1,2)-uv).max());assert warp<.003
    both=[];foot=[]
    for b in (0,2):
        row=proof[j,SOURCES[b]];p,z=P.project(xyz,k[b],e[b]);assert z.min()>.1
        x,y=int(row['x']),int(row['y']);raw=patch(im[b],(x,y));assert M.sha(raw)==row['gt']
        local=p-[x,y];assert local.min()>0 and local.max()<511
        q=cv2.remap(raw,local.astype('f4').reshape(5*64,64,2),None,cv2.INTER_LINEAR).astype('f4')/127.5-1.
        both.append(q.reshape(5,64,64,3));foot.append(local)
    return bg,np.stack(both),warp,M.sha(np.stack(foot))
def seam(bg,y):
    # Normal gradient on the four edges, each edge counted once.
    costs=[]
    for x,b in [(y[:,0],bg[223,SL]),(y[:,-1],bg[288,SL]),(y[:,:,0],bg[SL,223]),(y[:,:,-1],bg[SL,288])]:
        costs.append(abs(x-b).mean((1,2)))
    return np.stack(costs).mean(0)
@torch.no_grad()
def energies(bg,pairs,model,n,j):
    vae,net,sched,blank,embed,info=model
    inp=tensor(bg).permute(2,0,1).contiguous().unsqueeze(0)
    context_z=vae.encode(inp).latent_dist.mode()*info['scale']
    mask=tensor(MASK[::8,::8])[None,None]
    assert mask.shape==(1,1,64,64) and mask.sum()==64 and (mask[:,:,LAT,LAT]==1).all()
    cross=M.score(*[a.reshape(5,-1,3).astype('f8') for a in pairs])[0]
    outcome=[];seedprints=[];trace=[];vis=[]
    for b,photos in enumerate(pairs):
        curves={'seam':seam(bg,photos),'cross':-cross}
        full=inp.repeat(5,1,1,1);full[:,:,SL,SL]=tensor(photos).permute(0,3,1,2)
        enc=vae.encode(full).latent_dist.mode()*info['scale']
        assert enc.shape==(5,4,64,64) and torch.isfinite(enc).all()
        vis.append(M.sha(sh.cpu(enc)))
        noise=[]
        for s in SEED:
            g=torch.Generator(device='cuda').manual_seed(n*1000000+j*1000+b*100+s)
            noise.append(torch.randn((4,64,64),device='cuda',generator=g))
        eps=torch.stack(noise).repeat_interleave(5,0);latent=enc.repeat(2,1,1,1)
        assert torch.equal(eps[0],eps[4]) and not torch.equal(eps[0],eps[5])
        seedprints.append(M.sha(sh.cpu(eps)))
        for t in TIME:
            t0=torch.full((10,),t,device='cuda',dtype=torch.long)
            noisy=sched.add_noise(latent,eps,t0)
            for mode,m,c in [('window',mask,context_z),('all',torch.ones_like(mask),blank)]:
                cond=torch.cat([m,c],1).expand(10,-1,-1,-1)
                input0=torch.cat([noisy,cond],1).half()
                y=net(input0,t0,encoder_hidden_states=embed.expand(10,-1,-1),return_dict=False)[0].float()
                assert y.shape==eps.shape and torch.isfinite(y).all()
                err=(y-eps).square()[:,:,LAT,LAT].mean((1,2,3)).view(2,5)
                name=f't{t}{mode}'
                curves[name]=sh.cpu(err.mean(0));curves[name+'a']=sh.cpu(err[0]);curves[name+'b']=sh.cpu(err[1])
                trace.append(M.sha(sh.cpu(cond[:1])))
                del y,input0,cond
        outcome.append(np.stack([curves[k] for k in KIND]))
    assert len(set(seedprints))==2 and len(set(trace))==2
    q=np.stack(outcome);assert np.isfinite(q).all()
    return q,dict(ctx=M.sha(sh.cpu(context_z)),seeds='-'.join(seedprints),latents='-'.join(vis),cond='-'.join(sorted(set(trace))))
def get(n):
    pts,k,e,im=A.load(n);p=path(n,'blind1','45A-masking')
    rows={(int(x['task']),int(x['source'])):x for x in csv.DictReader(open(p/'inputs.csv'))}
    assert len(rows)==len(pts)*3
    return pts,k,e,im,rows
def entries(n,j,x):
    rows=[]
    for side,v in [('left',x[0]),('right',x[1]),('both',x.mean(0))]:
        for k,c in zip(KIND,v):
            order=np.argsort(c,kind='stable')
            chosen=int(order[0]);r=dict(scan=n,task=j,side=side,mode=k,choice=chosen,step=STEPS[chosen],topGap=c[order[1]]-c[chosen],
                tie=int(c[order[1]]==c[chosen]))
            for i,t in enumerate(c):r['cost'+str(i)]=t
            rows.append(r)
    return rows
@torch.no_grad()
def run(n,tag,model):
    form=where(n,tag);start=R.now();torch.cuda.reset_peak_memory_stats()
    req=dict(scan=n,tag=tag,prior=A.PINS[str(n)],model=model[-1],offsets=STEPS.tolist(),kinds=KIND,seed=list(SEED),
        generated=0,mask=64,**meta(__file__,F.__file__,M.__file__,A.__file__,P.__file__))
    if (form/'verified.json').exists():rec.verify(form,req);return
    pts,k,e,im,proof=get(n);rec.put(form/'request.json',req);files=[form/'request.json'];rows=[];logs=[]
    for j,pt in enumerate(pts):
        f=form/f'e{j:02d}.npz';r=f.with_suffix('.json')
        if not r.exists():
            t=R.now();bg,pair,a,b=library(j,pt,k,e,im,proof);x,data=energies(bg,pair,model,n,j)
            with rec.produce(f) as w:np.savez_compressed(w,cost=x)
            q=dict(scan=n,task=j,pair=M.sha(pair),scene=M.sha(bg),warp=a,coord=b,forwards=80,seconds=R.now()-t,**data)
            rec.put(r,dict(meta=q,sha=rec.sha(f),request=rec.sha(form/'request.json')))
        info=rec.read(r);assert info['request']==rec.sha(form/'request.json');rec.match(f,info['sha'])
        with np.load(f,allow_pickle=False) as z:x=z['cost']
        logs.append(info['meta']);rows+=entries(n,j,x);files.extend([f,r])
        print('ENERGY',n,j,round(R.now()-start,3),flush=True)
    assert len({v['seeds'] for v in logs})==len(pts)
    for key,out in [('predictions',rows),('profiling',logs)]:
        f=form/(key+'.csv');rec.table(f,out);files.append(f)
    rec.seal(form,req,files,count=len(rows),samples=len(pts)*80,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(form,req);print('ENERGY_DONE',n,len(rows),rec.sha(form/'verified.json'),flush=True)
def seal(tag):
    d=registry(tag);stamps={};count=0;models=set()
    for n in rec.DEV:
        f=where(n,tag);v=rec.verify(f);q=v['request']
        assert q['scan']==n and q['commit']==meta()['commit'] and q['prior']==A.PINS[str(n)]
        stamps[str(n)]=rec.sha(f/'verified.json');models.add(q['model']['stamp']);count+=v['samples']
    assert count==4480 and len(models)==1
    req=dict(tag=tag,stamps=stamps,count=count,model=models.pop(),**meta(__file__))
    rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json']);rec.verify(d,req)
    print('ENERGY_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    ap.add_argument('--tag',required=True);ap.add_argument('--seal',action='store_true');a=ap.parse_args()
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;R.setup();cv2.setNumThreads(1)
        with torch.no_grad():
            model=F.load()
            for n in a.scan:run(n,a.tag,model);gc.collect();torch.cuda.empty_cache()
