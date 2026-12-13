"""20A: three pairwise likelihoods on one fixed, visible 3D patch; no reference data."""
from .r18_photo import *
from .r6_weak_fast import table
def common(C,c,d,e,radius,tilt,step=4096):
    z=C['direct'];device=z.device
    x,y=tocam(C,c);delta=torch.arange(-4,5,device=device).float()*(radius/4.)
    dv,du=[a.reshape(1,-1) for a in torch.meshgrid(delta,delta,indexing='ij')]
    shifts=torch.arange(-48,49,device=device).float()*.00025
    gx=grad(z,1)*C['k'][0,0]/c['k'][0,0];gy=grad(z,0)*C['k'][1,1]/c['k'][1,1]
    records=[];counts=[]
    for s in range(0,z.numel(),step):
        def vals(q):return q.flatten()[s:s+step,None]
        a=vals(z);u=vals(x)+du;v=vals(y)+dv
        slope=(vals(gx)*du+vals(gy)*dv).clamp(-.012,.012)
        depth=a+slope if tilt else a.expand_as(u)
        near=sample(c['direct'],u,v,'nearest')
        h,w=c['image'].shape
        ok=(u>=0)&(v>=0)&(u<=w-1)&(v<=h-1)&(a>.03)&(near>.02)&((near-a-slope).abs()<=.005)
        paths=[]
        for dest in (d,e):
            A,b=affine(c,dest)
            rays=torch.stack([u,v,torch.ones_like(u)],-1)@A.T
            X,Y,T=project(rays,depth,b)
            target=sample(dest['direct'],X,Y,'nearest')
            ok&=(target>.02)&(T-target<=.020)&(T>.03)
            hh,ww=dest['image'].shape
            for dz in [-.012,.012]:
                i,j,t=project(rays,depth+dz,b)
                ok&=(i>=0)&(j>=0)&(i<=ww-1)&(j<=hh-1)&(t>.01)
            paths.append((rays,b,dest['image']-128.))
        m=ok.float();cnt=m.sum(1);den=cnt.clamp_min(1.)
        def centered(I):
            Y=(I-(I*m).sum(-1,keepdim=True)/den[:,None])*m
            return Y,Y.square().sum(-1)
        ref,power=centered(sample(c['image']-128.,u,v))
        valid=ok[:,40]&(cnt>=40)&(power>=9.*den)
        def rho(x,y,a,b):
            out=(x*y).sum(-1)/torch.sqrt(a*b+den.square())
            return torch.where(valid,out.clamp(-1.,1.),-2.)
        block=[]
        for dz in shifts.split(12):
            pairs=[]
            for rays,b,img in paths:
                U,V,_=project(rays[None],depth[None]+dz[:,None,None],b)
                pairs.append(centered(sample(img,U,V)))
            (i,p),(j,q)=pairs
            block.append(torch.stack((rho(ref,i,power,p),rho(ref,j,power,q),rho(i,j,p,q)),0))
        records.append(torch.cat(block,1));counts.append(cnt.byte())
    scores=torch.cat(records,2).reshape(3,97,*z.shape)
    assert torch.isfinite(scores).all() and (scores.gt(-1.5)==scores[0,48].gt(-1.5)).all()
    return scores,torch.cat(counts).reshape_as(z)
def test20():
    h,w=64,136;dev='cuda';y,x=torch.meshgrid(torch.arange(h,device=dev),torch.arange(w,device=dev),indexing='ij')
    def cam(b,depth):
        K=tensor([[300,0,68],[0,300,32],[0,0,1]],dev);E=torch.eye(4,device=dev);E[0,3]=-.03*b
        t=x+20*b
        im=130.+32*torch.sin(.41*t+.25*y)+24*torch.cos(.3*t-.25*y)+17*torch.cos(.7*t-.29*y)
        return dict(k=K,e=E,image=im,direct=torch.full_like(im,depth))
    tests=[]
    for mm in [-4.,4.,0.]:
        c=cam(0,.45-.001*mm);d=cam(1,.45);e=cam(-1,.45)
        a,_=common(c,c,d,e,4,False)
        med=(a.argmax(1)[:,12:-12,39:-39].reshape(3,-1).median(1).values.float()-48)*.25
        tests.append(med.tolist());print('TEST',mm,med.tolist(),flush=True)
        assert (med-mm).abs().max()<=.5
    d['direct'].fill_(.35);assert (common(c,c,d,e,4,True)[0]==-2.).all()
    d['direct'].fill_(.45);c['image'].fill_(128.);assert (common(c,c,d,e,4,False)[0]==-2.).all()
    return tests
@torch.no_grad()
def run(n,out,tests):
    t=time.monotonic();M,V,err,src=origin(n);d=folder('R20')/out/f'scan{n}'
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    files={};rows=[]
    for radius in [4,8]:
        for tilt in (False,True):
            for j in IDS:
                k,l=[i for i in IDS if i!=j]
                name=f'r{radius}_t{int(tilt)}_{j}.npz'
                q,s=common(M[j],V[j],V[k],V[l],radius,tilt)
                valid=q[0,48]>-1.5
                peak=q.amax(1);delta=(q.argmax(1)-48).float()*.25
                selected=valid&(peak.amin(0)>.72)
                rows.append(dict(scan=n,cam=j,target0=k,target1=l,radius=radius,tilt=int(tilt),total=valid.numel(),
                      valid=int(valid.sum()),three=int(selected.sum()),near=int((selected&((delta.amax(0)-delta.amin(0))<=1.)).sum())))
                io.npz_atomic(d/name,scores=q.cpu().numpy(),support=s.cpu().numpy())
                files[name]=io.sha(d/name);io.put(d/'progress.json',files);table(d/'profiles.csv',rows)
                print('COMMON',n,name,rows[-1]['valid'],rows[-1]['near'],round(time.monotonic()-t,2),flush=True)
                del q
    files['profiles.csv']=io.sha(d/'profiles.csv')
    io.put(d/'sealed.json',dict(scan=n,source=src,tests=tests,roundtrip=err,files=files,code=io.sha(Path(__file__)),
        seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=argparse.ArgumentParser();p.add_argument('--out',default='20A');p.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    a=p.parse_args();tests=test20()
    for n in a.scan:run(n,a.out,tests)
