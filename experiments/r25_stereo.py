"""25C3. Rectified wide-baseline matching, no masks or true pixels in the inverse problem.
A constrained three-plane selector and an unconstrained 181-depth stereo control.
"""
from .r25_template import *
import torch.nn.functional as F
def cuda(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def hypotheses(n):return [1.60+.012*n,2.08+.018*n,2.75+.025*n]
def desc(x):
    a=cuda(x).permute(2,0,1).contiguous()
    y=(.299*a[0]+.587*a[1]+.114*a[2])[None]
    h=(y.roll(-1,1)-y.roll(1,1))*.5
    w=(y.roll(-1,2)-y.roll(1,2))*.5
    return torch.cat([a,h,w],0).contiguous()
def plane_sweep(X,Y,dx,z):
    n=len(z);j,i=torch.meshgrid(torch.arange(N,device='cuda'),torch.arange(N,device='cuda'),indexing='ij')
    val=[];best=None;at=None
    for lo in range(0,n,32):
        zz=z[lo:lo+32]
        tx=i[None]+dx*512./zz[:,None,None]
        uv=torch.stack((tx,j[None].expand_as(tx)),dim=-1)
        warped=F.grid_sample(Y[None].expand(len(zz),-1,-1,-1),(uv+.5)*(2./N)-1.,mode='bilinear',
                       padding_mode='border',align_corners=False)
        resid=(warped-X[None]).abs().clamp_max(32).mean(1)
        resid=F.avg_pool2d(resid[None],7,stride=1,padding=3,count_include_pad=False)[0]
        resid[(tx<3)|(tx>N-4)]=1.e4
        if lo==0:val.append(resid[:3].argmin(0));resid=resid[3:];zz=zz[3:]
        err,ix=resid.min(0)
        if best is None:best=err;at=zz[ix]
        else:
            at=torch.where(err<best,zz[ix],at);best=torch.minimum(best,err)
    return val[0],at,best
def masks(raw,n,v,u,world):
    # Eval only. In the hidden case label the proposed geometry, not a guessed concealed world.
    z=cuda(raw[v]['z'][world]);y=cuda(raw[u]['z'][world])
    j,i=torch.meshgrid(torch.arange(N,device='cuda'),torch.arange(N,device='cuda'),indexing='ij')
    other=i+512*(SHIFTS[v]-SHIFTS[u])/z
    match=(z-y[j,other.round().long().clamp(0,N-1)]).abs()<.00015
    region=(raw[v]['z'][0]!=raw[v]['z'][1])|(raw[v]['z'][0]!=raw[v]['z'][2])
    region=torch.as_tensor(region,device='cuda')
    usable=region&match&(other>=3)&(other<=N-4)
    cls=(z[...,None]-cuda(hypotheses(n))).abs().argmin(-1)
    assert usable.any() and ((z[usable]-cuda(hypotheses(n))[cls[usable]]).abs()<1.e-5).all()
    return z,cls,region,usable
def read(d):
    with np.load(d) as x:return x['pic']
def invert(n,images,v,u):
    z=torch.cat([cuda(hypotheses(n)),torch.arange(140,321,device='cuda')*.01])
    assert z.numel()==184
    return plane_sweep(desc(images[v]),desc(images[u]),SHIFTS[v]-SHIFTS[u],z)
def metrics(J,A,m):
    discrete,dense,_=J
    z,cls,region,ok=A
    mask=ok if m=='joint' else region
    a=1000.*(dense[mask]-z[mask]).abs()
    return dict(N=int(mask.sum()),total=int(region.sum()),cls=float((discrete[mask]==cls[mask]).float().mean()*100),
      L=float(a.clamp_max(200.).mean()),p5=float((a<=5.0001).float().mean()*100),
      p20=float((a<=20.0001).float().mean()*100),p50=float((a<=50.0001).float().mean()*100))
@torch.inference_mode()
def run(n,src,name,prior):
    d=BASE/name/f'syn{n}';d.mkdir(parents=True,exist_ok=True);assert not (d/'sealed.json').exists()
    st=time.monotonic();a=synpath(src,n);raw={};files={};Q=[]
    for v in range(4):
        with np.load(a/f'input{v}.npz') as arr:raw[v]={k:arr[k] for k in arr.files}
    for v,u in enumerate([1,0,3,2]):
        data={};timer={};targets={h:masks(raw,n,v,u,h) for h in range(3)}
        for j in range(4):
            for h in range(4):
                for s in SEEDS:
                    prompt=1 if j==3 else j
                    for rule in ['clean','raw','simple','diffusion']:
                        cond=(j,h,s) if rule=='diffusion' else (j,)
                        key=(rule,*cond)
                        if key not in data:
                            if rule=='diffusion':pair={t:read(a/f'q_{t}_{s}_{j}_{h}.npz') for t in (v,u)}
                            else:pair={t:raw[t][rule][j] for t in (v,u)}
                            torch.cuda.synchronize();t0=time.monotonic()
                            data[key]=invert(n,pair,v,u);torch.cuda.synchronize()
                            timer[key]=time.monotonic()-t0
                        J=data[key]
                        for role,target in [('prompt',prompt),('visible' if h else 'noinfo',h-1 if h else prompt)]:
                            if role=='noinfo':continue
                            for mode in ['joint','all']:
                                Q.append(dict(scene=n,v=v,other=u,seed=s,cond=j,ref=h,role=role,truth=target,mode=mode,
                                  arm=rule,secs=timer[key],**metrics(J,targets[target],mode)))
        packet={}
        for i,(key,(label,meters,loss)) in enumerate(data.items()):
            tag='_'.join(map(str,key))
            packet[tag+'_label']=label.byte().cpu().numpy()
            packet[tag+'_mm']=torch.round(meters*1000).short().cpu().numpy()
        f=f'read{v}.npz';io.npz_atomic(d/f,**packet);files[f]=io.sha(d/f)
        table(d/'pair.csv',Q)
        io.put(d/'progress.json',dict(last=v,files=files,prior=prior))
        print('STEREO',n,v,len(Q),len(data),round(time.monotonic()-st,2),flush=True)
    assert len(Q)==1792
    files['pair.csv']=io.sha(d/'pair.csv')
    io.put(d/'sealed.json',dict(scene=n,src=src,prior=prior,files=files,code=io.sha(Path(__file__)),
        seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated(),records=len(Q),unique=176))
    print('DONE',n,len(Q),round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=ALL)
    p.add_argument('--src',default='25C1');p.add_argument('--out',default='25C3')
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1);prior={k:sealed(a.src,k) for k in ALL}
    for n in a.scan:run(n,a.src,a.out,prior)
