"""21C1b. Validate a second, independent rasterization and test new subpixel phases."""
from .r21_gpu import *
from .r18_exact import camera_specs
PHASES=[(0.,0.),(.5,.5)]+[(u/4.,v/4.) for u in range(4) for v in range(4) if (u,v) not in [(0,0),(2,2)]]
def proof(cam,S,Q,shift):
    # Include a full 1/127 subgrid of all image pixels, independent of prediction.
    h,w=Q.shape;idx=np.arange(0,h*w,127)
    r=io.raw_rays(cam,np.stack([idx%w,idx//w],1)+np.asarray(shift))
    a=cast(S,r);b=Q.flatten()[to(idx)].cpu().numpy()
    ok=np.isfinite(a)&np.isfinite(b);error=abs(a[ok]-b[ok])
    return dict(sample=len(a),status=int((np.isfinite(a)!=np.isfinite(b)).sum()),common=int(ok.sum()),
         wrong=int((error>.1).sum()),worst=float(error.max()) if len(error) else 0.,
         q999=float(np.quantile(error,.999)) if len(error) else 0.)
def tally(n,k,group,j,v,p):
    rows=[]
    for i,key in zip([1,2,3,4],['empty','pre5','pre20','near']):
        for lim in [.5,1.,2.,4.]:
            use=v[i]<=lim
            width=(v[i].double()-.02).clamp(0.,lim)
            width=torch.where(width<.05,0.,width)
            rows.append(dict(scan=n,arm=k,group=group,phase=j,event=key,width=lim,edges=int(use.sum()),
                area=float((p*lim*use.double()).sum()),limited=float((p*width).sum())))
    return rows
@torch.no_grad()
def run(n,out):
    torch.set_num_threads(2);st=time.monotonic();d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    gpu=Device(d);assert test_raster(gpu);print('TEST',n,gpu.key,flush=True)
    (X,F),p,tag,h=load21(n);scenes={'parent':(X,F)}
    for k in KINDS:scenes[k]=strips(X,p,k,4.)
    masks={k:store_mesh(*v) for k,v in scenes.items()};lib={k:geometry(*v) for k,v in scenes.items()}
    verify=[];counts=[];summ=[];files={};length=to(p['length'])
    for group in ['work','native']:
        cams=[(k,c) for g,k,c,z in camera_specs(n) if g==group];assert len(cams)==3
        shape=(512,684) if group=='work' else (1200,1600)
        meshes={name:{k:projection(v,cam) for k,v in masks.items()} for name,cam in cams}
        aggregate={}
        for j,shift in enumerate(PHASES if group=='native' else PHASES[:1]):
            single={}
            for name,cam in cams:
                geo=meshes[name]
                P,_=gpu.run(geo['parent'],shape,shift)
                if j in [0,1,7,15]:verify.append(dict(scan=n,arm='parent',group=group,cam=name,phase=j,**proof(cam,lib['parent'],P,shift)))
                for k in KINDS:
                    Z,v=gpu.run(geo[k],shape,shift,P)
                    if j in [0,1,7,15]:verify.append(dict(scan=n,arm=k,group=group,cam=name,phase=j,**proof(cam,lib[k],Z,shift)))
                    known=P.isfinite();front=known&(Z+5<P)
                    counts.append(dict(scan=n,arm=k,group=group,cam=name,phase=j,n=P.numel(),valid=int(known.sum()),
                      hit=int(Z.isfinite().sum()),new=int((~known&Z.isfinite()).sum()),early5=int(front.sum()),early20=int((known&(Z+20.<P)).sum())))
                    if k not in single:single[k]=v
                    else:
                        single[k][:5]=torch.minimum(single[k][:5],v[:5]);single[k][5]=torch.maximum(single[k][5],v[5])
            for k,v in single.items():
                if k not in aggregate:aggregate[k]=v.clone()
                else:
                    aggregate[k][:5]=torch.minimum(aggregate[k][:5],v[:5]);aggregate[k][5]=torch.maximum(aggregate[k][5],v[5])
                summ.extend(tally(n,k,group,j,aggregate[k],length))
                if j in [0,1,3,7,15]:
                    f=f'{k}_{group}_{j}.npz'
                    io.npz_atomic(d/f,exact=v.cpu().numpy(),multi=aggregate[k].cpu().numpy())
                    files[f]=io.sha(d/f)
            for f,rows in [('projection.csv',counts),('grid.csv',verify),('limit.csv',summ)]:table(d/f,rows)
            io.put(d/'progress.json',files)
            print('PHASE',n,group,j,sum(x['wrong']+x['status'] for x in verify),round(time.monotonic()-st,1),flush=True)
        del meshes
    for f in ['projection.csv','grid.csv','limit.csv']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,source=h,phases=PHASES,files=files,ptx=gpu.key,code=io.sha(Path(__file__)),
      kernel=io.sha(Path(__file__).with_name('r21_gpu.py')),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-st))
    print('DONE',n,len(verify),len(counts),len(summ),round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a.add_argument('--out',default='21C1b')
    b=a.parse_args()
    for n in b.scan:run(n,b.out)
