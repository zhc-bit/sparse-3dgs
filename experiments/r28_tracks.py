"""28A. Symmetric 3 x N tracks on the same pixel grid. No geometry or labels in matching."""
from .r27_relief import *
from .r27_edges import reciprocity
from .r23_sweep import bundle23,HASHES,IDS
from .r27_match import getnet,SHA

def out28(n,name):
    assert name.isalnum()
    d=folder('R28')/name/f'scan{n}'
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def b28(n,stage):return bundle23(n,stage,'R28')
def verified28(n,stage,f):
    d,q,h=b28(n,stage)
    return io.verified(d/f,q['files'][f])
def lock28(stage):
    hashes={}
    for n in NS:
        d,q,h=b28(n,stage)
        for f,g in q['files'].items():io.verified(d/f,g)
        hashes[str(n)]=h
    return hashes


def inputs28(n):
    assert list(IDS)==[22,25,28]
    photos=[]
    for i,v in enumerate(IDS):
        p=folder('R1')/f'data/scan{n}/image/{v:06d}.png'
        with Image.open(io.verified(p,HASHES[n][i+1])) as im:
            rgb=np.asarray(im.convert('RGB'))
            assert rgb.shape==(1200,1600,3)
            photos.append(cv2.resize(rgb[:,200:1400],(256,256),interpolation=cv2.INTER_AREA))
    center=reference27(n)
    assert center.shape==photos[1].shape and center.dtype==np.uint8
    diff=np.abs(photos[1].astype(float)-center).mean()
    print('SOURCE',n,diff,flush=True)
    photos[1]=center
    return np.stack(photos),float(diff)

def collection(n,source,mode):
    if mode=='real':
        for i,v in enumerate((*IDS,*TARGETS)):
            yield ('input' if i<3 else 'extra',0,'photo',0,v,0.,source[i] if i<3 else extra27(n,v),None)
    else:
        for entry,seeds in [('official',(23,*OLD)),('adapter',(23,)),('adapter-caption',(23,))]:
            for seed in seeds:
                for direction in MOTION:
                    row,T0,images=archived(n,entry,seed,direction)
                    for i,img in enumerate(images):
                        yield entry,seed,direction,i,-1,float(T0[i,0,3]),img,row if i==0 else None

@torch.inference_mode()
def run28(n,out,net,mode,scale):
    precision();d=out28(n,out);st=time.monotonic();files={};meta={};A=[];B=[];C=[]
    if mode=='real':
        source,diff=inputs28(n);meta['central_resample_difference']=diff
        K,E=zip(*(lens(n,v,1.,256) for v in IDS))
        io.npz_atomic(d/'sources.npz',rgb=source,K=np.stack(K),E=np.stack(E),ids=np.asarray(IDS))
        files['sources.npz']=io.sha(d/'sources.npz')
    else:
        with np.load(verified28(n,'28A1','sources.npz')) as ar:source=ar['rgb']
        meta.update(real=b28(n,'28A1')[2],archive=b27(n,'27I2')[2])
    def tensor(a):
        b=T(a).div(127.5).sub(1.).permute(0,3,1,2).contiguous()
        if scale>1:b=torch.nn.functional.interpolate(b,scale_factor=scale,mode='bilinear',align_corners=False)
        return b
    s=tensor(source);g=xy(256,256)
    for idx,(entry,seed,action,frame,view,intent,pic,receipt) in enumerate(collection(n,source,mode)):
        if receipt is not None:C.append(dict(scan=n,**receipt))
        assert pic.shape==(256,256,3) and pic.dtype==np.uint8
        x=tensor(pic[None].copy()).expand_as(s)
        f=net(torch.cat([s,x]),torch.cat([x,s]),num_flow_updates=12)[-1]
        if scale>1:f=torch.nn.functional.interpolate(f,size=(256,256),mode='bilinear',align_corners=False)/scale
        f=f.permute(0,2,3,1).contiguous()
        assert torch.isfinite(f).all()
        q,r=(f+g).chunk(2)
        valid=inside(q,256,256)
        fb=torch.stack([reciprocity((a,o),(b,inside(b,256,256)),g) for a,o,b in zip(q,valid,r)])
        info=dict(scan=n,idx=idx,entry=entry,seed=seed,mode=action,frame=frame,view=int(view),intent=intent)
        A.append(dict(**info,digest=fingerprint(pic),mad25=float(np.abs(pic.astype(float)-source[1]).mean())))
        for i,v in enumerate(IDS):
            ok=(fb[i]<.75)&inside(g,256,256)
            def md(y):return float(y[ok].median()) if ok.any() else -1.
            B.append(dict(**info,src=int(v),pixels=256**2,inframe=int(valid[i].sum()),accepted=int(ok.sum()),
                 fb=md(fb[i]),flow=md(f[i].norm(dim=-1)),du=md(f[i,:,:,0]),dv=md(f[i,:,:,1])))
        name=f'f{idx:03d}.npz'
        io.npz_atomic(d/name,q=q.cpu().numpy(),r=r.cpu().numpy(),fb=fb.cpu().numpy(),valid=valid.cpu().numpy())
        files[name]=io.sha(d/name)
        if mode=='real' or frame%4==3:
            for name,rows in [('frames',A),('pairs',B),('conditions',C)]:
                if rows:table(d/(name+'.csv'),rows)
            io.put(d/'progress.json',dict(scan=n,last=A[-1],files=files,seconds=time.monotonic()-st))
            print('TRACK',n,mode,idx+1,len(B),round(time.monotonic()-st,1),flush=True)
    assert (len(A),len(C))==((11,0) if mode=='real' else (240,15))
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,mode=mode,scale=scale,files=files,source=[fingerprint(x) for x in source],
      code=io.sha(Path(__file__)),model=SHA,rows=len(B),frames=len(A),seconds=time.monotonic()-st,**meta))
    print('DONE',n,mode,scale,len(A),len(B),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    p.add_argument('--mode',choices=['real','video'],required=True);p.add_argument('--scale',type=int,default=1,choices=[1,2])
    a=p.parse_args();cv2.setNumThreads(1);torch.set_num_threads(2);net=getnet()
    for n in a.scan:run28(n,a.out,net,a.mode,a.scale)
