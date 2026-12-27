"""Fixed R168 Pile surface extraction. Source-only. No reference, hold-out, mask or training.
B0 is legacy Open3D. B D H E use exactly the same sparse lattice and dual surface net.
E replays the original renderer order, thresholds, transmittance and discrete ray hits.
"""
from pathlib import Path
from statistics import fmean
import os,sys,time,json,math,gc,hashlib
import numpy as np,torch
from experiments import r43_record as R,r7_mesh as Mesh
from experiments.r43_record import match,sha,read
J=Path(os.environ['J'])
assert __debug__ and J==R.ROOT/'sparse-round48/job-26122025' and J.resolve()==J
ROOT=J/'results/R168A'
PIN='552d9dbe63667d2cfe0739ff37195beae27ee27a05df82671258eea62d5f76e9'
P=sha(Path(__file__))
SRC='1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0'
SCANS=[24,37,40,106,55,63,65,69,83,97,105,110,114,118,122]
VIEWS=[22,25,28]
STEP=.00065
MU=4.*STEP
H,W=504,672
LABELS=('B','D','H','E')
def tensor(v,dtype=torch.float32):return torch.as_tensor(v,dtype=dtype,device='cuda').contiguous()
def arr(v):return v.detach().cpu().contiguous().numpy()
def timepoint():
    torch.cuda.synchronize()
    return time.monotonic()
def get(n):
    assert n in SCANS
    d=ROOT/f'scan{n}';base=read(ROOT/'all-sealed.json',PIN)
    seal=read(d/'sealed.json',base[str(n)])
    assert seal['request']['program']==SRC and seal['request']['scan']==n
    p=d/'Pile';match(p/'verified.json',seal['cells']['Pile'])
    v=R.verify(p)
    assert v['request']['tag']=='Pile' and v['field']['count']==H*W*3
    assert v['field']['sha']==v['files']['field.json'] and v['positions']==seal['positions']
    with np.load(p/'median.npz',allow_pickle=False) as f:
        k,e,z=(f[a] for a in ['K','E','z'])
    assert k.shape==(3,3,3) and e.shape==(3,4,4) and z.shape==(3,H,W)
    assert np.isfinite(z).all() and z.min()>=0 and .20<np.median(z)<3
    x=match(p/'surface.ply',v['mesh']['sha'])
    assert np.isfinite(k).all() and np.isfinite(e).all()
    return dict(n=n,p=p,field=v['field']['sha'],x=x,k=k,e=e,z=z,seal=seal['cells']['Pile'],med=v['files']['median.npz'])
def baseline(s,file):
    rec=Mesh.write_mesh(file,[Mesh.grid_mesh(dict(K=k,w2c=e),z) for k,e,z in zip(s['k'],s['e'],s['z'])])
    assert rec['sha']==sha(s['x'])==sha(file)
    return rec
def open3d_standard(s):
    import open3d as o
    I=o.pipelines.integration
    v=I.ScalableTSDFVolume(voxel_length=STEP,sdf_trunc=MU,color_type=I.TSDFVolumeColorType.NoColor,volume_unit_resolution=16,depth_sampling_stride=1)
    for k,e,z in zip(s['k'],s['e'],s['z']):
        assert np.allclose(k[2],[0,0,1]) and abs(k[0,1])<1.e-4
        a=o.camera.PinholeCameraIntrinsic(W,H,k[0,0],k[1,1],k[0,2],k[1,2])
        assert np.max(np.abs(a.intrinsic_matrix-k))<1.e-4
        dep=o.geometry.Image(np.array(z,dtype='f4',order='C',copy=True))
        empty=o.geometry.Image(np.zeros((H,W,3),'u1'))
        rgbd=o.geometry.RGBDImage.create_from_color_and_depth(empty,dep,depth_scale=1.,depth_trunc=float(z.max()+1.),convert_rgb_to_intensity=False)
        v.integrate(rgbd,a,e.astype('f8'))
    g=v.extract_triangle_mesh()
    return (np.asarray(g.vertices).copy(),np.asarray(g.triangles).copy()),dict(version=o.__version__,step=STEP,mu=MU)

KERNEL=r"""
extern "C" __global__ void replay171(const int *ptr,const int *id,const float *g,const float *z,
    const float *att,float *pw,float *diag,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float t=1.f,median=0.f,sum=0.f;int count=0;
    for(int a=ptr[i];a<ptr[i+1];a++){
        float alpha=att[id[a]]*g[a];
        if(alpha<1.f/255.f)continue;
        float u=t*(1.f-alpha);
        if(u<.0001f)break;
        pw[a]=t*alpha;sum+=pw[a];
        if(t>.5f)median=z[a];
        t=u;count++;
    }
    diag[5*i+0]=1.f-t;
    diag[5*i+1]=median;
    diag[5*i+2]=sum;
    diag[5*i+3]=count;
    float off=0.f;
    for(int a=ptr[i];a<ptr[i+1];a++)if(fabsf(z[a]-median)>2.6f)off+=pw[a];
    diag[5*i+4]=off;
}
extern "C" __global__ void project171(const int *blocks,const float *R,const float *K,
    const float *med,const float *q,const float *mass,const int *ptr,const float *z,const float *prob,
    float *out,int n,int h,int w,float step,float trunc){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int k=i/729,off=i%729;
    float x=((float)(8*blocks[3*k]+off/81)+.5f)*step;
    float y=((float)(8*blocks[3*k+1]+off/9%9)+.5f)*step;
    float zz=((float)(8*blocks[3*k+2]+off%9)+.5f)*step;
    float a=0.f,b=0.f,c=0.f,d=0.f,wa=0.f,wb=0.f,wc=0.f;
    for(int v=0;v<3;v++){
        const float *r=R+16*v,*m=K+9*v;
        float X=x*r[0]+y*r[1]+zz*r[2]+r[3];
        float Y=x*r[4]+y*r[5]+zz*r[6]+r[7];
        float Z=x*r[8]+y*r[9]+zz*r[10]+r[11];
        if(Z<.01f)continue;
        int u=(int)floorf((m[0]*X+m[1]*Y)/Z+m[2]+.5f);
        int j=(int)floorf((m[3]*X+m[4]*Y)/Z+m[5]+.5f);
        if(u<0||j<0||u>=w||j>=h)continue;
        int p=(v*h+j)*w+u;
        float delta=(med[p]-Z)/trunc;
        if(med[p]<=0.f||delta< -1.f)continue;
        float base=fminf(delta,1.f),wt=q[p];
        float cond=0.f;
        for(int t=ptr[p];t<ptr[p+1];t++){
            if(prob[t]>0.f)cond+=prob[t]*fmaxf(-1.f,fminf(1.f,(z[t]*.001f-Z)/trunc));
        }
        a+=base;wa+=1.f;
        b+=wt*base;wb+=wt;
        c+=wt*mass[p]*base;wc+=wt*mass[p];
        d+=wt*cond;
    }
    out[i]=wa>0.f?a/wa:2.f;
    out[i+n]=wb>0.f?b/wb:2.f;
    out[i+2*n]=wc>0.f?c/wc:2.f;
    out[i+3*n]=wc>0.f?d/wc:2.f;
}
"""
def engine(work):
    from experiments import r33_order as O
    return O.Device(work,O.KERNEL+KERNEL,('collect','replay171','project171'))

@torch.no_grad()
def events(s,eng):
    from experiments import r46_rowengine as M,r33_order as O
    geo,_=M.arrays(s['p'],s['field'])
    g=M.sh.tensors(geo);xyz=g['xyz'];n=H*W
    ptr=[];depth=[];prob=[];total=0;qs=[];masses=[]
    for i,(k,e,med) in enumerate(zip(s['k'],s['e'],s['z'])):
        spec=O.calibration(k,e,H,W).raster_settings
        focal=math.sqrt(W*H/(4.*spec.tanfovx*spec.tanfovy))
        v=spec.viewmatrix
        freq=focal/(xyz@v[:3,2]+v[3,2]).clamp_min(.02)
        mix=(1.125*(freq/g['reference']).square()-.125).clamp(0.,1.)
        lo,hi=g['axis'].T.contiguous().unbind(0)
        att=torch.lerp(lo,hi,mix).clamp(0.,.86).contiguous()
        inputs=(xyz,g['quat'],g['scale'],torch.zeros_like(xyz),att[:,None].contiguous())
        a,q=O.incidence(eng,k,e,H,W,inputs,1,True)
        assert q['n']==n and q['changed']<.001*n and q['mean_a']<.0001,q
        rz=torch.where(a['aa']>=.5,a['za'],0.)
        z=tensor(med).view(-1)*1000.
        errz=float((z-rz).abs().max())
        assert errz<.001,(s['n'],i,q,errz)
        w=torch.zeros_like(a['g']);m=torch.empty((n,5),device='cuda')
        eng('replay171',n,a['ptr'],a['ids'],a['g'],a['z'],att,w,m,n)
        assert torch.isfinite(m).all() and torch.all(w>=0)
        err=float((m[:,0]-m[:,2]).abs().max());assert err<1.e-5
        accept=(z>0)&(m[:,0]>=.5)&((m[:,1]-z).abs()<.05)
        assert int(((z>0)&~accept).sum())<n*.001
        # In the rare case the independent event kernel disagrees, replace the
        # affected ray by its exact deployed median and total hit mass.
        fb=(z>0)&~accept
        if bool(fb.any()):
            assert torch.all(a['ptr'].diff()[fb]>0)
            mask=torch.repeat_interleave(fb,a['ptr'].diff().long())
            w[mask]=0.
            ids=a['ptr'][:-1][fb].long()
            a['z'][ids]=z[fb]
            w[ids]=a['aa'][fb]
        mass=torch.where(fb,a['aa'],m[:,2])
        assert torch.all(mass[z>0]>.4999) and torch.all(mass<=1.00001)
        masses.append(mass.contiguous())
        ptr.append(a['ptr'][:-1]+total);depth.append(a['z']);prob.append(w)
        total+=w.numel()
        q.update(view=VIEWS[i],peak_error_mm=errz,conservation=err,repairs=int(fb.sum()),
           multipoint=float((m[accept,3]>1).float().mean()),off=float((m[accept,4]/m[accept,2]).mean()),
           below=float((1.-m[accept,0]).mean()),mean_hits=float(m[accept,3].mean()))
        qs.append(q);print('EVENTS171',s['n'],VIEWS[i],total,q['repairs'],q['off'],flush=True)
        del a
    assert total<2**31
    slots=torch.cat(ptr+[tensor([total],torch.int32)])
    assert slots.dtype==torch.int32 and int(slots[0])==0 and torch.all(slots.diff()>=0)
    return (torch.cat(masses),slots,torch.cat(depth),torch.cat(prob)),qs

def encode(p):
    # Signed lattice vertices. Identical coordinates map to identical integer keys.
    p=p.long()+1048576
    return (p[:,0]*2097152+p[:,1])*2097152+p[:,2]
def decode(x):
    return torch.stack((x//4398046511104,(x//2097152)%2097152,x%2097152),1).int()-1048576
def support(s):
    k,e,z=tensor(s['k']),tensor(s['e']),tensor(s['z'])
    j,i=torch.meshgrid(torch.arange(H,device='cuda'),torch.arange(W,device='cuda'),indexing='ij')
    xy=torch.stack((i,j,torch.ones_like(i)),2).float().reshape(-1,3)
    cells=[];qs=[];diag=[]
    for a in range(3):
        t=z[a].view(-1);on=t>0
        x=(xy@torch.inverse(k[a]).T*t[:,None]-e[a,:3,3])@e[a,:3,:3]
        assert torch.isfinite(x).all() and x.abs().max()<500.
        cells.append(torch.floor(x[on]/(STEP*8)).int())
        pos=torch.ones_like(t);den=torch.full_like(t,3.)
        for b in range(3):
            if b==a:continue
            y=x@e[b,:3,:3].T+e[b,:3,3]
            uv=y@k[b].T
            uv=torch.floor(uv[:,:2]/uv[:,2:].clamp_min(.01)+.5).long()
            u,v=uv.T
            inbound=(u>=0)&(v>=0)&(u<W)&(v<H)&(y[:,2]>.01)&on
            other=z[b,v.clamp(0,H-1),u.clamp(0,W-1)]
            diff=other-y[:,2]
            comparable=inbound&(other>0)&(diff>=-MU)
            pos+=torch.where(comparable,torch.exp(-.5*(diff/(.5*MU)).square()),0.)
            den+=(comparable&(diff>MU)).float()
        q=pos/den;qs.append(q)
        diag.append(dict(mean=float(q[on].mean()),strong=float((q[on]>.8).float().mean()),
            conflict=float((den[on]>3.).float().mean())))
    known=decode(torch.unique(encode(torch.cat(cells))))
    axes=torch.arange(-1,2,dtype=torch.int32,device='cuda')
    buf=(known[:,None,:]+torch.cartesian_prod(axes,axes,axes)[None]).view(-1,3)
    blocks=decode(torch.unique(encode(buf))).contiguous()
    assert 8<len(blocks)<1500000
    print('LATTICE171',s['n'],len(known),len(blocks),diag,flush=True)
    return blocks,(e,k,z,torch.cat(qs)),diag
def local_indices():
    x=torch.arange(8,device='cuda')
    offsets=torch.cartesian_prod(x,x,x)
    b=tensor([[i//4,i//2%2,i%2] for i in range(8)],torch.long)
    stride=tensor([81,9,1],torch.long)
    neigh=((offsets[:,None]+b[None])*stride).sum(-1)
    return offsets.int(),neigh
def collect(vol,blocks,index):
    offsets,neigh=index
    a=vol[:,neigh]
    mi,ma=a.amin(2),a.amax(2)
    select=(mi<0)&(ma>=0)&(ma<1.1)
    i,j=torch.where(select)
    c=(blocks[i]*8+offsets[j]).contiguous()
    return encode(c),a[i,j]
def dual(keys,val,step=STEP):
    # Place one point per fully observed sign-changing cell. A quad is
    # permitted only where all four cells at a crossing edge were observed.
    keys,ix=keys.sort();val=val[ix]
    assert len(keys)>0 and bool(torch.all(keys.diff()>0)) and bool(torch.isfinite(val).all())
    coords=decode(keys)
    off=tensor([[i//4,i//2%2,i%2] for i in range(8)])
    mean=val.new_zeros((len(keys),3));count=val.new_zeros(len(keys))
    for bit in (4,2,1):
        for i in range(8):
            if i&bit:continue
            a,b=val[:,i],val[:,i+bit]
            use=(a<0)!=(b<0)
            p=torch.where(use,a/(a-b),0.)
            mean+=use[:,None]*(off[i]+p[:,None]*(off[i+bit]-off[i]))
            count+=use
    assert count.min()>0
    x=(coords.double()+.5+(mean/count[:,None]).double())*step
    assert torch.isfinite(x).all()
    faces=[];holes=0
    diff=[4398046511104,2097152,1]
    uidx=tensor([[0,1,2],[0,2,3]],torch.long)
    vidx=tensor([[1,2,3],[1,3,0]],torch.long)
    for k,bit in enumerate([4,2,1]):
        a,b=val[:,0],val[:,bit]
        cut=(a<0)!=(b<0)
        u,v=diff[(k+1)%3],diff[(k+2)%3]
        q=keys[cut,None]-tensor([0,u,u+v,v],torch.long)
        ids=torch.searchsorted(keys,q).clamp_max(len(keys)-1)
        yes=(keys[ids]==q).all(1);holes+=int((~yes).sum())
        ids=ids[yes]
        which=(a[cut][yes]<0)
        ids=torch.where(which[:,None],ids,ids[:,[0,3,2,1]])
        d02=(x[ids[:,0]]-x[ids[:,2]]).square().sum(1)
        d13=(x[ids[:,1]]-x[ids[:,3]]).square().sum(1)
        faces.append(torch.where((d02<=d13)[:,None,None],ids[:,uidx],ids[:,vidx]).reshape(-1,3))
    f=torch.cat(faces)
    assert len(f)>0
    used=torch.zeros(len(x),dtype=torch.bool,device=x.device);used[f]=True
    remap=used.cumsum(0,dtype=torch.int32)-1
    return (arr(x[used]),arr(remap[f])),dict(cells=len(x),unpaired=holes,isolated=int((~used).sum()))
def check_dual():
    # Shifted plane with known metric intercept, one complete quad.
    xyz=tensor([[0,0,0],[0,1,0],[0,0,1],[0,1,1]],torch.int32)
    val=tensor([[-.375]*4+[.625]*4]*4)
    (x,f),q=dual(encode(xyz),val,1.)
    assert len(x)==4 and len(f)==2 and abs(x[:,0]-.875).max()<1e-7
    assert np.all(np.cross(x[f[:,1]]-x[f[:,0]],x[f[:,2]]-x[f[:,0]])[:,0]>0)
    print('PLANE171_OK',q,flush=True)
@torch.no_grad()
def joint(s,eng,ops=LABELS):
    assert set(ops)<=set(LABELS) and ops
    t=timepoint()
    events_args,info=events(s,eng)
    ta=timepoint()
    blocks,xyz,obs=support(s)
    index=local_indices()
    stats={k:[] for k in ops}
    for b in blocks.split(4096):
        n=len(b)*729
        raw=torch.empty((4,n),device='cuda',dtype=torch.float32)
        eng('project171',n,b,*xyz,*events_args,raw,n,H,W,float(STEP),float(MU))
        for key in ops:
            a,b8=collect(raw[LABELS.index(key)].view(-1,729),b,index)
            if len(a):stats[key].append((a,b8))
    tm=timepoint()
    note=dict(compiler=eng.sha,inputs=info,observations=obs,blocks=len(blocks),step=STEP,mu=MU,events_s=ta-t,lattice_s=tm-ta)
    del blocks,raw,xyz,events_args
    for key in ops:
        begin=timepoint()
        d=stats.pop(key);assert d
        (x,f),meta=dual(torch.cat([x[0] for x in d]),torch.cat([x[1] for x in d]))
        sec=timepoint()-begin
        print('DUAL171',s['n'],key,len(x),len(f),round(ta-t,3),round(tm-ta,3),round(sec,3),flush=True)
        yield key,(x,f),dict(note,**meta,dual_s=sec)

def synthetic_projection(eng):
    # Independent double-precision check on an entire brick, including miss,
    # opacity weighting, clipping and the same ray with two separated events.
    h=w=8;n=729;step=.00065;tau=4.*step
    a=np.eye(4,dtype='f4')[None].repeat(3,0);a[:,2,3]=.8
    k=np.eye(3,dtype='f4')[None].repeat(3,0);k[:,0,0]=k[:,1,1]=620.
    y=np.array([.80112,.80273,.804132],dtype='f4')
    cap=np.array([.84,.89,.96],dtype='f4')
    weights=np.array([.41,.75,.93],dtype='f4')
    prob=np.array([[.51,.33],[.55,.34],[.72,.24]],dtype='f4')
    dep=np.stack([y,y+.0022],1)*1000.
    b=tensor([[0,0,0]],torch.int32)
    vals=[tensor(a),tensor(k)]+[tensor(x.repeat(h*w)) for x in (y,weights,cap)]
    u=tensor(np.arange(0,6*h*w+1,2),torch.int32)
    vals+=[u,tensor(dep.repeat(h*w,0)),tensor(prob.repeat(h*w,0))]
    ans=torch.empty((4,n),device='cuda')
    eng('project171',n,b,*vals,ans,n,h,w,step,tau)
    out=[]
    for i in range(n):
        z=(i%9+.5)*step+float(a[0,2,3]);delta=(y.astype(float)-z)/tau;v=delta>=-1.
        b0=np.minimum(1.,delta)[v];wt=weights[v];m=cap[v];den=(wt*m).sum()
        allhit=np.sum(prob*np.clip((dep.astype(float)*.001-z)/tau,-1.,1.),axis=1)
        out.append([b0.mean(),np.average(b0,weights=wt),np.average(b0,weights=wt*m),np.sum(allhit[v]*wt)/den])
    err=float(abs(np.array(out).T-arr(ans)).max())
    assert err<.00008 and bool((ans[3]-ans[2]).abs().max()>.02),err
    print('TSDF171_REFERENCE',err,flush=True)

def check():
    assert STEP>0. and MU==4*STEP
    for n in SCANS:
        s=get(n)
        print('INPUT171',n,s['seal'],s['field'],round(float(s['z'].max()),6),flush=True)
    print('INPUT171_VERIFIED',P,flush=True)
if __name__=='__main__':
    assert sys.argv[1]=='check'
    check()
