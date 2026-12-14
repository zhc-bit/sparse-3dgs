"""33B2. Verify ordered per-ray evidence on a fixed physical Gaussian field.
Use the 2DGS forward operator's own projected tensors and sorted tile list as inputs.
The kernel below is an independent replay of their optical effects. Do not pass labels.
"""
from .r33_optical import *
from . import r6_dtu_nvrtc as nv
from .r22_surfel import quat
import ctypes as ct

KERNEL=r"""
extern "C" __global__ void collect(
 const int *where, const int *range, const int *index, const float *plane, const float *center,
 const float *rgba, const float *color, const float *att, const int *ptr, int *id, float *factor,
 float *z, float *dc, float *out, int *counts, int w,int n,int emit){
 int row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=n)return;
 int xy=where[row], iy=xy/w,ix=xy-iy*w,tile=(iy/16)*((w+15)/16)+ix/16;
 int start=range[2*tile],stop=range[2*tile+1],m=0,screen=0,hits=0,behind=0;
 float x=ix,y=iy, T=1.f, median=0.f,R=0.f,G=0.f,B=0.f,prev=-1.f,chosen=-1.f;
 int done=0;
 for(int k=start;k<stop;k++){
    int j=index[k];
    const float *p=plane+9*j;
    float a=fmaf(x,p[6],-p[0]),b=fmaf(x,p[7],-p[1]),c=fmaf(x,p[8],-p[2]);
    float d=fmaf(y,p[6],-p[3]),e=fmaf(y,p[7],-p[4]),f=fmaf(y,p[8],-p[5]);
    float div=fmaf(a,e,-b*d);
    if(div==0.f)continue;
    float u=fmaf(b,f,-c*e)/div, v=fmaf(c,d,-a*f)/div;
    float dx=center[2*j]-x,dy=center[2*j+1]-y;
    float r=fmaf(u,u,v*v),l=2.f*fmaf(dx,dx,dy*dy);
    float distance=r<=l?fmaf(u,p[6],fmaf(v,p[7],p[8])):p[8];
    if(distance<.2f)continue;
    float h=expf(-.5f*fminf(r,l));
    if(.86f*h<1.f/255.f)continue;
    if(emit){
        int dest=ptr[row]+m;
        if(dest<ptr[row+1]){
            id[dest]=j;factor[dest]=h;z[dest]=distance*1000.f;dc[dest]=p[8]*1000.f;
        }
    }
    m++;screen+=(r>l);behind+=(distance<prev-1.e-6f);prev=distance;
    float alpha=att[j]*h;
    if(done||alpha<1.f/255.f)continue;
    float next=T*(1.f-alpha);
    if(next<.0001f){done=1;continue;}
    float gain=T*alpha;
    R=fmaf(gain,color[3*j],R);G=fmaf(gain,color[3*j+1],G);B=fmaf(gain,color[3*j+2],B);
    if(T>.5f){median=distance;chosen=(r>l);}
    T=next;hits++;
 }
 counts[row]=m;
 float *o=out+9*row;
 o[0]=1.-T;o[1]=median;o[2]=R;o[3]=G;o[4]=B;o[5]=screen;o[6]=hits;o[7]=behind;o[8]=chosen;
}
"""
class Device:
    def __init__(self,d,code=KERNEL,names=('collect',)):
        torch.cuda.init();torch.empty(1,device='cuda')
        self.driver=ct.CDLL('libcuda.so.1')
        self.module=ct.c_void_p();self.fn={}
        with patch.object(nv.gpu,'KERNEL',code):
            ptx,self.sha=nv.ptx(d/'ptx',torch)
        self.check(self.driver.cuModuleLoadData(ct.byref(self.module),ct.c_char_p(ptx)))
        for name in names:
            var=ct.c_void_p();self.check(self.driver.cuModuleGetFunction(ct.byref(var),self.module,name.encode()))
            self.fn[name]=var
    def check(self,x):
        if x!=0:raise RuntimeError('CUDA status '+str(x))
    def __call__(self,name,n,*args):
        assert 0<n<2**31
        vals=[]
        for a in args:
            if isinstance(a,torch.Tensor):
                assert a.is_cuda and a.is_contiguous() and a.dtype in (torch.int32,torch.float32)
                vals.append(ct.c_void_p(a.data_ptr()))
            elif isinstance(a,int):vals.append(ct.c_int(a))
            elif isinstance(a,float):vals.append(ct.c_float(a))
            else:raise TypeError(type(a))
        params=(ct.c_void_p*len(vals))(*[ct.addressof(v) for v in vals])
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.fn[name],(n+127)//128,1,1,128,1,1,0,stream,params,None))

def views_of(buffer,layout):
    # The pinned public CUDA code allocates each typed tensor on 128-byte boundaries.
    assert buffer.dtype==torch.uint8 and buffer.is_cuda and buffer.is_contiguous() and buffer.data_ptr()%128==0
    offset=0
    for name,count,size,kind in layout:
        offset=(offset+127)//128*128;end=offset+count*size
        assert end<=buffer.numel()
        if kind is not None:
            value=buffer[offset:end].view(kind);assert len(value)==count
            yield name,value
        offset=end

def forward(cam,g):
    from diff_surfel_rasterization import _C
    s=cam.raster_settings
    h,w=s.image_height,s.image_width;X,Q,S,C,A=[x.contiguous() for x in g];n=len(X)
    assert A.min()>=0. and A.max()<=.86
    empty=X.new_empty(0)
    m,rgb,maps,radii,gb,bb,ib=_C.rasterize_gaussians(s.bg,X,C,A,S,Q,s.scale_modifier,empty,
        s.viewmatrix,s.projmatrix,s.tanfovx,s.tanfovy,h,w,empty,s.sh_degree,s.campos,s.prefiltered,s.debug)
    assert int(m)>0 and maps.shape==(7,h,w)
    fl,it=torch.float32,torch.int32
    geom=dict(views_of(gb,[('depth',n,4,fl),('_',3*n,1,None),('radii',n,4,it),
        ('center',2*n,4,fl),('plane',9*n,4,fl),('rgba',4*n,4,fl)]))
    tiles=((h+15)//16)*((w+15)//16)
    gate=dict(views_of(ib,[('acc',3*w*h,4,fl),('n',2*w*h,4,it),('range',2*tiles,4,it)]))
    index=dict(views_of(bb,[('list',m,4,it)]))['list']
    assert len(index)==m and int(index.min())>=0 and int(index.max())<n
    spans=gate['range'].view(-1,2)
    assert spans.min()>=0 and spans.max()==m and (spans[:,1]>=spans[:,0]).all()
    assert (spans[:,1]-spans[:,0]).sum()==m
    ids=index[::max(1,m//3000)].long()
    torch.testing.assert_close(geom['rgba'].reshape(-1,4)[ids,3],A.flatten()[ids],rtol=0,atol=1.e-7)
    assert (radii[ids]>0).all()
    return rgb,maps,gate['range'],index,geom

def lattice(k,s):
    D=np.array([[s,0,(s-1)/2],[0,s,(s-1)/2],[0,0,1.]])
    return D@k
def coords(h,b,s):
    assert s in (-3,1,3)
    if s<0:
        assert h%3==0 and b%3==0
        return h//3,b//3,lambda u:u[1::3,1::3].contiguous(),1./3.
    return h*s,b*s,lambda u:u,float(s)

@torch.no_grad()
def incidence(engine,K,E,h,b,G,s,emit=True):
    H,W,sub,ds=coords(h,b,s)
    cam=calibration(lattice(K,ds),E,H,W)
    rgb,M,table_ids,list_ids,geom=forward(cam,G)
    where=torch.arange(H*W,dtype=torch.int32,device='cuda').reshape(H,W)
    if s>0:where=where[s//2::s,s//2::s]
    pix=where.flatten().contiguous();n=len(pix)
    assert int(pix.min())>=0 and int(pix.max())<H*W
    buf=G[0].new_empty(n,9);counts=pix.new_empty(n)
    args=(pix,table_ids,list_ids,geom['plane'],geom['center'],geom['rgba'],G[3].contiguous(),G[4].contiguous())
    stub=buf.new_zeros(1)
    engine('collect',n,*args,counts,counts,stub,stub,stub,buf,counts,W,n,0)
    limit=int(counts.sum());assert limit>0 and limit<2**30 and counts.min()>=0
    ptr=F.pad(counts.cumsum(0,dtype=torch.int32),(1,0))
    pkg={}
    if emit:
        ids=pix.new_empty(limit);value=buf.new_empty(limit);z=buf.new_empty(limit);c=buf.new_empty(limit)
        engine('collect',n,*args,ptr,ids,value,z,c,buf,counts,W,n,1)
        assert torch.equal(counts,ptr.diff()) and ids.min()>=0 and ids.max()<len(G[0])
        assert value.min()>0. and value.max()<=1. and z.min()>=199.9 and c.min()>=199.9
        pkg=dict(ptr=ptr,ids=ids,g=value,z=z,center=c)
    alpha=M[1].flatten()[pix.long()];dep=M[5].flatten()[pix.long()]
    assert torch.isfinite(buf).all() and dep.isfinite().all()
    erra=(buf[:,0]-alpha).abs();errc=(buf[:,2:5]-rgb.view(3,-1)[:,pix.long()].T).abs().amax(1)
    good=alpha>=.5;hit=buf[:,0]>=.5;errz=abs(buf[:,1]-dep)*1000.
    diff=(hit!=good)|(good&hit&(errz>.05))
    q=dict(scale=s,n=n,events=limit,tiles=len(list_ids),max_count=int(counts.max()),
       screen=int(buf[:,5].sum(dtype=torch.float64)),hits=int(good.sum()),changed=int(diff.sum()),raster=int((hit!=good).sum()),
       front=int((good&hit&(errz>1.)).sum()),reversal=int((buf[:,7]>0).sum()),
       lowpass=int((good&(buf[:,8]>.5)).sum()),mean_a=float(erra.mean()),max_a=float(erra.max()),
       mean_c=float(errc.mean()),max_c=float(errc.max()),gt255=int((errc>1./255).sum()))
    pkg.update(za=dep*1000.,aa=alpha,shape=tuple(where.shape))
    return pkg,q
def data33(n):
    inp,geom,base=source(n);w,b,G=payload(n,base,'middle')
    f=get(n,geom,'anchors')
    target=T(w['z'])*torch.exp(T(f['delta'])*.001)*1000.
    mask=T(f['keep'],torch.bool)
    return w,G,target,mask
def fake33(engine):
    K=np.array([[54.,0.,21.],[0.,53.,17.],[0.,0.,1.]])
    a,b=36,45
    gen=torch.Generator(device='cuda').manual_seed(33707)
    r=lambda *s:torch.rand(*s,device='cuda',generator=gen)
    t=1640;X=torch.cat([.34*(r(t,2)-.5),.59+.04*r(t,1)],1)
    Q=F.normalize(r(t,4)-.5,dim=-1)
    s=.004+.009*r(t,2);color=r(t,3)
    opacity=.86*r(t,1);opacity[::4]=.003
    scenes=[]
    for i,wider in ((1,False),(3,False),(-3,False),(-3,True)):
        S=s.clone()
        if wider:S[::5]*=4.
        data,z=incidence(engine,K,np.eye(4),a,b,(X,Q,S,color,opacity),i)
        z.update(wide=wider)
        assert z['changed']<=max(1,z['n']*.005) and z['mean_c']<.0003,z
        assert z['screen']>0,z
        # At one third resolution these small disks are entirely screen-filtered.
        if i<0 and not wider:assert z['reversal']==0 and z['screen']==z['events'],z
        else:assert z['reversal']>0,z
        scenes.append(z)
    return scenes
@torch.no_grad()
def verify(n,tag):
    precise();d=out(n,tag);t=time.monotonic();files={};torch.cuda.reset_peak_memory_stats()
    engine=Device(d);checks=fake33(engine);print('TEST',n,[(q['n'],q['changed'],q['mean_c']) for q in checks],flush=True)
    w,G,y,on=data33(n);h,b=on.shape[-2:]
    rows=[]
    for i in range(3):
        for s in [1,-3,3]:
            a,q=incidence(engine,w['K'][i],w['E'][i],h,b,G,s)
            sub=coords(h,b,s)[2]
            m=sub(on[i]).flatten()
            q.update(scan=n,view=int(SOURCES[i]),anchors=int(m.sum()),
                right=int((m&(a['aa']>=.5)&(abs(a['za']-sub(y[i]).flatten())<=2.5)).sum()))
            rows.append(q);table(d/'events.csv',rows)
            print('REAL',n,i,s,q['n'],q['events'],q['changed'],q['gt255'],round(q['mean_c'],8),round(time.monotonic()-t,2),flush=True)
            assert q['changed']<.001*q['n'] and q['mean_c']<.0001,q
            del a
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    finish(n,tag,d,files,__file__,sha=engine.sha,tests=checks,base=receipt(n,source(n)[-1])[2],
           seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True);a=p.parse_args()
    for n in a.scan:verify(n,a.out)