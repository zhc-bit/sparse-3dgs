"""R51A. Recover an ordered physical event stream from the actual frozen
2DGS raster buffers. Source arithmetic follows the existing pinned 33B2
collector and 46K rows. Memory is bounded per image. Labels never enter
the rasterizer or the event generation kernels.
"""
import os,sys,hashlib,time,gc,math
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
import r48_depth as D
from r48_depth import R,J,read,sha,eng,E,Q,M,V,B,k,sets
from experiments import r33_order as O,r46_sparseop as S
VERSION=sha(Path(__file__).resolve())
PROGRAM=r"""
extern "C" __global__ void layers(
 const int *pix,const int *ranges,const int *ordered,const float *m,const float *xy,
 const float *rgba,const int *ptr,int *cnt,int *uid,float *row,float *trace,int *median,
 int n,int W,int emit){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 int id=pix[i],x=id%W,y=id/W,tile=(y/16)*((W+15)/16)+x/16;
 int begin=ranges[2*tile],end=ranges[2*tile+1],num=0,hit=-1,chosen=-1,active=1,worked=0,turn=0;
 float T=1.f,acc=0.f,dep=0.f,first=0.f,mode=0.f,big=0.f,prev=-1.f;
 for(int c=begin;c<end;c++){
    int j=ordered[c];const float *p=m+j*9;
    float A=fmaf(float(x),p[6],-p[0]),B=fmaf(float(x),p[7],-p[1]),C=fmaf(float(x),p[8],-p[2]);
    float U=fmaf(float(y),p[6],-p[3]),V=fmaf(float(y),p[7],-p[4]),F=fmaf(float(y),p[8],-p[5]);
    float div=fmaf(A,V,-B*U);if(div==0.f)continue;
    float u=fmaf(B,F,-C*V)/div,v=fmaf(C,U,-A*F)/div;
    float dx=xy[2*j]-x,dy=xy[2*j+1]-y;
    float r=fmaf(u,u,v*v),s=2.f*fmaf(dx,dx,dy*dy);
    float z=r<=s?fmaf(u,p[6],fmaf(v,p[7],p[8])):p[8];if(z<.2f)continue;
    float fall=-.5f*fminf(r,s);if(fall>0.f)continue;
    float h=expf(fall);if(.86f*h<1.f/255.f)continue;
    if(!emit){++num;continue;}
    float a=fminf(.99f,rgba[4*j+3]*h),before=T,eff=0.f;
    if(active&&a>=1.f/255.f){
        float next=T*(1.f-a);
        if(next<.0001f)active=0;
        else{
            if(!worked)first=z;
            if(T>.5f){dep=z;hit=j;chosen=num;}
            if(T*a>big){big=T*a;mode=z;}
            eff=a;T=next;++worked;
        }
    }
    float mass=before*eff;acc+=mass;
    turn+=(z<prev-1.e-6f);prev=z;
    int q=ptr[i]+num;
    if(q<ptr[i+1]){
        uid[q]=j;float *out=row+6*q;
        out[0]=z*1000.f;out[1]=a;out[2]=eff;out[3]=before;out[4]=mass;out[5]=acc;
    }
    ++num;
 }
 cnt[i]=num;
 if(!emit)return;
 float *t=trace+7*i;
 t[0]=T;t[1]=acc;t[2]=dep*1000.f;t[3]=first*1000.f;t[4]=mode*1000.f;t[5]=worked;t[6]=turn;
 int ok=(1.f-T>=.5f&&dep>.01f);
 median[2*i]=ok?hit:-1;median[2*i+1]=ok?chosen:-1;
}
extern "C" __global__ void nearest_layer(
 const int *ptr,const float *table,const float *truth,const int *med,float *out,int *best,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float val=1.e9f,near=0.f,mass=0.f,early=0.f,late=0.f,Ta=0.f;
 int ordinal=-1;
 for(int j=ptr[i];j<ptr[i+1];++j){
    const float *p=table+j*6;
    float d=p[0]-truth[i];float e=fabsf(d);
    if(e<val){val=e;ordinal=j-ptr[i];near=p[0];Ta=p[3];}
    if(e<=5.f)mass+=p[4];
    else if(d<-5.f)early+=p[4];else late+=p[4];
 }
 best[i]=ordinal;
 float *r=out+i*6;r[0]=val;r[1]=near;r[2]=mass;r[3]=early;r[4]=late;r[5]=Ta;
}
"""
def engine():
    d=J/'temp51'/VERSION[:18]
    S.validate()
    return O.Device(d,PROGRAM,('layers','nearest_layer'))
def digest(a):
    h=hashlib.sha256()
    for x in a:
        data=x.detach().contiguous().view(-1)
        for chunk in data.split(8*2**20):h.update(memoryview(chunk.cpu().numpy()).cast('B'))
    return h.hexdigest()
def recorded(f,view):
    from diff_surfel_rasterization import _C
    real=_C.rasterize_gaussians;cache=[]
    def look(*a,**kw):
        x=real(*a,**kw);cache.append(x);return x
    with patch.object(_C,'rasterize_gaussians',look):r=D.render(f,view)
    assert len(cache)==1
    size,_,maps,_,gb,bb,ib=cache[0]
    h,w=r['alpha'].shape;n=len(f.geo['xyz']);tiles=((h+15)//16)*((w+15)//16)
    viewof=lambda t,z:dict(O.views_of(t,z))
    fp,si=torch.float32,torch.int32
    geom=viewof(gb,[('depth',n,4,fp),('skip',3*n,1,None),('radii',n,4,si),('center',2*n,4,fp),('plane',9*n,4,fp),('rgba',4*n,4,fp)])
    order=viewof(bb,[('list',size,4,si)])['list']
    ranges=viewof(ib,[('acc',h*w*3,4,fp),('n',h*w*2,4,si),('bins',2*tiles,4,si)])['bins']
    assert order.min()>=0 and order.max()<n and ranges.min()>=0 and ranges.max()==size
    return r,(ranges,order,geom['plane'],geom['center'],geom['rgba'])
@torch.no_grad()
def stream(e,selected,r,buf):
    w=r['z'].shape[1];pix=selected.to(torch.int32).contiguous()
    n=len(pix);fi=torch.float32
    assert n>0 and pix.min()>=0 and pix.max()<r['z'].numel()
    cnt=torch.zeros_like(pix);tmp=pix.new_zeros(1);foo=tmp.float()
    e('layers',n,pix,*buf,tmp,cnt,tmp,foo,foo,tmp,n,w,0)
    ptr=torch.nn.functional.pad(cnt.cumsum(0,dtype=torch.int32),(1,0));length=int(ptr[-1])
    assert 0<=length<2**28 and cnt.min()>=0
    uid=pix.new_empty(length);table=foo.new_empty((length,6));summary=foo.new_empty((n,7));median=pix.new_empty((n,2))
    e('layers',n,pix,*buf,ptr,cnt,uid,table,summary,median,n,w,1)
    assert torch.equal(cnt,ptr.diff()) and torch.isfinite(table).all() and torch.isfinite(summary).all()
    mass=(summary[:,0]+summary[:,1]-1.).abs()
    assert float(mass.max())<=2e-5
    ix=pix.long()
    alpha=r['alpha'].view(-1)[ix];z=r['z'].view(-1)[ix]*1000.;ids=r['id'].view(-1)[ix]
    active=ids>=0
    drift=abs(1.-summary[:,0]-alpha)
    mismatch=(ids!=median[:,0])|(active&((z-summary[:,2]).abs()>.05))|(drift>1.e-4)
    if n>1000:assert float(mismatch.float().mean())<=.001,(int(mismatch.sum()),n,float(drift.max()))
    return dict(pix=pix,ptr=ptr,uid=uid,table=table,trace=summary,median=median,exact=ids,
        disagree=mismatch,drift=drift,err=mass,depth=z)
def nearest(e,b,y):
    n=len(y);out=y.new_empty((n,6),dtype=torch.float32);indices=b['pix'].new_empty(n)
    e('nearest_layer',n,b['ptr'],b['table'],y.float().contiguous(),b['median'],out,indices,n)
    assert torch.isfinite(out).all()
    return out,indices
def saved(b):
    return [b[x] for x in ('pix','ptr','uid','table','trace','median','exact')]
def sample_event(d,v,b,nstep,geometry=False):
    # Retain full stacks for fixed sample rays in addition to the exact replay manifest.
    sel=torch.arange(0,len(b['pix']),nstep,device='cuda')
    counts=b['ptr'].diff()[sel];tag=torch.arange(len(sel),device='cuda')
    ptr=torch.nn.functional.pad(counts.cumsum(0,dtype=torch.int32),(1,0))
    row=tag.repeat_interleave(counts.long());offset=torch.arange(len(row),device='cuda')-ptr[row]
    ix=b['ptr'][sel[row]].long()+offset
    with R.produce(d/f'events{v}.npz') as f:
        np.savez_compressed(f,ptr=k.arr(ptr),**{t:k.arr(b[t][sel]) for t in ('pix','trace','median','exact','disagree','depth')},
            uid=k.arr(b['uid'][ix]),table=k.arr(b['table'][ix]))
@torch.no_grad()
def test():
    e=engine();eng.setup()
    src=J/'results/48B/scan24/111';v=R.verify(src);f=M.fetched(src,v['field']['sha'])
    bank,_=E.A.E.bank(24)
    cam,kv,ex,im,y,s=bank[0]
    view=eng.P.View('score',kv,ex,1200,1600,'readout',-1)
    a=(y>0).flatten().nonzero().flatten()
    t=time.monotonic()
    for j in range(2):
        r,buf=recorded(f,view);b=stream(e,a,r,buf);memo=digest(saved(b))
        if j:assert memo==key
        key=memo;ne,ids=nearest(e,b,y.flatten()[a]);z=b['trace']
        print('STACK',j,cam,len(a),len(b['table']),int(b['ptr'].diff().max()),int(b['disagree'].sum()),float(b['err'].max()),float(b['drift'].max()),int((ne[:,0]<=5).sum()),round(time.monotonic()-t,3),key,flush=True)
        del b,buf,r
if __name__=='__main__':test()
