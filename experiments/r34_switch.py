"""34B3. Enumerate action subsets locally on sorted ray events with a fixed global order.
IDs are 1-based. Negative IDs are old events to be withdrawn; positive IDs are substitutes.
A conflict forbids the full assignment and all supersets for a hereditary guarantee.
"""
from .r33_order import Device,forward,KERNEL
from .r34_nominate import *
from .r34_sets import check_sets
foot=KERNEL[KERNEL.index('    int j=index[k];'):KERNEL.index('    if(.86f*h<1.f/255.f)')]
# Collected color is already clamped at query time. Background is black.
preamble=r"""
 int iy=row/w,ix=row-iy*w,tile=(iy/16)*((w+15)/16)+ix/16;
 int start=range[2*tile],stop=range[2*tile+1];
 float x=ix,y=iy;
"""
switch_program=r"""
extern "C" __global__ void pivots(
 const int *range,const int *index,const float *plane,const float *center,const float *att,
 const int *where,int w,int n,int *points,float *depth){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n)return;
 int row=where[t];
""" + preamble + r"""
 float trans=1.f;
 points[t]=-1;depth[t]=0.f;
 for(int k=start;k<stop;k++){
""" + foot + r"""
    float alpha=h*att[j];if(alpha<1.f/255.f)continue;
    float next=trans*(1.f-alpha);
    if(trans>.5f&&next<=.5f){points[t]=j;depth[t]=distance;break;}
    trans=next;
 }
}
extern "C" __global__ void touch(
 const int *range,const int *index,const float *plane,const float *center,const float *att,
 const int *act,int w,int n,int *active){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n)return;
""" + preamble + r"""
 for(int k=start;k<stop;k++){
    if(!act[index[k]])continue;
""" + foot + r"""
    if(att[j]*h>=1.f/255.f){active[row]=1;return;}
 }
}
__device__ float dc34(float x,float y,float z){return fmaxf(fabsf(x),fmaxf(fabsf(y),fabsf(z)));}
extern "C" __global__ void certify(
 const int *range,const int *index,const float *plane,const float *center,const float *att,
 const int *act,const float *color,const int *where,const float *baseline,
 int w,int n,int *veto,float *benefit,int *report){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n)return;
 int row=where[t];
""" + preamble + r"""
 int list[7];int len=0,excess=0;
 int *stat=report+12*t;
 for(int k=start;k<stop;k++){
    if(!act[index[k]])continue;
""" + foot + r"""
    if(att[j]*h<1.f/255.f)continue;
    int sg=act[j],uid=sg>0?sg:-sg;
    int at=0;while(at<len&&list[at]<uid)at++;
    if(at<len&&list[at]==uid)continue;
    if(len==7){
        excess=1;
        if(at==7){atomicOr(veto+uid,63);continue;}
        atomicOr(veto+list[6],63);len=6;
    }
    for(int m=len;m>at;m--)list[m]=list[m-1];
    list[at]=uid;len++;
 }
 stat[0]=len;stat[1]=excess;
 // Every discarded identity is globally vetoed, hence it is in its old state below.
 const float *base=baseline+12*row;
 float z0=base[0],a0=base[1],r0=base[2],g0=base[3],b0=base[4];
 float rr=base[5],gg=base[6],bb=base[7],goal=base[8],err=base[9],target=base[11];
 int readout=(int)base[10];
 int geo=0,all=0,exact=0,single=0,geoonly=0,initial=0,hi=0;
 int count=1<<len;
 for(int m=0;m<count;m++){
    if((1<<(hi+1))<=m)hi++;
    float T=1.f,z=0.f,R=0.f,G=0.f,B=0.f;
    for(int k=start;k<stop;k++){
""" + foot + r"""
        float alpha=h*att[j];if(alpha<1.f/255.f)continue;
        int sg=act[j];
        if(sg){
           int uid=sg>0?sg:-sg;
           int v=0;while(v<len&&list[v]!=uid)v++;
           if(v==len){if(sg>0)continue;}
           else if(((m>>v)&1)!=(int)(sg>0))continue;
        }
        float nt=T*(1.f-alpha);if(nt<.0001f)break;
        float weight=alpha*T;R=fmaf(weight,color[3*j],R);
        G=fmaf(weight,color[3*j+1],G);B=fmaf(weight,color[3*j+2],B);
        if(T>.5f)z=distance*1000.f;T=nt;
    }
    float a=1.f-T;
    if(a<.5f)z=0.f;
    float da=fabsf(a-a0),dz=fabsf(z-z0),dc=dc34(R-r0,G-g0,B-b0);
    int tight=dz>.0095f||da>1.98f/255.f||dc>1.98f/255.f;
    if(!m){
       initial=dz>.001f||da>1.e-5f||dc>1.e-5f;
       stat[2]=initial;
       if(initial){for(int i=0;i<len;i++)atomicOr(veto+list[i],31);return;}
       continue;
    }
    int geom=goal>0.f&&fabsf(z-goal)>2.4995f;
    int light=err<=.04f&&(da>.09998f||dc34(R-rr,G-gg,B-bb)>err+.03998f);
    int bad=geom||light;
    int bit=1<<hi;
    if(geom&&!(m&geo))geo|=bit;
    if(bad&&!(m&all))all|=bit;
    if(tight&&!(m&exact))exact|=bit;
    if(!(m&(m-1))){
        if(bad)single|=bit;
        if(geom)geoonly|=bit;
        if(readout==list[hi])benefit[readout]=fminf(fabsf(target-z0),5.f)-fminf(fabsf(target-z),5.f);
    }else if(bad&&!(m&single))stat[7]++;
    stat[3]++;stat[4]+=geom;stat[5]+=bad;stat[6]+=tight;
    if(m==count-1){stat[8]=bad;stat[9]=!bad&&all;stat[10]=single;stat[11]=all;}
 }
 for(int i=0;i<len;i++){
    int b=1<<i,v=0;
    if(b&geo)v|=1;if(b&all)v|=2;if(b&exact)v|=4;if(b&single)v|=8;if(b&geoonly)v|=16;
    if(v)atomicOr(veto+list[i],v);
 }
}
"""
def projected34(cam,G):
    s=cam.raster_settings;h,w=s.image_height,s.image_width
    assert s.bg.abs().max()==0 and G[3].min()>=0 and G[3].max()<=1
    _,_,r,ix,m=forward(cam,G)
    return h,w,(r,ix,m['plane'],m['center'],G[4].contiguous())
def hit34(device,cam,G,pix):
    h,w,op=projected34(cam,G);j=torch.full_like(pix,-1);z=G[0].new_zeros(len(pix))
    if len(pix):device('pivots',len(pix),*op,pix,w,len(pix),j,z)
    return j,z
def info34(before,im,goal=None,whom=None,y=None):
    z=depth32(before)*1000.;c=before['rgb'];a=before['alpha']
    if goal is None:goal=torch.zeros_like(z)
    if whom is None:whom=y=torch.zeros_like(z)
    err=(c-im).abs().amax(-1)
    mask=(goal>0.)&((goal-z).abs()<=2.5)
    return torch.cat((z[...,None],a[...,None],c,im,torch.where(mask,goal,0.)[...,None],
        err[...,None],whom.float()[...,None],y[...,None]),-1).contiguous()
def certify34(device,n,cam,G,act,ref,block,gain):
    h,w,op=projected34(cam,G)
    assert ref.shape==(h,w,12) and len(act)==len(G[0]) and ref.isfinite().all()
    active=act.new_zeros(h*w)
    device('touch',len(active),*op,act,w,len(active),active)
    idx=torch.where(active!=0)[0].int().contiguous()
    report=act.new_zeros(len(idx),12)
    if len(idx):
        device('certify',len(idx),*op,act,G[3].contiguous(),idx,ref,w,len(idx),block,gain,report)
    q=dict(scan=n,n=h*w,active=len(idx),anchors=int((ref[:,:,8]>0).sum()),reliable=int((ref[:,:,9]<=.04).sum()))
    for index,j in enumerate(['arity','overflow','drift','tested','bad_geometry','bad_combined','bad_strict','joint','complete','cancellation']):
        q[j]=int(report[:,index].long().sum())
    q.update(coupled_rays=int((report[:,7]>0).sum()),multiple=int((report[:,0]>1).sum()))
    return q
def violations34(before,after,ref):
    z=depth32(after)*1000.;err=(after['rgb']-ref[...,5:8]).abs().amax(-1)
    da=(after['alpha']-before['alpha']).abs()
    dz=(z-ref[...,0]).abs();dc=(after['rgb']-before['rgb']).abs().amax(-1)
    a=(ref[...,8]>0.)&((z-ref[...,8]).abs()>2.5)
    b=(ref[...,9]<=.04)&((da>.10)|(err>ref[...,9]+.04))
    c=(dz>.01)|(da>2./255.)|(dc>2./255.)
    return dict(geometry=int(a.sum()),color=int(b.sum()),either=int((a|b).sum()),exact=int(c.sum()),
        z01=int((dz>.1).sum()),z1=int((dz>1.).sum()),z5=int((dz>5.).sum()),lost=int(((ref[...,0]>0)&(z==0)).sum()),
        maxz=float(dz.max()),maxc=float(dc.max()),maxa=float(da.max()))
