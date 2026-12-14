"""R33F2. Protect observable ray pivots against insertion of ANY subset of a fixed proposal bank.
The guarantee is conditional on a fixed event stream. Validate real CUDA output after selection.
"""
from .r33_visibility import *
from .r33_order import forward,Device,KERNEL
import itertools,math
# Keep exactly the 2DGS footprint replay code from the separately validated collector.
_event=KERNEL[KERNEL.index('    int j=index[k];'):KERNEL.index('    if(.86f*h<1.f/255.f)')]
BOUND=r"""
extern "C" __global__ void budgets(
 const int *range,const int *index,const float *plane,const float *center,const float *att,
 int start_extra,int w,int n,float chroma,int *flag,float *report,float *maximum){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n)return;
 int iy=row/w,ix=row-iy*w,tile=(iy/16)*((w+15)/16)+ix/16;
 int start=range[2*tile],stop=range[2*tile+1];
 float x=ix,y=iy,charge=0.f,amount=0.f,limit=0.f;
 int count=0,head=0,cut=stop;
 for(int pass=0;pass<2;pass++){
    float T=1.f;
    for(int k=start;k<stop;k++){
""" + _event + r"""
        float alpha=h*att[j];
        if(alpha<1.f/255.f)continue;
        if(j<start_extra){
           float next=T*(1.f-alpha);
           if(!pass&&T>.5f&&next<=.5f){cut=k;limit=logf(2.f*T);}
           T=next;
           continue;
        }
        if(!pass){
           count++;charge+=T*alpha;
           if(T>.5f){head++;amount-=log1pf(-alpha);}
        }else{
           int id=j-start_extra,bits=0;
           if(k<cut && amount>=limit && -log1pf(-alpha)*head>=limit)bits|=1;
           if(charge>chroma && T*alpha*count>chroma)bits|=2;
           if(bits)atomicOr(flag+id,bits);
           atomicMax((int*)(maximum+id),__float_as_int(T*alpha));
        }
    }
    if(!pass){
        if(cut==stop)limit=logf(2.f*T);
        limit=fmaxf(0.f,limit-.0005f);
        report[4*row]=count;report[4*row+1]=charge;
        report[4*row+2]=head>0&&amount>=limit;
        report[4*row+3]=charge>chroma;
        if(!count)break;
    }
 }
}
"""
def grant(e,cam,g,nold,B,flag,maximum):
    s=cam.raster_settings;h,w=s.image_height,s.image_width
    assert g[4].max()<=.86 and g[3].max()<=1. and g[3].min()>=0.
    _,_,p,l,m=forward(cam,g)
    q=g[0].new_empty(h*w,4)
    e('budgets',h*w,p,l,m['plane'],m['center'],g[4].contiguous(),nold,w,h*w,float(B),flag,q,maximum)
    return dict(n=len(q),has=int((q[:,0]>0).sum()),total=int(q[:,0].sum()),
       peak=float(q[:,1].max()),median=int(q[:,2].sum()),color=int(q[:,3].sum()),
       outside=int((flag>0).sum()),a=int(((flag&1)>0).sum()),b=int(((flag&2)>0).sum()))
def pivot_case(alpha,ids,c,mask):
    t=1.;value=0.;pivot=-1
    for j,(a,x) in enumerate(zip(alpha,c)):
        if not mask[j] or a<1./255:continue
        v=t*(1.-a)
        if v<.0001:break
        if t>.5 and v<=.5:pivot=j
        value+=t*a*x;t=v
    return pivot,value,1.-t
def brute(trials=192):
    rng=np.random.default_rng(21133);total=0;kept=0;max_change=0.;nbefore=0
    for _ in range(trials):
        n=26;c=rng.random(n);a=rng.random(n)**2*.86
        x=rng.choice(n,7,replace=False)
        a[x]=rng.choice([.004,.005,.01,.29,.6,.86],len(x))
        if _%8==0:
            x=np.array([0,20,21,22,23,24,25]);a[x]=.0045;a[1:20]=.65
        base=np.ones(n,bool);base[x]=False
        i,r,h=pivot_case(a,x,c,base)
        t=1.;U=0.;Z=0.;head=[];q={};limit=None
        for j in range(n):
            if a[j]<1./255:continue
            if not base[j]:
                q[j]=t*a[j];U+=q[j]
                if t>.5:
                    Z-=np.log1p(-a[j]);head.append(j)
            else:
                v=t*(1.-a[j])
                if t>.5 and v<=.5:limit=np.log(2.*t)
                t=v
        if limit is None:limit=np.log(2.*t)
        allowed=[]
        for j in x:
            if j in head and Z>=limit and -np.log1p(-a[j])*len(head)>=limit:continue
            if U>.0058 and q[j]*len(x)>.0058:continue
            allowed.append(j);nbefore+=int(j in head)
        kept+=len(allowed)
        for choices in itertools.product((False,True),repeat=len(allowed)):
            mask=base.copy();mask[allowed]=choices
            a1,r1,h1=pivot_case(a,x,c,mask)
            change=max(abs(r1-r),abs(h1-h))
            assert a1==i and change<=.0058+2*.0001/.14+1.e-6
            total+=1;max_change=max(max_change,change)
    assert total>trials and kept>0 and nbefore>0
    return dict(trials=trials,total=total,kept=kept,before=nbefore,max_delta=max_change)
def replay_safety(cam,before,g):
    after=render(cam,*g)
    z=depth32(before);h=depth32(after)
    changed=((z>0)!=(h>0))
    d=(z-h).abs()*1000.;a=(before['alpha']-after['alpha']).abs()
    c=(before['rgb']-after['rgb']).abs().amax(-1)
    bad=(d>.01)|(a>2/255.)|(c>2/255.)|changed
    return dict(bad=int(bad.sum()),cover=int(changed.sum()),depth=int((d>.01).sum()),
         color=int((c>2/255).sum()),alpha=int((a>2/255).sum()),maxZ=float(d.max()),
         maxC=float(c.max()),maxA=float(a.max()),zbits=int((d!=0).sum()))
def banks(w,M,bank):
    return [(name,i,cam,render(cam,*query(cam,M))) for name,cams in bank.items() for i,(cam,_) in enumerate(cams)]
def replay_all(n,k,views,F,rows):
    for kind,i,cam,parent in views:
        r=replay_safety(cam,parent,query(cam,F))
        rows.append(dict(scan=n,arm=k,scale=kind,view=i,**r))
def bankdata(n,src,base):
    w,P,ids=load_light(n,src,base);bank,hs=capture(n,w)
    return w,P,ids,banks(w,P,bank),hs
def obtain(n,w,P,views,e,name,flat,chroma):
    model,ids,dist=ring(w,P,flat=flat)
    flag=torch.zeros(len(ids),dtype=torch.int32,device='cuda');peak=dist*0.
    nold=len(P['parent']['base'][0]);rows=[]
    for kind,i,cam,_ in views:
        g=query(cam,model)
        r=grant(e,cam,g,nold,chroma,flag,peak)
        rows.append(dict(scan=n,family=name,scale=kind,view=i,**r))
    return model,ids,dist,flag,peak,rows
@torch.no_grad()
def solve33(n,tag,src,base,lock,chroma):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    if (scene(n,tag)/'sealed.json').exists():
        d,q,h=receipt(n,tag);assert q['lock']==lock and q['chroma']==chroma
        for p0,h in q['files'].items():io.verified(d/p0,h)
        return
    assert lock[str(n)]==receipt(n,src)[2];d=out(n,tag);files={}
    checks=brute()
    eng=Device(d,BOUND,('budgets',))
    w,P,ids,views,hs=bankdata(n,src,base);bounds=[];rows=[];groups={};data={}
    for name,flat in [('slant',False),('plane',True)]:
        m,tags,dist,flag,peak,q=obtain(n,w,P,views,eng,name,flat,chroma)
        data[name]=arr(flag);data[name+'_peak']=arr(peak)
        bounds+=q;table(d/'limits.csv',bounds)
        allowed=torch.where(flag==0)[0];pool=len(allowed)
        g=torch.Generator(device='cuda').manual_seed(3305+n)
        assert pool>1000
        print('BOUND',n,name,pool,len(tags),checks['total'],round(time.monotonic()-t,2),flush=True)
        selection=dict(all=allowed,even=allowed[::2],worst=allowed[torch.argsort(peak[allowed],descending=True)[:pool//3]])
        for r in range(4):selection['draw'+str(r)]=allowed[torch.randperm(pool,device='cuda',generator=g)[:pool//2].sort().values]
        groups[name]=pool
        for key,ii in selection.items():
            trial,_=extension(P,subset(m,tags,ii.sort().values),ids)
            replay_all(n,name+'_'+key,views,trial,rows)
            table(d/'replay.csv',rows)
            print('SUBSET',n,name,key,len(ii),sum(x['bad'] for x in rows[-len(views):]),round(time.monotonic()-t,2),flush=True)
    archive(d,files,'sets',**data)
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    # Preserve violations as failures even if the program exited normally.
    bad=sum(v['bad'] for v in rows)
    finish(n,tag,d,files,__file__,type='admission',parent=src,base_arm=base,lock=lock,groups=groups,
            chroma=chroma,tests=checks,photos=hs,violations=bad,ptx=eng.sha,
            seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),bad,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    p.add_argument('--src',default='33E1');p.add_argument('--out',required=True)
    p.add_argument('--base',default='bothrgb');p.add_argument('--chroma',type=float,default=.0058)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze(a.src,ns)
    for n in a.scan:solve33(n,a.out,a.src,a.base,lock,a.chroma)
