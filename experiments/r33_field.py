"""R33C. Enforce actual ordered extinction inequalities from calibrated photo matches.
No held-out images, masks or GT enter fitting. Units mm. All opacities in [0,.86].
"""
from .r33_order import *
PROGRAM=KERNEL+r"""
extern "C" __global__ void pick(
 int *p, float *g,float *z,float *y,int *ab,float *dec,float near_mm,int n){
    int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=n)return;
    int f=p[r],t=p[r+1],b=-1,e=-1;
    float target=y[r];float best=1.e25f;
    if(target>0.f){
        int j=f;
        float mass=0.f,cap=0.f;
        while(j<t){
            bool in=fabsf(z[j]-target)<=near_mm;
            if(!in){mass+=-log1pf(-.24f*g[j]);cap+=-log1pf(-.86f*g[j]);j++;continue;}
            int a=j; float low=mass;
            float near=near_mm;
            while(j<t&&fabsf(z[j]-target)<=near_mm){
                near=fminf(near,fabsf(z[j]-target));
                mass+=-log1pf(-.24f*g[j]);cap+=-log1pf(-.86f*g[j]);j++;
            }
            if(cap<.6931472f)continue;
            float loss=fmaxf(low-.6931472f,0.f)+fmaxf(.6931472f-mass,0.f)+.03f*near-.04f*fminf(1.f,mass-low);
            if(loss<best){best=loss;b=a;e=j;}
        }
    }
    ab[2*r]=b;ab[2*r+1]=e;
    dec[r]=b<0?-1.f:best;
}
// A linear lower minorant of a thresholded optical depth and its global upper chord.
// Pick the zero minorant instead if the fixed tangent would be negative at the prior.
extern "C" __global__ void lines(float *g,float *lo,float *off,float *hi,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float v=g[i],x=v*.36f;
    float a=v/(1.f-x),b=-log1pf(-x)-.36f*a;
    b=fminf(b,-1.f/(255.f*(1.f-x)));
    if(.24f*a+b<=0.f){a=0.f;b=0.f;}
    lo[i]=a;off[i]=b;hi[i]=-log1pf(-v*.86f)/.86f;
}
extern "C" __global__ void solve(
 const int *ptr,const int *idx,const int *ab,const float *lo,const float *off,const float *hi,
 const float *a,const float *target,const float *coverage,float *grad,float *diag,float *stats,
 float lab,float vis,int mode,int n){
    int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=n)return;
    int f=ptr[r],t=ptr[r+1],b=ab[2*r],e=ab[2*r+1];
    float L=0.f,U=0.f,C=0.f,L2=0.f,U2=0.f,C2=0.f,L1=0.f,U1=0.f,C1=0.f;
    for(int j=f;j<t;j++){
        int i=idx[j];float x=a[i],l=lo[j],u=hi[j];float v=l*x+off[j];
        C+=v;C1+=l;C2+=l*l;
        if(j<e){L+=v;L1+=l;L2+=l*l;}
        if(j<b){U+=u*x;U1+=u;U2+=u*u;}
    }
    const float r0=.69314718056f;
    float w=b<0?0.f:lab;
    float du=fmaxf(0.f,U-r0+.02f),dl=fminf(0.f,L-r0-.02f),dc=fminf(0.f,C-coverage[r]);
    float au=w/(.05f+U2),al=w/(.05f+L2),ac=coverage[r]>.0f?vis/(.05f+C2):0.f;
    if(mode==2){
        float *v=stats+6*r;
        v[0]=U;v[1]=L;v[2]=C;v[3]=au*du*du+al*dl*dl+ac*dc*dc;
        v[4]=du;v[5]=b>=0?-dl:0.f;
        return;
    }
    if(mode==0&&au*du==0.f&&al*dl==0.f&&ac*dc==0.f)return;
    for(int j=f;j<t;j++){
        int i=idx[j];float l=lo[j],u=hi[j];
        float v=l*ac*dc+(j<e?l*al*dl:0.f)+(j<b?u*au*du:0.f);
        if(v!=0.f)atomicAdd(grad+i,v);
        if(mode==1){
            float h=l*ac*C1+(j<e?l*al*L1:0.f)+(j<b?u*au*U1:0.f);
            if(h>0.f)atomicAdd(diag+i,h);
        }
    }
}

"""
METHODS=['middle','thin','cover','single','multi','center','shuffle','mean']
def micro(e):
    g=torch.linspace(.0001,1.,8192,device='cuda');x=[torch.empty_like(g) for _ in range(3)]
    e('lines',len(g),g,*x,len(g));l,b,u=x
    val=T([0.,.001,.02,.08,.15,.24,.36,.42,.75,.86])[:,None]
    vals=torch.cat([val.expand(10,len(g)),((1./255.)/g[None]+T([-.0000001,.0,.0000001])[:,None]).clamp(0.,.86)])
    v=vals*g[None]
    y=-torch.log1p(-torch.where(v>=1./255.,v,0.))
    d=float(torch.maximum((l*vals+b-y).amax(),(y-u*vals).amax()))
    assert d<1.e-6,d
    # A non-monotone ray with a real match in two disjoint runs.
    p=T([0,6,8,10],torch.int32);z=T([96.,100.,101.,94.,100.,106.,100.,100.,93.,110.])
    goal=T([100.,100.,100.]);v=T([.2,.76,.61,.2,.35,.15,.86,.65,.5,.4])
    ab=torch.zeros(3,2,device='cuda',dtype=torch.int32);aux=torch.empty_like(goal)
    e('pick',3,p,v,z,goal,ab,aux,2.5,3)
    assert int(ab[2,0])<0 and int(ab[1,0])==6 and int(ab[1,1])==8
    assert list(map(int,ab[0])) in ([1,3],[4,5])
    return dict(error=d,pick=arr(ab).tolist(),points=int(y.numel()))

def assemble(e,n,w,G,goal,on,scales,margin=2.5):
    bank=[];h,b=goal.shape[-2:]
    for i in range(3):
        for s in scales:
            x,info=incidence(e,w['K'][i],w['E'][i],h,b,G,s)
            assert info['changed']<.001*info['n'] and info['mean_c']<.0001
            sub=coords(h,b,s)[2]
            y=sub(torch.where(on[i],goal[i],0.)).flatten().contiguous();count=len(y)
            v=x['g'];l,bias,u=(torch.empty_like(v) for _ in range(3))
            e('lines',v.numel(),v,l,bias,u,v.numel())
            ab={}
            for code in ['z','center']:
                off=torch.empty((count,2),dtype=torch.int32,device='cuda')
                score=torch.empty_like(y)
                e('pick',count,x['ptr'],v,x[code],y,off,score,margin,count)
                ab[code]=off
            cover=torch.where(x['aa']>=.5,(-torch.log1p(-x['aa'].clamp_max(.99999))).clamp(.72,1.60),0.)
            q=dict(n=count,view=i,s=s,ptr=x['ptr'],ids=x['ids'],lo=l,offset=bias,hi=u,picks=ab,
                goal=y,coverage=cover,full=x['aa'],base=x['za'],margin=margin)
            bank.append(q)
            print('MATRIX',n,i,s,count,len(v),int((y>0).sum()),int((ab['z'][:,0]>=0).sum()),flush=True)
            del x,v
    return bank

def operator(e,q,code,a,g,h,lab,coverage,mode):
    m=q['n'];temp=a.new_empty((m,6)) if mode==2 else a[:1]
    e('solve',m,q['ptr'],q['ids'],q['picks'][code],q['lo'],q['offset'],q['hi'],
      a,q['goal'],q['coverage'],g,h,temp,float(lab),float(coverage),mode,m)
    return temp
def choice(k):
    if k=='cover':return (1,-3,3),'z',0.,2.
    if k=='single':return (1,),'z',8.,2.
    if k=='multi':return (1,-3,3),'z',8.,2.
    if k=='center':return (1,-3,3),'center',8.,2.
    raise ValueError(k)
def objective(e,qs,code,a,prior,lab,cov):
    x=(a-prior).square().sum()
    for q in qs:x=x+operator(e,q,code,a,a,a,lab,cov,2)[:,3].sum()
    return float(x/a.numel())
def project(e,n,bank,p0,k,steps,trace,settings=None):
    scales,code,lab,cov=settings or choice(k)
    qs=[q for q in bank if q['s'] in scales]
    assert len(qs)==len(scales)*3
    # Diagonal row-sum majorization. For a linear row c, cc^T <= diag(|c| ||c||_1).
    # Each squared hinge is continuously differentiable. No sorting during this solve.
    a=p0.clone();h=torch.ones_like(a);y=a.clone()
    ini=objective(e,qs,code,p0,p0,lab,cov);best=ini;pick=a.clone()
    for j in range(steps):
        g=(y-p0).contiguous()
        for q in qs:operator(e,q,code,y,g,h,lab,cov,1 if j==0 else 0)
        b=(y-g/h).clamp(0.,.86)
        if j==0:assert torch.isfinite(h).all() and h.min()>=1.
        y=b+(j/(j+3.))*(b-a);a=b
        if (j+1) in (1,4,16,32,steps):
            score=objective(e,qs,code,a,p0,lab,cov)
            assert np.isfinite(score)
            trace.append(dict(scan=n,arm=k,iteration=j+1,initial=ini,objective=score,avg=float(a.mean())))
            if score<=best:best=score;pick=a.clone()
    assert best<=ini+1.e-6
    return pick

def check_predictions(e,q,w,G,k,n):
    i,s=q['view'],q['s'];H,W,sub,ds=coords(*w['z'].shape[-2:],s)
    cam=calibration(lattice(w['K'][i],ds),w['E'][i],H,W)
    r=render(cam,*G);pick=lambda x:(x[s//2::s,s//2::s] if s>0 else x).reshape(-1)
    z=pick(r['depth'])*1000.;a=pick(r['alpha']);hit=a>=.5
    opacity=G[4].flatten().contiguous()
    buf=operator(e,q,'z',opacity,opacity,opacity,1.,1.,2)
    match=q['goal']>0;run=q['picks']['z'][:,0]>=0
    good=hit&(abs(z-q['goal'])<=q['margin']+.0002)
    cert=(buf[:,0]<math.log(2)-.0001)&(buf[:,1]>math.log(2)+.0001)&run
    protected=(buf[:,0]<=math.log(2)-.02)&(buf[:,1]>=math.log(2)+.02)&run
    cov=buf[:,2]>math.log(2)+.0001
    fail=cert&~good;miss=cov&~hit
    old=(q['full']>=.5)&(abs(q['base']-q['goal'])<=q['margin'])
    stat=dict(scan=n,arm=k,view=SOURCES[i],scale=s,n=len(z),on=int(match.sum()),possible=int(run.sum()),
      cert=int(cert.sum()),strong=int(protected.sum()),actual=int((good&match).sum()),error=int(fail.sum()),
      skip=int((good&match&~cert).sum()),before=int((old&match).sum()),new=int((good&~old&match).sum()),
      harm=int((~good&old&match).sum()),coverage=int(cov.sum()),invalid=int(miss.sum()),hit=int(hit.sum()),
      lost=int(((q['full']>=.5)&~hit).sum()),alpha=float(a.mean()),base_alpha=float(q['full'].mean()))
    return stat
def reconstruct(n,tag,k):
    d,u,h=receipt(n,tag)
    if u['type']!='prefix':
        from .r33_model import replay
        return replay(n,tag,k)
    assert u['base']==receipt(n,u['parent'])[2]
    w,b,G=payload(n,u['parent'],'middle');a=get(n,tag,k)
    r=(*G[:4],T(a['opacity']).reshape(-1,1))
    assert digest(r)==u['states'][k]['digest']
    return w,r,idmap(T(b['z']))

@torch.no_grad()
def fit(n,tag,keys,steps=48):
    precise();d=out(n,tag);files={};t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    base=source(n)[2];w,G,Y,m=data33(n);origin=receipt(n,base)[2]
    engine=Device(d,PROGRAM,('collect','pick','lines','solve'));test=micro(engine)
    print('MICRO',n,test,flush=True)
    bank=assemble(engine,n,w,G,Y,m,(1,-3,3))
    rows=[];cert=[];trace=[];rates=[];states={};weights={};baseA=G[4].reshape(-1);p0=baseA*0.+.24
    print('BANK',n,round(time.monotonic()-t,2),torch.cuda.max_memory_allocated(),flush=True)
    for k in keys:
        ti=time.monotonic()
        if k=='middle':a=baseA
        elif k=='thin':a=p0
        elif k in ('shuffle','mean'):
            ref=weights['multi'].view(3,-1)
            if k=='shuffle':
                s=torch.Generator(device='cuda').manual_seed(33038+n)
                a=torch.stack([x[torch.randperm(x.numel(),device=x.device,generator=s)] for x in ref]).flatten()
                assert torch.equal(ref.sort().values,a.view(3,-1).sort().values)
            else:a=ref.mean(1,keepdim=True).expand_as(ref).reshape(-1).contiguous()
        else:a=project(engine,n,bank,p0,k,steps,trace)
        torch.cuda.synchronize();solve_s=time.monotonic()-ti
        assert a.min()>=0. and a.max()<=.86 and torch.isfinite(a).all()
        weights[k]=a
        M=(*G[:4],a[:,None].contiguous())
        r,pack=replay33(w,M,idmap(m),n,k,False);rows+=r
        archive(d,files,k,**pack,opacity=arr(a))
        states[k]=dict(digest=digest(M),count=len(a))
        v=[check_predictions(engine,q,w,M,k,n) for q in bank]
        cert+=v;err=sum(x['error']+x['invalid'] for x in v)
        rates.append(dict(scan=n,arm=k,mean=float(a.mean()),std=float(a.std()),total=float(a.double().sum()),
            below01=int((a<.1).sum()),above08=int((a>.8).sum()),solve_s=solve_s,full_s=time.monotonic()-ti))
        for kind,u in [('source',rows),('checks',cert),('trace',trace),('rates',rates)]:
            if u:table(d/(kind+'.csv'),u)
        print('RUN',n,k,round(float(a.mean()),4),sum(x['cert'] for x in v),sum(x['actual'] for x in v),err,round(solve_s,2),flush=True)
        if err:raise RuntimeError(('certificate mismatch',n,k,err))
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    finish(n,tag,d,files,__file__,type='prefix',parent=base,base=origin,geometry=receipt(n,source(n)[1])[2],
           arms=keys,states=states,ptx=engine.sha,tests=test,steps=steps,seconds=time.monotonic()-t,
           peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--arms',nargs='+',choices=METHODS,default=METHODS)
    p.add_argument('--out',required=True);a=p.parse_args()
    for n in a.scan:fit(n,a.out,a.arms)