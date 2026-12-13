"""19D1. Remove the union of input-view premature regions in intrinsic triangle coordinates.
Input-only. Output includes the original face of each new triangle for lineage and filtering.
"""
from .r19_select import *
from .r19_project import CPP,project
import ctypes as ct,subprocess
SOURCE=CPP.split('extern "C" int integrate')[0]+r'''
struct Work {
 int code=0;
 vector<Poly> poly;
 Work(){
   Poly q;q.add({0,0});q.add({1,0});q.add({0,1});
   poly.push_back(q);
 }
};
struct Job {int n;double buffer;Work *items;};
extern "C" Job *open_job(int n,double pad){
 return new Job{n,pad,new Work[n]};
}
extern "C" void drop_job(Job* h){delete[] h->items;delete h;}
inline V pull(const double* f,V y){
 double a=f[3]-f[0],b=f[4]-f[1],c=f[6]-f[0],d=f[7]-f[1];
 double den=a*d-b*c;
 double u=((y.x-f[0])*d-(y.y-f[1])*c)/den;
 double v=((y.y-f[1])*a-(y.x-f[0])*b)/den;
 double pi=(1.-u-v)*f[2]+u*f[5]+v*f[8];
 double U=u*f[5]/pi,V0=v*f[8]/pi;
 if(!isfinite(U)||!isfinite(V0)||U<-1e-6||V0<-1e-6||U+V0>1.+1e-6)throw 11;
 return {U,V0};
}
inline void remove_mask(Residue& current,const Poly& rem,const double* f,double pad){
 Poly cut;
 for(int j=0;j<rem.n;++j)cut.add(pull(f,rem.p[j]));
 if(cut.area()<=1.e-14)return;
 V mean{0.,0.};
 for(int j=0;j<cut.n;++j){mean.x+=cut.p[j].x/cut.n;mean.y+=cut.p[j].y/cut.n;}
 L sides[32];int m=0;
 for(int j=0;j<cut.n;++j){
   auto a=cut.p[j],b=cut.p[(j+1)%cut.n];auto l=left(a,b);
   double length=hypot(l.a,l.b);
   if(length<1.e-12)continue;
   if(l.at(mean)<0)l=left(b,a);
   l.c+=pad*length;sides[m++]=l;
 }
 if(m>=3)current.subtract(sides,m);
 if(current.cur.size()>192)throw 12;
}
extern "C" void reduce_job(Job *h,int W,int H,int step,int nt,int ng,const double *bg,const double *front,const int *doit){
 int cols=(W+step-1)/step;
 vector<vector<int>> cells(cols*((H+step-1)/step));
 vector<Face> parent(ng);
 for(int i=0;i<ng;++i){
   auto& g=parent[i];if(!g.build(bg+9L*i,W,H,step))continue;
   for(int v=g.t;v<=g.b;++v)for(int u=g.l;u<=g.r;++u)cells[v*cols+u].push_back(i);
 }
 #pragma omp parallel num_threads(nt)
 {
   vector<int> ids,seen(ng,-1);Residue unsafe,current;
   #pragma omp for schedule(dynamic,128)
   for(int j=0;j<h->n;j++){
     Work& item=h->items[j];
     if(!doit[j]||item.code||item.poly.empty())continue;
     const double *source=front+9L*j;
     try{
       Face f;
       if(!f.build(source,W,H,step))throw 3;
       Poly target=f.visible(W,H);
       if(target.area()<=1.e-14)throw 4;
       unsafe.init(target);ids.clear();
       for(int v=f.t;v<=f.b;++v)for(int u=f.l;u<=f.r;++u)for(int i:cells[v*cols+u]){
         if(seen[i]==j||unsafe.cur.empty())continue;seen[i]=j;
         const auto& g=parent[i];
         if(g.x1<=f.x0||f.x1<=g.x0||g.y1<=f.y0||f.y1<=g.y0)continue;
         L edge[4]={left(g.u[0],g.u[1]),left(g.u[1],g.u[2]),left(g.u[2],g.u[0]),safe(f,g,.005,true)};
         Poly inside=target;
         for(int k=0;k<3&&inside.n>=3;++k)inside=half(inside,edge[k]);
         if(inside.area()<=1.e-15)continue;
         Range val(edge[3],inside);
         if(val.a<0.)ids.push_back(i);
         if(val.b>=0.)unsafe.subtract(edge,val.a<0.?4:3);
       }
       if(unsafe.cur.empty()||ids.empty())continue;
       current.cur.clear();current.cur.swap(item.poly);
       double initial=current.area();
       for(int i:ids){
         const auto& g=parent[i];
         L edge[3]={left(g.u[0],g.u[1]),left(g.u[1],g.u[2]),left(g.u[2],g.u[0])};
         for(const auto& p:unsafe.cur){
           Poly cut=p;
           for(int k=0;k<3&&cut.n>=3;++k)cut=half(cut,edge[k]);
           if(cut.area()<=1.e-14)continue;
           remove_mask(current,cut,source,h->buffer);
           if(current.cur.empty())break;
         }
         if(current.cur.empty())break;
       }
       if(current.area()>initial+1.e-8)throw 13;
       current.cur.swap(item.poly);
     }catch(int code){item.code=code;item.poly.clear();}
   }
 }
}
static inline double size2(V a,V b,V c){return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);}
extern "C" long long size_job(const Job *h,double* stats){
 long long total=0;
 for(int i=0;i<h->n;i++){
    const auto& item=h->items[i];double a=0.;int n=0;
    for(auto& p:item.poly){
      a+=p.area();
      for(int j=1;j+1<p.n;++j)if(abs(size2(p.p[0],p.p[j],p.p[j+1]))>1.e-9)++n;
    }
    double* x=stats+4L*i;x[0]=item.code;x[1]=item.poly.size();x[2]=2.*a;x[3]=n;total+=n;
 }
 return total;
}
extern "C" long long dump_job(const Job *h,int* face,double* bary){
 long long m=0;
 for(int i=0;i<h->n;++i)for(auto& p:h->items[i].poly){
    for(int j=1;j+1<p.n;++j){
      V a=p.p[0],b=p.p[j],c=p.p[j+1];
      double v=size2(a,b,c);
      if(abs(v)<=1.e-9)continue;
      if(v<0)swap(b,c);
      face[m]=i;double *f=bary+6*m;
      f[0]=a.x;f[1]=a.y;f[2]=b.x;f[3]=b.y;f[4]=c.x;f[5]=c.y;++m;
    }
 }
 return m;
}'''
MODES=dict(trim=0.,buffer=.01)
ROOTS=['allthree','combined','quad']
def compile_cut(d):
    a=d/'cut.cpp';b=d/'cut.so';a.write_text(SOURCE,encoding='utf8')
    with (d/'compile.log').open('w') as f:
        cmd=['g++','-std=c++17','-O3','-fPIC','-shared','-fopenmp',str(a),'-o',str(b)]
        print(cmd,file=f,flush=True);subprocess.run(cmd,cwd=d,stdout=f,stderr=f,check=True)
    lib=ct.CDLL(str(b))
    ptr=ct.c_void_p;ci=ct.c_int
    arr=np.ctypeslib.ndpointer(dtype='f8',flags='C_CONTIGUOUS')
    ids=np.ctypeslib.ndpointer(dtype='i4',flags='C_CONTIGUOUS')
    for name,result,arguments in [('open_job',ptr,[ci,ct.c_double]),('drop_job',None,[ptr]),
       ('reduce_job',None,[ptr]+[ci]*5+[arr,arr,ids]),('size_job',ct.c_longlong,[ptr,arr]),('dump_job',ct.c_longlong,[ptr,ids,arr])]:
        func=getattr(lib,name);func.restype=result;func.argtypes=arguments
    return lib
class Cutter:
    def __init__(self,lib,n,pad):
        self.lib=lib;self.n=n;self.job=lib.open_job(n,pad)
    def apply(self,w,h,step,parent,items,flag):
        a=np.ascontiguousarray(parent,dtype='f8');b=np.ascontiguousarray(items,dtype='f8');m=np.ascontiguousarray(flag,dtype='i4')
        assert a.shape[1:]==(3,3) and b.shape==(self.n,3,3) and m.shape==(self.n,)
        assert np.isfinite(a).all() and np.isfinite(b).all() and a[:,:,2].min()>0 and b[:,:,2].min()>0
        self.lib.reduce_job(self.job,w,h,step,2,len(a),a,b,m)
    def inspect(self):
        a=np.empty((self.n,4),dtype='f8')
        count=self.lib.size_job(self.job,a)
        assert 0<=count<50000000 and np.isfinite(a).all() and np.all(a[:,2]<=1.0000001)
        assert count==int(a[:,3].sum())
        return count,a
    def result(self):
        n,stats=self.inspect()
        face=np.empty(n,'i4');coords=np.empty((n,3,2),'f8')
        assert self.lib.dump_job(self.job,face,coords)==n
        assert ((face>=0)&(face<self.n)).all()
        assert (coords>=-1.e-8).all() and (coords.sum(-1)<=1.00000001).all()
        a,b=(coords[:,1:]-coords[:,:1]).transpose(1,0,2)
        frac=a[:,0]*b[:,1]-a[:,1]*b[:,0];assert (frac>0).all()
        dif=np.bincount(face,weights=frac,minlength=self.n)-stats[:,2]
        assert abs(dif).max()<1.e-6,(len(face),abs(dif).max())
        return face,coords,frac,stats
    def end(self):
        if self.job:self.lib.drop_job(self.job);self.job=None
def tests(lib):
    x=np.array([[0.,0.],[2.,0.],[0.,2.]])
    def at(x,p=1.):return np.column_stack((x,np.broadcast_to(p,3)))
    orig=at(x);sloped=at(x,[1.,2.,.5]);big=at(x,.2);near=at(x,4.);p=at(x*.5,.2)
    other=at(np.array([[1.,0],[2.,0.],[1.,1.]]),.2)
    off=at(x+2.,.2)
    def go(item,series,pad=0.):
        j=Cutter(lib,1,pad)
        try:
            for g in series:j.apply(5,5,2,np.stack(g),item[None],np.ones(1,bool))
            ids,co,frac,a=j.result()
            assert a[0,0]==0
            return frac.sum()
        finally:j.end()
    checks=[(orig,[[p]],.75),(orig,[[p],[other]],.5),(orig,[[other],[p]],.5),
        (orig,[[p],[p]],.75),(orig,[[near,big]],1.),(orig,[[big,near]],1.),(orig,[[big]],0.),
        (orig,[[off]],1.),(sloped,[[p]],7./9),(sloped[::-1],[[p]],7./9),
        (orig,[[p,other,near]],1.),(orig,[[p],[other],[near]],.5)]
    worst=0.
    for i,(item,s,v) in enumerate(checks):
        value=go(item,s);assert abs(value-v)<1.e-9,(i,value,v)
        worst=max(worst,abs(value-v))
    z=go(sloped,[[p]],.01);assert .5<z<7./9
    return dict(exact=len(checks),error=float(worst),padded=float(z))
def wire(v,idx,raw,coords,frac):
    ids=idx[raw];tri=to(v['X'])[to(v['F'][ids]).long()].double()
    uv=to(coords);xyz=tri[:,:1]+uv@(tri[:,1:]-tri[:,:1])
    area=torch.linalg.norm(torch.linalg.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),dim=1)*.5e6
    error=float((area-to(v['area'][ids])*to(frac)).abs().max())
    assert error<1.e-7,error
    return ids,xyz.cpu().numpy(),error
def setup(n,src,b,par):
    v,allm,a,h=masks19(n,src);m=allm[par]
    u=np.logical_or.reduce([m[k+'_raw'] for k in ROOTS])
    keep=np.logical_or.reduce([m[k+'_meet'] for k in ROOTS])
    assert all(np.array_equal(u&m[k+'_raw']&keep,m[k+'_meet']) for k in ROOTS)
    d=folder('R19')/b/f'scan{n}';info=io.read(d/'sealed.json')
    assert io.sha(d/'sealed.json')==a['source'] and info['source']==a['inputs']
    Q=[];poses=[]
    for scale in SCALES:
        for i,cam in enumerate(cameras(n,scale)):
            f=f'{par}_{scale}_{i}.npz'
            with np.load(io.verified(d/f,info['files'][f])) as q:
                z=q['values'];Q.append(z[:,[1,3,7]])
            poses.append((scale,i,cam))
    Q=np.stack(Q);conflict=Q[:,:,1]>1.e-10
    valid=(Q[:,:,2]==0.).all(0)&conflict.any(0)
    affected=u&~keep
    items=np.flatnonzero(affected&valid)
    return v,m,a,h,items,keep,(Q[:,items,0]>CUT).any(0),conflict[:,items],poses,int((affected&~valid).sum())
@torch.no_grad()
def run(n,src,b,out,par):
    torch.set_num_threads(2);t=time.monotonic();d=folder('R19')/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    lib=compile_cut(d);test=tests(lib);print('TEST',n,test,flush=True)
    v,m,a,h,idx,keep,gap,flags,poses,unknown=setup(n,src,b,par)
    files={};report=[];audit=[];save19(d,'base.npz',files,index=idx,keep=keep,gap=gap)
    print('PREP',n,len(idx),int(keep.sum()),unknown,round(time.monotonic()-t,1),flush=True)
    jobs={k:Cutter(lib,len(idx),margin) for k,margin in MODES.items()}
    X,F=original(a['parents'][par]);prev={k:np.ones(len(idx)) for k in jobs}
    for i,(group,camid,cam) in enumerate(poses):
        w,h0,step=(684,512,2) if group=='work' else (1600,1200,4)
        top=project(cam,X,F);layer=project(cam,v['X'],v['F'][idx])
        for label,job in jobs.items():
            job.apply(w,h0,step,top,layer,flags[i])
            count,s=job.inspect()
            assert np.all(s[:,2]<=prev[label]+1.e-7)
            prev[label]=s[:,2]
            audit.append(dict(scan=n,mode=label,group=group,cam=camid,changed=int(flags[i].sum()),pieces=count,
                errors=int((s[:,0]>0).sum()),open=int((s[:,2]>0).sum()),area=float(s[:,2]@v['area'][idx])))
            table(d/'trace.csv',audit)
            print('APPLY',n,group,camid,label,count,audit[-1]['errors'],round(audit[-1]['area'],1),round(time.monotonic()-t,1),flush=True)
        del top,layer
    for label,job in jobs.items():
        raw,uv,frac,s=job.result();job.end()
        original_id,xyz,err=wire(v,idx,raw,uv,frac)
        save19(d,label+'.npz',files,source=original_id,vertices=xyz,frac=frac,stats=s)
        for k in ROOTS:
            seed=m[k+'_raw'];X0=v['area'];sel=seed[original_id];used=seed[idx];piece=X0[original_id]*frac
            report.append(dict(scan=n,mode=label,root=k,initial=int(seed.sum()),direct=int((keep&seed).sum()),
                active=int(used.sum()),abstain=int((used&(s[:,0]>0)).sum()),pieces=int(sel.sum()),whole=float(X0[seed].sum()),
                pre=float(X0[keep&seed].sum()),added=float(piece[sel].sum()),mixed=float(piece[sel&gap[raw]].sum()),
                partial=int((used&(s[:,2]>.0001)&(s[:,2]<.9999)).sum()),tiny=int((sel&(piece<.0001)).sum()),
                errors=err,larger=int((used&(prev['buffer']>prev['trim']+1.e-7)).sum())))
        table(d/'cut.csv',report)
        print('CUT',n,label,len(raw),err,round(time.monotonic()-t,1),flush=True)
    for f in ['cut.cpp','compile.log','trace.csv','cut.csv']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,inputs=h,source=src,parent=par,unresolved=unknown,files=files,tests=test,settings=MODES,
           code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(report),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19D1');p.add_argument('--source',default='19C1')
    p.add_argument('--b',default='19B');p.add_argument('--parent',choices=PARENTS,default='flat')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.source,a.b,a.out,a.parent)
