"""19B. Compare candidate additions with the union of nearer parent projections.
All input geometry is constant. No held cameras/scans or measured depths.
"""
from .r19_phase import *
import ctypes as ct,subprocess
CPP=r'''// Incremental visibility test with conservative (tangent / secant) axial-depth bounds.
// Polygons live in screen space. Inverse camera depth is affine there.
#include <vector>
#include <cmath>
#include <array>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <limits>
using namespace std;
struct V {double x,y;};
struct L {
 double a,b,c;
 inline double at(V p) const{return a*p.x+b*p.y+c;}
};
inline L left(V p,V q){return {p.y-q.y,q.x-p.x,p.x*q.y-p.y*q.x};}
struct Poly {
 int n=0; V p[32];
 inline void add(V a){if(n>=32)throw 1;p[n++]=a;}
 double area() const{
   if(n<3)return 0;
   double s=0;V o=p[0];
   for(int i=2;i<n;++i)s+=(p[i-1].x-o.x)*(p[i].y-o.y)-(p[i-1].y-o.y)*(p[i].x-o.x);
   return 0.5*abs(s);
 }
};
inline Poly half(const Poly& p,const L& l,bool in=true){
 Poly o;if(p.n<3)return o;
 V u=p.p[p.n-1];double a=l.at(u);
 for(int i=0;i<p.n;++i){
   V v=p.p[i];double b=l.at(v);
   if((a<0 && b>0)||(a>0 && b<0)){
     double t=a/(a-b);o.add({u.x+t*(v.x-u.x),u.y+t*(v.y-u.y)});
   }
   if(in?b>=0:b<=0)o.add(v);
   u=v;a=b;
 }
 return o;
}
struct Range{
 double a,b;
 Range(const L& l,const Poly& p):a(1e100),b(-1e100){
    for(int i=0;i<p.n;++i){double d=l.at(p.p[i]);a=min(a,d);b=max(b,d);}
 }
};
struct Face{
 V u[3]; L q; double x0,x1,y0,y1,p0,p1;
 int l,r,t,b;
 bool build(const double *a,int W,int H,int step){
   for(int j=0;j<3;++j)u[j]={a[j*3],a[j*3+1]};
   x0=max(-.5,min({u[0].x,u[1].x,u[2].x}));x1=min(W-.5,max({u[0].x,u[1].x,u[2].x}));
   y0=max(-.5,min({u[0].y,u[1].y,u[2].y}));y1=min(H-.5,max({u[0].y,u[1].y,u[2].y}));
   l=int((x0+.5)/step);r=min((W-1)/step,int((x1+.5)/step));
   t=int((y0+.5)/step);b=min((H-1)/step,int((y1+.5)/step));
   if(x1<=x0||y1<=y0)return false;
   double dx=u[1].x-u[0].x,dy=u[1].y-u[0].y,sx=u[2].x-u[0].x,sy=u[2].y-u[0].y;
   double det=dx*sy-dy*sx;
   if(abs(det)<1e-12)return false;
   double dv=a[5]-a[2],sv=a[8]-a[2];
   q.a=(dv*sy-sv*dy)/det;q.b=(dx*sv-sx*dv)/det;
   q.c=a[2]-q.a*u[0].x-q.b*u[0].y;
   if(det<0)swap(u[1],u[2]);
   p0=min({a[2],a[5],a[8]});p1=max({a[2],a[5],a[8]});
   return true;
 }
 Poly visible(int W,int H)const{
   Poly p;for(auto v:u)p.add(v);
   p=half(p,{1,0,.5});p=half(p,{-1,0,W-.5});
   p=half(p,{0,1,.5});p=half(p,{0,-1,H-.5});
   return p;
 }
};
struct Residue{
 vector<Poly> cur,nxt;
 void init(const Poly& p){cur.clear();cur.push_back(p);}
 // Remove the convex intersection of up to 4 positive halfplanes.
 void subtract(const L *edge,int n){
   nxt.clear();
   for(const Poly& q:cur){
     Poly tmp=q;size_t mark=nxt.size();
     for(int i=0;i<n;++i){
        Range h(edge[i],tmp);
        if(h.a>=0.)continue;
        if(h.b<=0.){tmp.n=0;break;}
        Poly part=half(tmp,edge[i],false);
        if(part.area()>1e-16)nxt.push_back(part);
        tmp=half(tmp,edge[i],true);
        if(tmp.n<3)break;
     }
     if(tmp.area()<=1e-16){nxt.resize(mark);nxt.push_back(q);}
     if(nxt.size()>768)throw 2;
   }
   swap(cur,nxt);
 }
 double area()const{double z=0.;for(auto& p:cur)z+=p.area();return z;}
};
inline L safe(const Face& f,const Face& g,double t,bool tangent){
 // h_t(p)=p/(1+t*p). The tangent lies above h_t for t>=0.
 double mid=(f.p0+f.p1)*.5;
 double a=tangent?mid:f.p0,b=tangent?mid:f.p1;
 double m=1./((1.+t*a)*(1.+t*b)),inter=t*a*b*m;
 return {g.q.a-m*f.q.a,g.q.b-m*f.q.b,g.q.c-m*f.q.c-inter};
}
extern "C" int integrate(int W,int H,int step,int threads,int ng,const double *bg,int nf,const double *front,double *out){
 const int cols=(W+step-1)/step;int skipped=0;
 vector<vector<int>> cells(cols*((H+step-1)/step));
 vector<Face> parent(ng);
 for(int i=0;i<ng;i++){
   auto& g=parent[i];
   if(!g.build(bg+9L*i,W,H,step)){++skipped;continue;}
   for(int v=g.t;v<=g.b;++v)for(int u=g.l;u<=g.r;++u)cells[v*cols+u].push_back(i);
 }
 #pragma omp parallel num_threads(threads)
 {
   vector<int> used(ng,-1);Residue regions[5];
   #pragma omp for schedule(dynamic,128)
   for(int j=0;j<nf;j++){
     double *o=out+10L*j;
     try{
       Face f;
       if(!f.build(front+9L*j,W,H,step)){
         if(f.x1>f.x0&&f.y1>f.y0)o[7]=3;
         continue;
       }
       Poly target=f.visible(W,H);double A=target.area();o[0]=A;
       if(A<=1e-14){if(A>0)o[7]=3;continue;}
       if(f.p1*.005>=1.)throw 4;
       for(auto& r:regions)r.init(target);
       int overlap=0,peak=1;double naive=0.;
       for(int v=f.t;v<=f.b;++v)for(int u=f.l;u<=f.r;++u)for(int i:cells[v*cols+u]){
         if(used[i]==j)continue;used[i]=j;
         const auto& g=parent[i];
         if(g.x1<=f.x0||f.x1<=g.x0||g.y1<=f.y0||f.y1<=g.y0)continue;
         L edge[4]={left(g.u[0],g.u[1]),left(g.u[1],g.u[2]),left(g.u[2],g.u[0]),{}};
         Poly inside=target;
         for(int k=0;k<3&&inside.n>=3;++k)inside=half(inside,edge[k]);
         if(inside.area()<=1e-15)continue;
         ++overlap;
         // channels: all parents, secant at 5 mm, tangent at 5 mm, no margin, 5 mm behind.
         L planes[4]={safe(f,g,.005,false),safe(f,g,.005,true),safe(f,g,0.,true),safe(f,g,-.005,false)};
         Range a(planes[1],inside);
         if(a.a<0)naive+=half(inside,planes[1],false).area();
         for(int k=0;k<5;++k){
            if(regions[k].cur.empty())continue;
            int count=3;
            if(k){
              edge[3]=planes[k-1];Range val(edge[3],inside);
              if(val.b<0.)continue;
              if(val.a<0.)count=4;
            }
            regions[k].subtract(edge,count);
            peak=max(peak,int(regions[k].cur.size()));
         }
       }
       o[1]=regions[0].area();
       for(int k=1;k<5;k++)o[1+k]=regions[k].area()-o[1];
       o[6]=overlap;o[8]=peak;o[9]=naive;
       double eps=1e-8*max(1.,A);
       for(int k=1;k<6;k++){
          if(!isfinite(o[k])||o[k]<-eps||o[k]>A+eps)throw 5;
          o[k]=min(A,max(o[k],0.));
       }
       for(int k=3;k<=5;k++)if(o[k]+eps<o[k-1])throw 6;
       if(o[5]+o[1]>A+eps || o[9]+eps<o[3])throw 7;
     }catch(int code){o[7]=code;}
   }
 }
 return skipped;
}'''
COLUMNS='screen gap low5 high5 positive near count error fragments sum_pair'.split()
def engine(d):
    a=d/'projective.cpp';b=d/'projective.so'
    a.write_text(CPP,encoding='utf-8')
    with (d/'compile.log').open('w') as f:
        cmd=['g++','-std=c++17','-O3','-fPIC','-shared','-fopenmp','-Wno-unused-parameter',str(a),'-o',str(b)]
        print(cmd,file=f,flush=True)
        subprocess.run(cmd,cwd=d,stdout=f,stderr=f,check=True)
    e=ct.CDLL(str(b)).integrate;arr=np.ctypeslib.ndpointer(dtype='f8',flags='C_CONTIGUOUS')
    e.argtypes=[ct.c_int]*5+[arr,ct.c_int,arr,arr];e.restype=ct.c_int
    def run(orig,new,W,H,step,threads=2):
        orig=np.ascontiguousarray(orig,dtype='f8');new=np.ascontiguousarray(new,dtype='f8')
        for q in [orig,new]:
            assert q.ndim==3 and q.shape[1:]==(3,3)
            assert np.isfinite(q).all() and (q[:,:,2]>0).all()
        z=np.zeros((len(new),len(COLUMNS)),'f8')
        skip=e(W,H,step,threads,len(orig),orig,len(new),new,z)
        assert skip>=0
        return z,skip
    return run
def tests(fn):
    xy=np.array([[1.,1.],[3.,1.],[1.,3.]])
    def at(uv,z):return np.column_stack((uv,np.broadcast_to(1./np.array(z),len(uv))))
    full=at(xy,1.);close=at(xy,.97);far=at(xy,1.03)
    small=at(1.+(xy-1.)*.5,.97);cut=at(1.+(xy-1.)*.5,1.03)
    slope=np.column_stack((xy,1./1.005+(xy[:,0]-2.)*.02))
    tiny=at(xy*.1,1.03);c0=at(xy*.1,1.)
    edge=at(xy-1.5,1.)
    outside=at(xy+9.,.9)
    cases=[([far],full,2.,0.,2.),([close,far],full,2.,0.,0.),([far,close],full,2.,0.,0.),
        ([far,small],full,2.,0.,1.5),([cut],full,2.,1.5,.5),([small],full,2.,1.5,0.),
        ([outside],full,2.,2.,0.),([slope],full,2.,0.,1.5),([far[::-1],small[::-1]],full[::-1],2.,0.,1.5),
        ([tiny],c0,.02,0.,.02),([close],outside,0.,0.,0.),([edge],edge,2.,0.,0.)]
    for j,(b,t,u,g,r) in enumerate(cases):
        a=fn(np.array(b),np.array([t]),8,8,2,1)[0][0]
        assert a[7]==0 and np.max(np.abs(a[:4]-[u,g,r,r]))<1.e-8,(j,a,u,g,r)
    # Independent direct comparison in ray space across varying depths and cyclic orientations.
    rng=np.random.default_rng(1901)
    v=rng.random((120000,2));v[v.sum(1)>1]=1.-v[v.sum(1)>1]
    w=to(np.column_stack((1.-v.sum(1),v)));worst=0.;span=0.
    for i in range(32):
        p=rng.uniform(.75,1.55,3);q=p/(1.+.005*p)+rng.normal(0.,.016,3)
        a=fn(np.column_stack((xy,q))[None],np.column_stack((xy,p))[None],8,8,3,1)[0][0]
        exact=float(((1./(w@to(q)) - 1./(w@to(p)))>.005).double().mean())*2.
        assert not a[7] and a[2]<=a[3]+1.e-8
        worst=max(worst,exact-a[3],a[2]-exact);span=max(span,a[3]-a[2])
    assert worst<.014,worst
    return dict(analytic=len(cases),random=32,samples=len(w),outside=worst,width=span)
def project(cam,x,f):
    # Invert the actual non-unit ray mapping, keeping Float32 mesh storage as in Open3D.
    E=to(cam['w2c']).double();K=to(cam['K']).double()
    center=(-E[:3,:3].T@E[:3,3]).float().double()
    a=(to(x).float().double()-center)@torch.linalg.inv(E[:3,:3])@K.T
    assert a[:,2].min()>.01
    q=torch.cat((a[:,:2]/a[:,2:],1./a[:,2:]),1)
    return q[to(f).long()].cpu().numpy()
def summary(n,label,g,i,values,v):
    val=to(values);out=[]
    for k in KEYS:
        u=to(v[k]);w=val[u];a=to(v['area'])[u]
        ok=w[:,7]==0;miss=w[:,1]>1.e-7
        conflict=w[:,3]>1.e-7
        out.append(dict(scan=n,parent=label,arm=k,scale=g,cam=i,faces=len(w),bad=int((~ok).sum()),
            proj=float(w[ok,0].sum()),gap=float(w[ok,1].sum()),lower=float(w[ok,2].sum()),upper=float(w[ok,3].sum()),
            over0=float(w[ok,4].sum()),near=float(w[ok,5].sum()),naive=float(w[ok,9].sum()),
            risk_faces=int((ok&conflict).sum()),risk_area=float(a[ok&conflict].sum()),
            mixed=int((ok&conflict&miss).sum()),both=float(w[ok&conflict,1].sum()),
            false_pair=int((ok&~conflict&(w[:,9]>1.e-7)).sum()),span=float((w[ok,3]-w[ok,2]).max())))
    return out
@torch.no_grad()
def run(n,src,out,labels,scales):
    torch.set_num_threads(2);t=time.monotonic();d=folder('R19')/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    fn=engine(d);test=tests(fn)
    print('TESTS',n,test,flush=True)
    v,tag,h,_=read19(n,src)
    files={};rows=[];audit=[]
    for k in labels:
        X,F=original(tag['parents'][k])
        print('MESH',n,k,len(X),len(F),len(v['F']),round(time.monotonic()-t,1),flush=True)
        for g in scales:
            W,H,step=(684,512,2) if g=='work' else (1600,1200,4)
            for i,cam in enumerate(cameras(n,g)):
                t0=time.monotonic();a=project(cam,X,F);b=project(cam,v['X'],v['F'])
                values,skipped=fn(a,b,W,H,step)
                elapsed=time.monotonic()-t0
                if i==0:
                    ids=np.arange(0,len(b),293)
                    other=fn(a,b[ids][:,::-1],W,H,step+2,1)[0]
                    gap=abs(values[ids,:6]-other[:,:6]).max(1)
                    irreg=(values[ids,7]!=0)|(other[:,7]!=0)
                    unstable=int((~irreg&(gap>1.e-6)).sum())
                    audit.append(dict(scan=n,parent=k,scale=g,tests=len(gap),invalid=int(irreg.sum()),
                              unstable=unstable,delta=float(gap[~irreg].max()),skipped=skipped))
                    table(d/'validation.csv',audit)
                del a,b
                assert np.isfinite(values).all()
                rows.extend(summary(n,k,g,i,values,v));table(d/'coverage.csv',rows)
                save19(d,f'{k}_{g}_{i}.npz',files,values=values)
                print('CLIP',n,k,g,i,int((values[:,7]>0).sum()),round(float(values[:,3].sum()),4),
                      round(elapsed,1),round(time.monotonic()-t,1),flush=True)
    for a in ['projective.cpp','compile.log','validation.csv','coverage.csv']:files[a]=io.sha(d/a)
    io.put(d/'sealed.json',dict(scan=n,source=h,columns=COLUMNS,parents=labels,scales=scales,
       tests=test,files=files,code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19B');p.add_argument('--source',default='19A')
    p.add_argument('--parents',nargs='+',choices=PARENTS,default=PARENTS);p.add_argument('--scales',nargs='+',choices=SCALES,default=SCALES)
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out,a.parents,a.scales)
