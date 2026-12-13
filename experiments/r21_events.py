"""21C1. Input-only width at first exposure or competition, with event histograms."""
from .r21_ribbon import *
from .r18_exact import camera_specs,tri,o
from .r19_phase import grid
FIELDS=['all','empty','near','pre5','pre20','behind','advance']
LEVELS=[.25,.5,1.,1.5,2.,3.,4.]
GROUPS=['work','native','shift','path','plus','minus']
class Stats:
    def __init__(self,n):
        self.first=torch.full((len(FIELDS),n),5.,dtype=torch.float32,device='cuda')
        self.last=torch.full_like(self.first,-1.)
        self.count=torch.zeros((len(FIELDS),n,len(LEVELS)),dtype=torch.int32,device='cuda')
        self.levels=to(np.array(LEVELS,dtype='f4'))
    def push(self,e,w,g):
        known=g.isfinite()
        # g is parent minus strip depth. Positive when the strip advances the front.
        state=[torch.ones_like(known),~known,g.abs()<=5.,known&(g>5.),known&(g>20.),g< -5.,known&(g>.25)]
        ids=e*len(LEVELS)+torch.bucketize(w,self.levels)
        for j,m in enumerate(state):
            k=e[m];t=w[m]
            self.first[j].scatter_reduce_(0,k,t,reduce='amin')
            self.last[j].scatter_reduce_(0,k,t,reduce='amax')
            self.count[j].view(-1).scatter_add_(0,ids[m],torch.ones_like(k,dtype=torch.int32))
    def check(self):
        a=self.count
        assert torch.equal(a[0],a[1]+a[2]+a[3]+a[5])
        assert bool(((a[4]<=a[3])&(a[3]<=a[6])).all())
        assert torch.equal(a.sum(2)==0,self.first==5.)
        assert torch.equal(self.last==-1.,self.first==5.)
    def save(self,d,f):
        self.check()
        io.npz_atomic(d/f,first=self.first.cpu().numpy(),last=self.last.cpu().numpy(),count=self.count.cpu().numpy())
        return io.sha(d/f)
def synthetic():
    v=Stats(3)
    v.push(to(np.array([0,1,0,1,1,2])),to(np.array([.5,2.,1.,3.,2.,4.],'f4')),to(np.array([np.inf,8.,.3,-7.,21.,0.])))
    v.check()
    assert v.first[4,1]==2 and v.first[1,0]==.5 and v.count[4,1,4]==1 and v.last[5,1]==3 and v.first[3,0]==5
def process(V,S,R,P):
    u=S.list_intersections(o.core.Tensor(np.ascontiguousarray(R,'f4')),nthreads=2)
    i=to(u['ray_ids'].numpy().astype('i8'));h=to(u['primitive_ids'].numpy().astype('i8'))
    z=to(u['t_hit'].numpy()).double()*1000.;uv=to(u['primitive_uvs'].numpy()).float()
    w=(4.*torch.where(h%2==0,uv[:,0],uv.sum(1))).clamp(0.,4.)
    assert z.isfinite().all() and (z>0.).all() and w.isfinite().all()
    g=P[i]-z;V.push(h//2,w,g)
    first=torch.full_like(P,torch.inf);first.scatter_reduce_(0,i,z,reduce='amin')
    ref=to(cast(S,R[::307]));q=first[::307];ok=q.isfinite()&ref.isfinite()
    delta=int((q.isfinite()!=ref.isfinite()).sum()+((q[ok]-ref[ok]).abs()>.1).sum())
    return [len(R),int(P.isfinite().sum()),len(i),int(((first+5<P)&P.isfinite()).sum()),int(((first+20<P)&P.isfinite()).sum()),
          int((first.isfinite()&~P.isfinite()).sum()),len(q),delta]
@torch.no_grad()
def run(n,out):
    torch.set_num_threads(2);synthetic();t=time.monotonic();d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    (X,F),p,tag,h=load21(n);parent=tri(tag['bank'])[1];N=len(p['face'])
    scenes={k:geometry(*strips(X,p,k,4.)) for k in KINDS}
    hpose=io.sha(folder('R17')/'17B1'/d.name/'sealed.json');specs=camera_specs(n)
    rows=[];reports=[];files={}
    for group in GROUPS:
        cameras1=[(v,c) for g,v,c,_ in specs if g==('native' if group=='shift' else group)]
        scale='native' if group in ('native','shift') else 'work'
        assert len(cameras1)==(3 if group in GROUPS[:3] else 10)
        q=grid(scale,*( (.5,.5) if group=='shift' else (0.,0.) ))
        batches={k:Stats(N) for k in KINDS}
        for j,(name,cam) in enumerate(cameras1):
            counts={k:np.zeros(8,'i8') for k in KINDS}
            for a in range(0,len(q),110000):
                R=io.raw_rays(cam,q[a:a+110000]);P=to(cast(parent,R))
                for k,S in scenes.items():counts[k]+=process(batches[k],S,R,P)
            for k,z in counts.items():
                rows.append(dict(scan=n,group=group,cam=name,arm=k,n=z[0],valid=z[1],hits=z[2],early5=z[3],early20=z[4],new=z[5],checked=z[6],wrong=z[7]))
            table(d/'trace.csv',rows)
            print('CAM',n,group,name,*[int(z[2]) for z in counts.values()],round(time.monotonic()-t,1),flush=True)
        for k,v in batches.items():
            f=k+'_'+group+'.npz';files[f]=v.save(d,f);io.put(d/'progress.json',files)
            for i,field in enumerate(FIELDS):
                for j,l in enumerate(LEVELS):
                    a=v.first[i]<=l
                    reports.append(dict(scan=n,arm=k,group=group,event=field,width=l,edges=int(a.sum()),
                       observations=int(v.count[i,:,:j+1].sum()),area=float(p['length'][a.cpu().numpy()].sum()*l)))
        table(d/'events.csv',reports);del batches,v
    for k in ['events.csv','trace.csv']:files[k]=io.sha(d/k)
    io.put(d/'sealed.json',dict(scan=n,source=h,poses=hpose,parent=tag['bank'],fields=FIELDS,levels=LEVELS,groups=GROUPS,
         files=files,code=io.sha(Path(__file__)),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),len(reports),round(time.monotonic()-t,1),flush=True)
def load_events(n,src='21C1'):
    d=folder('R21')/src/f'scan{n}';a=io.read(d/'sealed.json')
    assert a['fields']==FIELDS and a['levels']==LEVELS and a['groups']==GROUPS
    def read(k,group):
        f=k+'_'+group+'.npz'
        with np.load(io.verified(d/f,a['files'][f])) as z:return {u:to(z[u]) for u in z.files}
    return read,a,io.sha(d/'sealed.json')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a.add_argument('--out',default='21C1')
    b=a.parse_args()
    for n in b.scan:run(n,b.out)
