"""21B. Input-only ribbons on all open edges of a frozen parent. Units are explicit."""
from .r20_combine import bank20,folder,io,original,base,checked,Path,NS,argparse,torch,np,time,scoped,to,geometry,cast
from .r19_phase import cameras,table
from .r20_graph import unit,dot
from .r21_topology import topology,test_topology
WIDTH={'05':.5,'10':1.,'20':2.,'40':4.}
KINDS=['tangent','axial']
STATIC={f'{k}_{label}':(k,w) for k in KINDS for label,w in WIDTH.items()}
STATIC.update({k+'_in':(k,-2.) for k in KINDS})
def parent21(n):
    b,h=bank20(n,'20D2')
    return b['both_buffer'],h
def construct(x,f,center):
    edge,rim,extra=topology(f,len(x))
    i,j=torch.where(edge);a,b,c=[f[i,(j+k)%3] for k in range(3)]
    A,B,C=x[a],x[b],x[c];e=B-A;u=unit(e)
    v=A-C;v=v-u*dot(v,u)[:,None]
    w=torch.linalg.cross(u,(A+B)*.5-center)
    w=torch.where((dot(v,w)<0)[:,None],-w,w)
    length=lambda z:torch.linalg.norm(z,dim=1)
    l=length(e);h=length(v);side=length(w)
    keep=(l>=.01)&(l<=12.)&(h>=.001)&(side>1.e-6)
    assert int(keep.sum())>0
    unit_v=unit(v)[keep];unit_w=unit(w)[keep]
    assert (dot(unit_v,unit_w)>=-1.e-7).all()
    assert dot(unit_w,u[keep]).abs().max()<1.e-8 and dot(unit_v,u[keep]).abs().max()<1.e-8
    vals=dict(ids=torch.stack([a,b,c],1),face=i,col=j,length=l,height=h)
    vals={k:v[keep] for k,v in vals.items()};vals.update(tangent=unit_v,axial=unit_w)
    return {k:v.cpu().numpy() for k,v in vals.items()},[int(edge.sum()),int(rim.sum()),extra]
def strips(X,p,kind,w,ids=None):
    if ids is None:ids=slice(None)
    a,b=p['ids'][ids,:2].T;A=X[a];B=X[b];v=p[kind][ids]
    assert len(A)>0
    off=v*(np.asarray(w).reshape(-1,1)*.001)
    x=np.stack([A,B,A+off,B+off],1).reshape(-1,3)
    f=(4*np.arange(len(A),dtype='i4')[:,None,None]+np.array([[0,2,1],[1,2,3]],'i4')[None]).reshape(-1,3)
    return x,f
def test_strip():
    test_topology();X=np.array([[0.,0.,0.],[.001,0.,0.],[.001,.001,0.]],float);F=np.array([[0,1,2]])
    p,g=construct(to(X*1000.),to(F),to(np.array([0.,0.,100.])))
    assert g==[3,3,0]
    for k in KINDS:
        x,f=strips(X,p,k,2.);np.testing.assert_allclose(x[2],[0.,-.002,0.],atol=1.e-12)
        assert np.array_equal(x[f[0,::2]],X[:2])
    return True
@torch.no_grad()
def create(n,out):
    st=time.monotonic();d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    test_strip();b,sha=parent21(n);X,F=original(b)
    p0=folder('R20')/'20C1'/d.name/'sealed.json';M=io.read(p0)['faces'];M0=base(n)['x_pair_mix']['faces']
    cams=cameras(n,'native');assert len(cams)==3
    centers=np.array([-c['w2c'][:3,:3].T@c['w2c'][:3,3] for c in cams],float)*1000.
    p,stat=construct(to(X*1000.),to(F).long(),to(centers.mean(0)))
    p['source']=(p['face']>=M).astype('i4')+(p['face']>=M0).astype('i4')
    p['centers']=centers;p['mean']=centers.mean(0)
    z=to(p['tangent']);v=to(p['axial']);L=to(p['length'])
    rows=[]
    for j in range(3):
        m=to(p['source']==j)
        rows.append(dict(scan=n,part=j,edges=int(m.sum()),length=float(L[m].sum()),surface4=float(4.*L[m].sum()),
            dot=float(dot(v,z)[m].mean()),turn=int((dot(v,z)[m]<.5).sum())))
    for k in KINDS:
        U,T=strips(X,p,k,4.)
        np.testing.assert_array_equal(U.reshape(-1,4,3)[:,:2],X[p['ids'][:,:2]])
        d0=to(U)[to(T).long()]*1000.
        area=torch.linalg.norm(torch.linalg.cross(d0[:,1]-d0[:,0],d0[:,2]-d0[:,0]),dim=1)*.5
        assert float((area.reshape(-1,2).sum(1)-L*4.).abs().max())<1.e-6
    table(d/'sources.csv',rows);io.npz_atomic(d/'pool.npz',**p)
    io.put(d/'sealed.json',dict(scan=n,bank=b,lock=sha,center=io.sha(p0),symmetry=True,counts=stat,n=len(L),arms=STATIC,
          files={k:io.sha(d/k) for k in ['pool.npz','sources.csv']},code=io.sha(Path(__file__)),
          topology=io.sha(Path(__file__).with_name('r21_topology.py')),seconds=time.monotonic()-st))
    print('DONE',n,stat,len(L),round(time.monotonic()-st,2),flush=True)
def load21(n,src='21B1'):
    d=folder('R21')/src/f'scan{n}';a=io.read(d/'sealed.json')
    b,h=parent21(n);assert a['lock']==h and a['bank']==b
    with np.load(io.verified(d/'pool.npz',a['files']['pool.npz'])) as z:p={k:z[k] for k in z.files}
    return original(b),p,a,io.sha(d/'sealed.json')
def build(n,out):
    t=time.monotonic();d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    body,p,a,h=load21(n);bank=base(n)
    for key,(k,w) in STATIC.items():
        checked(d,key,bank,body,[strips(body[0],p,k,w)])
        print('BUILD',n,key,bank[key]['faces'],round(time.monotonic()-t,2),flush=True)
    io.put(d/'sealed.json',dict(scan=n,source=h,bank=bank,parent=a['bank'],arms=STATIC,files={},code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(STATIC),round(time.monotonic()-t,2),flush=True)
def seal(out):
    r=folder('R21');dst=r/('6F'+out)/'frozen.json';assert not dst.exists()
    records={}
    for n in NS:
        name=f'scan{n}';d=r/out/name;q=io.read(d/'sealed.json');b=q['bank']
        assert q['scan']==n and all(b[k]==v for k,v in base(n).items())
        for f,h in q['files'].items():io.verified(d/f,h)
        for item in b.values():io.verified(scoped(item['path']),item['sha'])
        records[name]=b
        ctl=r/'controls'/name/'registered.json';old=io.read(folder('R6')/'controls'/name/'registered.json')
        if not ctl.exists():io.put(ctl,old)
        assert io.read(ctl)==old
    io.put(dst,records);print('SEALED',out,io.sha(dst),list(records[name]),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);p=argparse.ArgumentParser();p.add_argument('--out',default='21B1')
    p.add_argument('--scan',nargs='+',type=int,choices=NS);p.add_argument('--seal',action='store_true')
    a=p.parse_args()
    if a.seal:seal(a.out)
    else:
        for n in a.scan:(create if a.out=='21B1' else build)(n,a.out)
