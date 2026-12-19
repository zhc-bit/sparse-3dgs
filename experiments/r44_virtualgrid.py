"""Uniform sampling from actual median surface intersections of 72 virtual cameras.
The weights, ray indices and benchmark projection masks do not depend on the method.
"""
from unittest.mock import patch
from scipy.spatial import cKDTree
import numpy as np
import torch,argparse,gc,time
from . import r44_scanbank as F,r42_index as fast
from .r44_scanbank import R,L,gpu,rec,rk,geo,Engine
SIZE=672*504
def place(n,tag):
    return R.location(n,tag,'44C-vgrid')
def ad(x):return torch.as_tensor(x,device='cuda')
def cpu(x):return R.sh.numpy(x)
def collapse(x,ray,pitch,offset):
    # lexicographic cell, squared distance to cell centre, camera/pixel index
    if not len(x):return x,ray
    y=x/float(pitch)-offset
    q=torch.floor(y)
    assert torch.isfinite(q).all() and q.abs().max()<1048575
    d=(y-q-.5).square().sum(-1)
    l=q.long()+1048576
    key=(l[:,0]<<42)+(l[:,1]<<21)+l[:,2]
    order=torch.arange(len(x),device=x.device)
    if not (ray[1:]>ray[:-1]).all():order=torch.argsort(ray,stable=True)
    order=order[torch.argsort(d[order],stable=True)]
    order=order[torch.argsort(key[order],stable=True)]
    codes=key[order];pick=torch.ones(len(codes),dtype=torch.bool,device=x.device)
    pick[1:]=codes[1:]!=codes[:-1];sel=order[pick]
    return x[sel],ray[sel]
def test():
    rng=np.random.default_rng(451)
    x=rng.integers(-320,320,(18000,3)).astype("f8")/32.
    x[:3]=[[.25,.5,.5],[.75,.5,.5],[.25,.5,.5]]
    x[10:16]=[.5,1,1]
    ids=rng.permutation(len(x))
    for step in (1,2):
        for off in (0.,.5):
            y=x/step-off;q=np.floor(y).astype('i8');r=((y-q-.5)**2).sum(1)
            ix=np.lexsort((ids,r,q[:,2],q[:,1],q[:,0]))
            ix=ix[np.r_[True,(np.diff(q[ix],axis=0)!=0).any(1)]]
            for device in ('cpu','cuda'):
                X=torch.as_tensor(x,device=device);I=torch.as_tensor(ids,device=device)
                a,b=collapse(X,I,step,off)
                assert np.array_equal(cpu(b),ids[ix])
                z=[collapse(m,t,step,off) for m,t in zip(X.chunk(4),I.chunk(4))]
                c,d=collapse(torch.cat([v[0] for v in z]),torch.cat([v[1] for v in z]),step,off)
                assert torch.equal(c,a) and torch.equal(d,b)
    print('PASSVGRID44C sort, ties, chunks, pitch, origin',flush=True)
def load(n,books,keys):
    A=[];delta={k:[] for k in keys}
    for j in range(12,84):
        v=F.load_view(books,j);base=v['z'].ravel();idx=np.unique(np.concatenate([v[k+'_p'] for k in keys]))
        ok=base>.01;ok[idx]=False
        def add(a,p,z):
            a.append((ad(F.points(v,p,z)),ad((p+(j-12)*SIZE).astype('i4'))))
        ix=np.flatnonzero(ok)
        add(A,ix,base[ix])
        for k in keys:
            z=base[idx];z[np.searchsorted(idx,v[k+'_p'])]=v[k+'_z']
            good=z>.01
            add(delta[k],idx[good],z[good])
    def cat(pairs):
        return tuple(torch.cat(x) for x in zip(*pairs))
    return cat(A),{k:cat(v) for k,v in delta.items()}
def query_ranges(P,obs):
    bb=obs['BB'].astype('f4')
    keep=((P>=bb[:1]-60)&(P<bb[1:]+120)).all(1)
    inside=P[keep]
    cells=np.around((inside-bb[:1])/obs['Res']).astype('i4')
    mask=obs['ObsMask']
    ok=((cells>=0)&(cells<np.array(mask.shape)[None])).all(1)
    good=np.zeros(len(inside),bool)
    good[ok]=mask[tuple(cells[ok].T)].astype(bool)
    return inside,inside[good]
def reduce(dist,lab):
    assert np.isfinite(dist).all() and dist.min()>=0
    row={}
    for name,flag in [('all',lab>=0),('blocked',lab==2),('seen',lab>=4),('other',(lab<2)|(lab==3))]:
        a=dist[flag];good=a<20
        row[name]=dict(n=len(a),kept=int(good.sum()),sum20=float(a[good].sum()),total=float(a.sum()),
                 F1=int((a<=1.).sum()),F5=int((a<=5.).sum()))
    assert sum(row[s]['n'] for s in ('blocked','seen','other'))==len(dist)
    return row
class Score:
    def __init__(self,n,work):
        stl,yes,self.obs,self.proof=F.read(n)
        self.stl=stl;self.gt=stl[yes]
        self.label=geo.Zones(n).label(self.stl)%8;self.mask=self.label[yes]
        self.tree=cKDTree(self.stl,leafsize=24)
        self.direct=Engine('cuda',work).device
        with patch.object(gpu,'KERNEL',fast.program()):self.decoder=gpu.Nearest(work/'indexptx')
    def measure(self,p):
        inside,current=query_ranges(p,self.obs)
        idx=self.decoder.query(self.stl,current,cutoff=float('inf')).astype('i8')
        assert idx.max()<len(self.stl) and idx.min()>=-1
        check=np.arange(0,len(current),max(1,len(current)//2048))
        todo=idx<0;todo[check]=True
        dd,ii=self.tree.query(current[todo],workers=2,eps=0)
        old=idx[todo];assert np.array_equal(ii[old>=0],old[old>=0])
        idx[todo]=ii
        diff=self.stl[idx]-current
        z=np.sqrt((diff*diff).sum(1))
        assert float(abs(dd-z[todo]).max())<1.e-8
        D=reduce(z,self.label[idx])
        back=self.direct.query(inside,self.gt,cutoff=float('inf'))
        check=np.arange(0,len(back),max(1,len(back)//2048))
        exact=cKDTree(inside).query(self.gt[check],eps=0,workers=2)[0]
        assert np.max(abs(back[check]-exact))<1.e-8
        return [D,reduce(back,self.mask)],int(todo.sum()),len(check)
@torch.no_grad()
def score(n,tag,spec):
    work=place(n,tag)
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    books=F.banks(n);keys=F.names(books)
    init=Score(n,work)
    req=dict(scan=n,tag=tag,configs=spec,arms=keys,pins=F.PINS[str(n)],truth=init.proof,
        **R.meta(__file__,F.__file__,geo.__file__,fast.__file__,gpu.__file__))
    if (work/'verified.json').exists():rec.verify(work,req);return
    rec.put(work/'request.json',req)
    (orig,rays),changes=load(n,books,keys)
    print('VGRIDBASE44C',n,len(rays),len(changes['Null'][1]),round(time.monotonic()-start,1),flush=True)
    files=[];rows=[];cost=[]
    for label in spec:
        pitch=int(label[0]);offset=.5 if label.endswith('h') else 0.
        cache={}
        T,I=collapse(orig,rays,pitch,offset)
        for arm in keys:
            d=work/label/arm
            x,r=changes[arm]
            P,J=collapse(torch.cat([T,x]),torch.cat([I,r]),pitch,offset)
            value=cpu(P);readout=cpu(J)
            assert len(value)==len(readout)>0 and readout.dtype==np.int32
            sig=L.digest({'xyz':value})
            ident=dict(label=label,arm=arm,scan=n,pitch=pitch,offset=offset,signature=sig,parent=F.PINS[str(n)],
                code=req['code'],commit=req['commit'])
            if (d/'verified.json').exists():
                receipt=rec.verify(d,ident)
                assert np.array_equal(rk.arr(d/'rays.npz')['ray'],readout)
            else:
                tick=time.monotonic()
                if sig in cache:
                    from_key,details,ca,cb=cache[sig]
                else:
                    details,ca,cb=init.measure(value);from_key=''
                metrics=geo.regional(details,dict(scan=n,arm=arm,grid=label,pitch=pitch,offset=offset))
                rk.pack(d/'rays.npz',ray=readout)
                assert np.array_equal(rk.arr(d/'rays.npz')['ray'],readout)
                rec.table(d/'metrics.csv',metrics)
                receipt=rec.seal(d,ident,[d/'rays.npz',d/'metrics.csv'],records=metrics,parts=details,
                      points=len(readout),cost=time.monotonic()-tick,reused=from_key,checkedA=ca,checkedB=cb)
                rec.verify(d,ident)
            cache.setdefault(sig,(arm,receipt['parts'],receipt['checkedA'],receipt['checkedB']))
            files.append(d/'verified.json');rows.extend(receipt['records'])
            cost.append(dict(arm=arm,scan=n,grid=label,seconds=receipt['cost'],same=receipt['reused'],
                points=len(readout),signature=sig,checkedA=receipt['checkedA'],checkedB=receipt['checkedB']))
            a,b=receipt['records'][:2]
            print('VGRID44C',n,label,arm,len(P),a['cd'],a['F5'],b['cd'],b['F5'],receipt['reused'],round(time.monotonic()-start,2),flush=True)
            del P,J
        del T,I
    rec.table(work/'summary.csv',rows);rec.table(work/'cost.csv',cost)
    rec.seal(work,req,files+[work/f for f in ['summary.csv','cost.csv','request.json']],seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(work,req);print('SEALVGRID44C',n,len(rows),rec.sha(work/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,type=int,choices=rec.DEV)
    p.add_argument('--tag',default='virtual1');p.add_argument('--grid',nargs='+',choices=['1c','2c','1h','2h'],default=['1c','2c','1h','2h'])
    a=p.parse_args();R.setup();test()
    for n in a.scan:score(n,a.tag,a.grid);gc.collect();torch.cuda.empty_cache()
