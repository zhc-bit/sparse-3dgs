"""Speed up only the assignment of evaluation zones. Distances remain independently
computed by the pinned engine. Bitwise ties and deterministic check samples use scipy.
"""
import argparse,torch,numpy as np,cv2
from pathlib import Path
from unittest.mock import patch
from scipy.spatial import cKDTree
from .r32_sources import io,folder,table,DEV
from . import r42_geo as geo, r42_serve as serve,r42_cache as cache
from . import dtu_knn_cuda as gpu
from .r6_dtu_nvrtc import Engine

def program():
    kernel=gpu.KERNEL
    assert kernel.count('best=fmin(best,(dx*dx+dy*dy)+dz*dz);')==1
    return (kernel.replace('double best=cutoff*cutoff;','double best=cutoff*cutoff; long long idx=-1;')
       .replace('best=fmin(best,(dx*dx+dy*dy)+dz*dz);',
             'double d=(dx*dx+dy*dy)+dz*dz; if (d<best) {best=d;idx=ids[k];} else if(d==best) idx=-1;')
       .replace('out[j]=sqrt(best);','out[j]=(double)idx;'))

class Indexed(geo.Regional):
    def __init__(self,zones,d):
        super().__init__(zones,d);self.d=d
    def kneighbors(self,X,**kw):
        if self.parts:return super().kneighbors(X,**kw)
        P=self.engine.ref
        with patch.object(gpu,'KERNEL',program()):decoder=gpu.Nearest(self.d/'indexptx')
        idx=decoder.query(P,X,cutoff=float('inf')).astype('i8')
        assert (idx>=-1).all() and idx.max()<len(P)
        check=np.arange(0,len(X),max(1,len(X)//4096))
        ties=idx<0;test=ties.copy();test[check]=True
        tree=cKDTree(P,leafsize=24)
        dd,ii=tree.query(X[test],eps=0,k=1,workers=2)
        unique=~ties[test]
        assert np.array_equal(ii[unique],idx[test][unique])
        idx[test]=ii
        x,y,z=(P[idx]-X).T
        distances=np.sqrt((x*x+y*y)+z*z)
        assert np.max(np.abs(distances[test]-dd))<1.e-8
        del x,y,z,tree
        class Ready:
            def __init__(self,ref,leafsize):
                assert ref is P and leafsize==24
                self.offset=0
            def query(self,q,eps,k,workers):
                assert eps==0 and k==1 and workers==2
                s=slice(self.offset,self.offset+len(q));self.offset+=len(q)
                assert np.array_equal(q,X[s])
                return distances[s],idx[s]
        with patch.object(geo,'cKDTree',Ready):
            r=super().kneighbors(X,**kw)
        assert np.array_equal(r[0].ravel(),distances)
        io.put(self.d/'index-checked.json',dict(count=len(idx),fallback=int(ties.sum()),scipy=int(test.sum()),
            kernel=decoder.key,program=io.sha(Path(__file__))))
        print('INDEX42',len(idx),int(ties.sum()),int(test.sum()),flush=True)
        return r

def validate(n,key):
    import tempfile
    d,m,out,stl,t=cache.verify(n,key)
    z=geo.Zones(n)
    f=folder('W')/'results/42D/index'/f'scan{n}'/key;f.mkdir(exist_ok=True,parents=True)
    e=Indexed(z,f)
    with tempfile.TemporaryDirectory(dir=f) as temp:
        if not (out/f'vis_{n:03d}_d2s.ply').exists():
            names=['mesh-in-dtu-mm.ply',f'vis_{n:03d}_d2s.ply',f'vis_{n:03d}_s2d.ply']
            r=io.read(d/'scratch-pack.json')
            cache.materialize(Path(temp),n,m,stl,t,io.verified(d/'scratch-pack.npz',r['payload']),names)
            io.verified(Path(temp)/names[1],r['sha'][names[1]])
            for p in ['metrics.json','dtueval-trace.json']:(Path(temp)/p).symlink_to(out/p)
            out=Path(temp)
        geo.audit.risk(n,key,out,f,e)
        result=geo.regional(e.parts,dict(scan=n,arm=key))
        ref=io.read(d/'region.json')
        assert result==ref['rows'],key
        table(f/'verified-regions.csv',result)
        assert io.sha(f/'verified-regions.csv')==ref['files']['region.csv']
        io.put(f/'ok.json',dict(region=io.sha(d/'region.json'),byte_equal=True,program=io.sha(Path(__file__))))
        print('EXACT42',n,key,len(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,type=int,choices=DEV)
    p.add_argument('--validate',action='store_true');p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--pack',action='store_true')
    opt=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1);assert __debug__;geo.precise()
    if opt.validate:
        for n in opt.scan:
            for key in opt.arms:validate(n,key)
    else:
        for n,key in [(24,'K'),(37,'M0-grid')]:
            check=io.read(folder('W')/f'results/42D/index/scan{n}/{key}/ok.json')
            assert check['byte_equal'] and check['program']==io.sha(Path(__file__))
        with patch.object(geo,'branch',serve.extended),patch.object(geo,'Regional',Indexed):
            for n in opt.scan:
                zones=geo.Zones(n)
                for key in opt.arms:
                    assert key.replace('-','').isalnum()
                    geo.evaluate(n,key,zones)
                    if opt.pack:cache.pack(n,key)
