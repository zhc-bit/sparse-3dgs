"""R42 score-only code. DTU eligibility, observed cloud, hit rule and reductions are pinned.
For a regional CD the reference determines the zone. D2S uses its nearest scanner point,
so distant or missing reconstructions cannot hide their own depth errors through zone tests.
"""
from pathlib import Path
import time,argparse,os,sys,subprocess,hashlib
import numpy as np,torch
from scipy.spatial import cKDTree
from . import r7_audit as audit,r34_formal as formal,r10_eval as ev,r7_mesh
from .r32_sources import DEV,SOURCES,table,folder,scoped,io
from .r32_restore import referee
from .r32_motion import precise,T,arr

ZONES=('outside','ambiguous','blocked','cropped','single','multi')

class Zones:
    """The same raw-source visibility rule is used for held-out rays and reference points."""
    def __init__(self,n):
        assert n in DEV
        self.n=n
        q=folder('W')/'results/42B/calibration'/f'scan{n}'/'aperture.npz'
        with np.load(q) as a:
            self.K,self.E,self.A=[T(a[k],torch.float64) for k in ('K','E','A')]
        self.refs=[];self.hashes={}
        for src in SOURCES:
            z,h=referee(n,src);self.refs.append(T(z,torch.float64));self.hashes[str(src)]=h
        self.hashes['projection']=io.sha(q)

    def world(self,X):
        # X in mm. Labels follow R34: one nearest valid pixel for visibility,
        # all four neighbours in each of three images for strict occlusion.
        n=len(X);count=torch.zeros((5,n),device=X.device,dtype=torch.int32)
        for a,k,e,z in zip(self.A,self.K,self.E,self.refs):
            x=X@e[:3,:3].T+1000*e[:3,3]
            q=x[:,2];uv=(x@k.T)[:,:2]/q[:,None].clamp_min(.001)
            p=(x@a.T)[:,:2]/q[:,None].clamp_min(.001)
            ok=(q>0)&(uv.amin(1)>=0)&(uv[:,0]<1599)&(uv[:,1]<1199)
            inside=ok&(p.amin(1)>=0)&(p[:,0]<1551)&(p[:,1]<1163)
            j,i=uv.round().long().T;t=z[i.clamp(0,1199),j.clamp(0,1599)]
            hit=ok&(t>0)&((t-q).abs()<=5)
            j,i=uv.floor().long().T;j=j.clamp(0,1598);i=i.clamp(0,1198)
            b=torch.stack([z[i,j],z[i+1,j],z[i,j+1],z[i+1,j+1]])
            occ=ok&(b.amin(0)>0)&(q-b.amax(0)>5)
            count+=torch.stack([ok,occ,hit,hit&inside,inside]).int()
        ok,occ,hit,seen,interior=count
        flag=torch.zeros_like(ok,dtype=torch.uint8)
        flag[ok>0]=1;flag[occ==3]=2;flag[hit>0]=3;flag[seen>0]=4;flag[seen>=2]=5
        return flag+8*(interior>0).byte()

    def label(self,P):
        return np.concatenate([arr(self.world(T(P[i:i+200000],torch.float64))) for i in range(0,len(P),200000)])

    def camera(self,k,e,y,valid):
        yy,xx=torch.where(valid)
        uv=torch.stack([xx,yy,torch.ones_like(xx)],-1).double()
        k=T(k,torch.float64);e=T(e,torch.float64)
        X=((uv@torch.linalg.inv(k).T)*y[valid][:,None] - 1000*e[:3,3])@e[:3,:3]
        return self.world(X)

class Regional:
    def __init__(self,zones,d):
        self.engine=formal.Engine('cuda',d)
        self.parts=[];self.zones=zones
    def fit(self,P):
        self.engine.fit(P)
        return self
    def kneighbors(self,X,**kw):
        r=self.engine.kneighbors(X,**kw)
        dist=r[0].ravel()
        if not self.parts:
            # Get indices independently, and check the distances against the pinned GPU computation.
            tree=cKDTree(self.engine.ref,leafsize=24)
            ids=np.empty(len(X),dtype='i8')
            for start in range(0,len(X),250000):
                sl=slice(start,start+250000)
                d,idx=tree.query(X[sl],eps=0,k=1,workers=2)
                assert float(np.abs(d-dist[sl]).max())<1e-8
                ids[sl]=idx
            lab=self.zones.label(self.engine.ref[ids])
        else:
            lab=self.zones.label(X)
        row={}
        for key,v in [(name,(lab%8)==i) for i,name in enumerate(ZONES)]+[
            ('common',(lab%8)>=4),('fov',lab>=8),('all',lab>=0)]:
            x=dist[v];keep=x<20
            row[key]=dict(n=len(x),kept=int(keep.sum()),sum20=float(x[keep].sum()),total=float(x.sum()),
                          F1=int((x<=1.).sum()),F5=int((x<=5.).sum()))
        assert sum(row[z]['n'] for z in ZONES)==len(X)
        self.parts.append(row)
        return r

def regional(rows,meta):
    a,b=rows;results=[]
    for zone in a:
        d,s=a[zone],b[zone]
        row=dict(**meta,zone=zone)
        for key,val in [('d',d),('s',s)]:
            row.update({key+'_'+k:v for k,v in val.items()})
        row['cd']=row['mean']=row['F1']=row['F5']=None
        if min(d['kept'],s['kept'])>0:
            row['cd']=.5*(d['sum20']/d['kept']+s['sum20']/s['kept'])
        if min(d['n'],s['n'])>0:
            row['mean']=.5*(d['total']/d['n']+s['total']/s['n'])
            for key in ('F1','F5'):
                p=d[key]/d['n'];r=s[key]/s['n']
                row[key]=200.*p*r/max(p+r,1.e-10)
        results.append(row)
    return results

def root():
    return scoped(folder('W')/'results/score42')

def branch(n,key):
    assert n in DEV
    f=f'scan{n}';w=folder('W')/'results';c=folder('C')/f
    if key in ('K','Native','Masked','Corrected'):
        a=w/('42A' if key=='K' else '42B')
        if key=='K':d=a/'independent'/f/'K'
        else:d=a/('mask2' if key=='Masked' else 'main')/key/f/'K'
        rec=io.read(d/'complete.json')
        assert rec['name']==f and rec['video']==0
        h=rec['mesh']['sha'];assert rec['files']['surface.ply']==h
        return io.verified(d/'surface.ply',h),a/'dtu'/f/key/'output'
    out=root()/f/key/'output'
    if key[:2] in ('M0','M1'):
        arm,stage=key.split('-')
        if stage in ('prior','chart'):
            d=c/'audit';m=io.read(d/'source-mesh.json')['meshes'][key]
            return io.verified(d/(key+'.ply'),m['sha']),out
        if stage=='official':
            d=c/'final_meshes'/arm;r=io.read(d/'r42-done.json')
            h,=r['artifacts'].items()
            return io.verified(d/h[0],h[1]),out
        if stage=='grid':
            d=c/'common_grid'/arm;m=io.read(d/'mesh.json')
            return io.verified(d/'surface.ply',m['sha']),out
    raise ValueError(key)

def evaluate(n,key,zones):
    mesh,out=branch(n,key);d=root()/f'scan{n}'/key;d.mkdir(exist_ok=True,parents=True)
    h=io.sha(mesh)
    request=dict(scan=n,arm=key,mesh=h,seed=23,source=zones.hashes,code=io.sha(Path(__file__)))
    stamp=d/'region.json'
    if stamp.exists():
        r=io.read(stamp);assert r['request']==request
        for p,digest in r['files'].items():io.verified(d/p,digest)
        print('REUSE',n,key,flush=True);return
    if (d/'request.json').exists():assert io.read(d/'request.json')==request
    else:io.put(d/'request.json',request)
    if not (out/'dtueval-trace.json').exists():
        assert root() in out.parents
        cmd=[sys.executable,'-B','-u','-m','experiments.r10_eval','--mesh',str(mesh),'--scan',str(n),
          '--dataset',str(formal.dataset(n)),'--eval-script',str(folder('R2')/'src/dtu-eval/eval.py'),
          '--validated-by',str(folder('R10')/'evalcheck/25da7d0/scan24'),'--out',str(out),'--seed','23','--workers','2']
        io.put(d/'command.json',dict(command=cmd))
        with (d/'evaluation.log').open('ab') as log:
            task=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        if task.returncode!=0:
            print((d/'evaluation.log').read_text()[-1000:]);raise RuntimeError(f'score {n} {key}')
    diag=io.read(out/'dtueval-trace.json');assert diag['inputs']['mesh']==h and diag['inputs']['seed']==23
    assert diag['inputs']['scan']==n
    e=Regional(zones,d)
    q=audit.risk(n,key,out,d,e)
    metrics=regional(e.parts,dict(scan=n,arm=key))
    x={r['zone']:r for r in metrics}
    for a,b in [('cd','keep'),('mean','mean'),('F1','F1'),('F5','F5')]:
        assert abs(x['all'][a]-q[b])<1.e-8,(key,a,b)
    table(d/'region.csv',metrics)
    files={p:io.sha(d/p) for p in ['verified.json','region.csv','knn-cost.json']}
    io.put(stamp,dict(request=request,files=files,rows=metrics,trace=io.sha(out/'dtueval-trace.json')))
    print('CD42',n,key,*(round(x[zone][v],6) for zone,v in [('all','cd'),('common','cd'),('fov','cd'),('all','mean'),('all','F1'),('all','F5')]),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=DEV)
    p.add_argument('--arms',nargs='+',required=True)
    a=p.parse_args();precise();torch.set_num_threads(2)
    for n in a.scan:
        zones=Zones(n)
        for key in a.arms:
            assert key.replace('-','').isalnum()
            evaluate(n,key,zones)
