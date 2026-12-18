"""Post-hoc readout of the paired official meshes. No training, no tuning.
Reconstruct exactly the surfaces and point IDs marked by the pinned evaluator,
then query the same model's source-view median depths (not training depths).
"""
import argparse,json,time,os,tempfile
from pathlib import Path
import numpy as np
ZONES=('outside','no_depth','agrees','front','behind','mixed','uncertain')
def describe(x,k,e,z,t):
    # mm world, m depths and translations. All four neighbouring samples are
    # needed for a strict side-of-surface decision. A missing corner vetoes it.
    n=len(x);a=np.zeros((n,6),np.int8)
    for K,E,Z in zip(k,e,z):
        p=x@E[:3,:3].T+1000.*E[:3,3];d=p[:,2]
        u=(p@K.T)[:,:2]/np.maximum(d,.001)[:,None]
        h,w=Z.shape
        ok=(d>0)&(u[:,0]>=0)&(u[:,1]>=0)&(u[:,0]<w-1)&(u[:,1]<h-1)
        j=np.flatnonzero(ok);v,y=np.floor(u[j]).astype('i8').T
        block=1000.*np.stack([Z[y,v],Z[y+1,v],Z[y,v+1],Z[y+1,v+1]],1).astype('f8')
        valid=block>10.;all4=valid.all(1)
        near=(valid&(np.abs(block-d[j,None])<=t)).any(1)
        a[j,0]+=1;a[j,1]+=valid.any(1);a[j,2]+=near
        a[j,3]+=all4&(d[j]<block.min(1)-t)
        a[j,4]+=all4&(d[j]>block.max(1)+t)
        a[j,5]+=all4
    f,anyhit,near,infront,behind,all4=a.T
    assert (near+infront+behind<=f).all()
    # A side-only classification is conservative across all in-frame views.
    code=np.full(n,6,'u1')
    code[f==0]=0;code[(f>0)&(anyhit==0)]=1
    code[(infront>0)&(infront==f)]=3
    code[(behind>0)&(behind==f)]=4
    code[(infront>0)&(behind>0)]=5
    code[near>0]=2
    return code,a

def test():
    k=np.tile(np.eye(3),(3,1,1));e=np.tile(np.eye(4),(3,1,1))
    z=np.ones((3,3,3))
    pt=np.array([[-1.,0.,1000.],[0.,0.,990.],[0.,0.,1000.],[0.,0.,1010.]])
    assert describe(pt,k,e,z,5)[0].tolist()==[0,3,2,4]
    assert describe(pt,k,e,z,20)[0].tolist()==[0,2,2,2]
    z[:]=0.;assert describe(pt,k,e,z,5)[0].tolist()==[0,1,1,1]
    z[0]=1.;assert describe(pt,k,e,z,5)[0].tolist()==[0,6,2,6]
    z[1]=1.2;z[2]=.7
    assert describe(pt,k,e,z,5)[0].tolist()==[0,5,2,5]
    z[:]=1.;z[1,1,1]=0.
    assert describe(pt,k,e,z,5)[0].tolist()==[0,6,2,6]
    print('SIDE_TEST42',24)

def tally(p,k,e,z):
    out=[]
    for t in (5,20):
        bins=np.zeros(7,'i8');extra=np.zeros(7,'i8')
        for i in range(0,len(p),180000):
            x,a=describe(p[i:i+180000],k,e,z,t)
            bins+=np.bincount(x,minlength=7)
            f,anyhit,near,front,back,all4=a.T
            flags=[f==3,all4==3,near>=2,front>0,back>0,front==3,back==3]
            extra+=[int(x.sum()) for x in flags]
        assert bins.sum()==len(p)
        d=dict(mm=t,points=len(p),**{k:int(v) for k,v in zip(ZONES,bins)},
            **{k:int(v) for k,v in zip(('in3','full3','agree2','front1','behind1','front3','behind3'),extra)})
        if len(p):
            lo,hi=np.quantile(p,[.05,.95],axis=0)
            for j in range(3):
                d['q05'+str(j)]=float(lo[j]);d['q95'+str(j)]=float(hi[j])
        out.append(d)
    return out

def run(n,arm,h,tag):
    from . import r42_cache as cache,r42_sixseal as lock,r42_sixgeo as geo,r42_sixinputs as src
    from .r42_sixinputs import SIX,E,verified,save,io
    import open3d as o
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and n in SIX
    row=lock.read(h)['scenes'][str(n)]
    assert not row['alias']
    name=arm+'-official';mesh=lock.resolve(row['meshes'][name])
    detail=lock.resolve(row['details'][arm+'-grid'])
    q=io.read(detail)
    assert q['official']==io.sha(mesh) and q['model']==row['models'][arm]['sha']
    with np.load(verified(detail.parent/'median.npz',q['depth']),allow_pickle=False) as data:
        k,e,z=[data[k].astype(float) for k in ('K','E','z')]
    assert z.shape==(3,504,672) and np.isfinite(z).all() and z.min()>=0 and 0.01<np.median(z[z>0])<5
    d=geo.cell(n,name);ok=io.read(d/'ok.json')
    assert ok['lock']==h and ok['key']==name and ok['scan']==n
    r=io.read(d/'scratch-pack.json')
    assert r['input']==q['official'] and r['region']==io.sha(d/'region.json')
    m=io.read(d/'verified.json')['row']
    trace=io.read(verified(d/'output/dtueval-trace.json',m['trace_sha']))
    assert m['mesh']==q['official'] and trace['inputs']['seed']==23 and trace['inputs']['density_mm']==.2
    assert trace['adapter']['sampler']==io.sha(Path(cache.ev.sf.__file__))
    out=E/'diagnostics'/tag/f'scan{n}'/arm
    req=dict(scan=n,arm=arm,lock=h,posthoc=True,method=io.sha(Path(__file__)),mesh=q['official'],
             depth=q['depth'],scene=io.sha(detail),trace=m['trace_sha'],packed=r['payload'],proof=io.sha(d/'ok.json'))
    if (out/'complete.json').is_file():
        doc=io.read(out/'complete.json');assert doc['request']==req
        print('REUSE_SIDE42',n,arm,flush=True);return
    save(out/'request.json',req)
    with tempfile.TemporaryDirectory(dir=out) as sub:
        path=Path(sub)/'mesh-in-dtu-mm.ply'
        obj=o.io.read_triangle_mesh(str(mesh));obj.scale(1000.,center=(0.,0.,0.))
        assert o.io.write_triangle_mesh(str(path),obj);del obj
        verified(path,r['sha'][path.name])
        obj=o.io.read_triangle_mesh(str(path))
        pts=cache.ev.sf.sample(np.asarray(obj.vertices),np.asarray(obj.triangles));del obj
    assert len(pts)==trace['raw_sample_count']
    order=np.arange(len(pts),dtype='i8');np.random.default_rng(23).shuffle(order)
    with np.load(verified(d/'scratch-pack.npz',r['payload']),allow_pickle=False) as pack:
        ix=order[np.unpackbits(pack['bits'],count=len(order)).astype(bool)]
        del order
        pos=pts[ix];del ix,pts
        assert cache.fingerprint(pos)==trace['data_down']
        color=pack['d2s'];assert color.shape==pos.shape and color.dtype==np.uint8
    # eval.py: pure blue is outside ObsMask, green is >=20mm. All inlier
    # samples have a red value of 255. Verify with independent floating counts.
    bad=color[:,1]==255
    bad&=color[:,0]==0
    bad&=color[:,2]==0
    good=color[:,0]==255
    rest=~(bad|good)
    assert np.all(color[rest]==[0,0,255]) and int(bad.sum())==m['d2s_d20']
    assert int(bad.sum()+good.sum())==m['d2s_n']
    print('SIDE_CLOUD42',n,arm,len(pos),int(good.sum()),int(bad.sum()),flush=True)
    table=[]
    for split,sel in (('ge20',bad),('lt20',good)):
        data=tally(pos[sel],k,e,z)
        for x in data:
            table.append(dict(group=split,**x))
            print('SIDE42',n,arm,split,x['mm'],x['points'],*[x[k] for k in ZONES],flush=True)
    assert len(table)==4
    stamp=save(out/'complete.json',dict(request=req,rows=table,cloud=trace['data_down']))
    print('SIDE_DONE42',n,arm,stamp,flush=True)
if __name__=='__main__':
    import re
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['test','run'])
    p.add_argument('--scan',nargs='+',type=int,choices=[55,63,65,69,83,97])
    p.add_argument('--arms',nargs='+',choices=['M1','M0','Historical'],default=['M1','M0','Historical'])
    p.add_argument('--lock');p.add_argument('--tag')
    q=p.parse_args();test()
    if q.mode=='run':
        assert q.scan and q.lock and q.tag and re.fullmatch('[a-zA-Z0-9]+',q.tag)
        for n in q.scan:
            for arm in q.arms:run(n,arm,q.lock,q.tag)
