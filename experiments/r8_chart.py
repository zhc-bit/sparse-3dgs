"""R8A. Only training views. Pair full-field native Gaussian charts with R7 geometry.
R7 remains immutable. R8 scoring uses its own bank sheet and registered masks.
"""
import os,time,argparse
from pathlib import Path
import numpy as np
from .r7_sweep import NS,IDS,scoped
from .r7_mesh import folder,view,grid_mesh,write_mesh
from . import real_anchor_surface as io

def bank7(n):
    return io.read(folder('R7')/'6F7D/frozen.json')[f'scan{n}']
def parent8(n):
    old=bank7(n)
    data={k:old[k] for k in ('A0','clean','connected')}
    for rec in data.values():io.verified(scoped(rec['path']),rec['sha'])
    return data
def native(n,cid,size):
    p=folder('R8')/f'native/scan{n}'
    h=io.read(p/'sealed.json')
    path=p/f'v{cid}_{size}.npz'
    assert h['scan']==n
    assert io.sha(folder('R4')/f'replay-optimizer/scan{n}/point_cloud/iteration_7000/point_cloud.ply')==h['identity']
    io.verified(path,h['outputs'][path.name]['file'])
    with np.load(path) as q:
        return {k:q[k] for k in q.files}
def chart(n,cid,size):
    r=native(n,cid,size)
    v=view(n,size,cid)
    for k in ['K','w2c']:np.testing.assert_allclose(r[k],v[k],rtol=1.e-5,atol=1.e-5)
    g=r['g'];m=v['pure']
    np.testing.assert_array_equal(r['orig'],v['g'])
    agree=(g>0)&(m>0)&(np.abs(g-m)<=.005)
    fuse=np.where(agree|v['strong']|((g<=0)&(m>0)),m,g)
    extra=np.where(r['orig']<=0,fuse,0.)
    r.update(pure=m,strong=v['strong'],fuse=fuse,extra=extra)
    return r
def run(n):
    import open3d as o
    k=f'scan{n}';d=folder('R8')/'8A'/k
    if (d/'sealed.json').exists():raise FileExistsError(d)
    t=time.monotonic()
    entries=parent8(n)
    for size in [512,256,1024]:
        views={i:chart(n,i,size) for i in IDS}
        modes=['g','fuse'] if size==512 else ['g']
        for mode in modes:
            arm='full'+mode+str(size)
            entries[arm]=write_mesh(d/(arm+'.ply'),[grid_mesh(v,v[mode]) for v in views.values()])
            print(n,arm,entries[arm]['faces'],flush=True)
        if size==512:
            # Upper-coverage check: deliberately overlay donor charts without any old-face deletion.
            m=o.io.read_triangle_mesh(entries['connected']['path'])
            orig=(np.asarray(m.vertices),np.asarray(m.triangles))
            for name,z in [('outside','extra'),('overlay','fuse')]:
                entries[name]=write_mesh(d/(name+'.ply'),[orig]+[grid_mesh(v,v[z]) for v in views.values()])
                print(n,name,entries[name]['faces'],flush=True)
            del m,orig
        del views
    io.put(d/'sealed.json',dict(scan=n,code=io.sha(Path(__file__)),bank=entries,
           source=io.sha(folder('R8')/'native'/k/'sealed.json'),seconds=time.monotonic()-t))
def seal(stage):
    root=folder('R8')
    assert stage.isalnum()
    path=root/('6F'+stage)/'frozen.json'
    if path.exists():raise FileExistsError(path)
    big={}
    for n in NS:
        k=f'scan{n}'
        rec=io.read(root/stage/k/'sealed.json')
        assert rec['scan']==n
        orig=parent8(n)
        for arm,v in rec['bank'].items():
            if arm in orig:assert v['sha']==orig[arm]['sha']
            io.verified(scoped(v['path']),v['sha'])
        big[k]=rec['bank']
        io.put(root/'controls'/k/'registered.json',io.read(folder('R6')/'controls'/k/'registered.json'))
    io.put(path,big)
    print('SEALED',stage,io.sha(path),sorted(big[k]),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['build','seal']);p.add_argument('--scan',type=int,choices=NS)
    p.add_argument('--stage',default='8A');a=p.parse_args()
    if a.mode=='build':run(a.scan)
    else:seal(a.stage)

