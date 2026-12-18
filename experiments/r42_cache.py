"""Reversible packing for per-evaluation scratch only. The immutable meshes, evaluation
records and traces remain untouched. Prove byte equality for every file before unlinking.
"""
from pathlib import Path
import argparse, os, numpy as np, torch, open3d as o, tempfile
from .r32_sources import DEV,folder,io,scoped
from . import r10_eval as ev, r42_serve as serve
from .r42_geo import root
from .dtueval_chunked import fingerprint

def regular(p,w):
    assert w in p.parents and p.resolve(strict=True)==p and p.is_file() and p.stat().st_nlink==1
    return p

def verify(n,key):
    assert n in DEV and key.replace('-','').isalnum()
    w=folder('W');d=root()/f'scan{n}'/key;mesh,out=serve.extended(n,key)
    assert out==d/'output' or (out==w/f'results/42A/dtu/scan{n}/K/output' and key=='K') or (
        out==w/f'results/42B/dtu/scan{n}/{key}/output' and key in ('Native','Corrected','Masked'))
    assert out.resolve()==out and w in out.parents and out not in mesh.parents
    info=io.read(regular(d/'region.json',w))
    for p,h in info['files'].items():io.verified(regular(d/p,w),h)
    trace=io.read(io.verified(regular(out/'dtueval-trace.json',w),info['trace']))
    met=io.read(io.verified(regular(out/'metrics.json',w),trace['metrics_sha256']))
    row=io.read(d/'verified.json')['row'];assert row['scan']==n and row['arm']==key
    assert row['trace_sha']==info['trace'] and row['mesh']==io.sha(mesh)==info['request']['mesh']
    assert met['inputs']==trace['inputs'] and met['inputs']['mesh']==row['mesh']
    assert met['inputs']['seed']==23 and met['inputs']['density_mm']==.2 and met['inputs']['scan']==n
    assert abs(row['keep']-met['chamfer_mm'])<1.e-9 and trace['adapter']['sampler']==io.sha(Path(ev.sf.__file__))
    stl=folder('R3')/f'data/dtu_mesh_eval/Points/stl/stl{n:03d}_total.ply'
    io.verified(stl,met['inputs']['truth'][stl.name])
    assert trace['mode']=='r10_prioritized_gpu'
    return d,mesh,out,stl,trace

def materialize(dest,n,m,stl,trace,compact,names):
    # Uses no GPU. RGB and the kept index mask are stored exactly, XYZ follow the original mesh.
    ply=dest/names[0];g=o.io.read_triangle_mesh(str(m));g.scale(1000.,center=(0.,0.,0.))
    assert o.io.write_triangle_mesh(str(ply),g)
    del g
    g=o.io.read_triangle_mesh(str(ply))
    samples=ev.sf.sample(np.asarray(g.vertices),np.asarray(g.triangles))
    del g
    assert len(samples)==trace['raw_sample_count']
    idx=np.arange(len(samples),dtype='i8');np.random.default_rng(23).shuffle(idx,axis=0)
    with np.load(compact,allow_pickle=False) as a:
        points=samples[idx[np.unpackbits(a['bits'],count=len(idx)).astype(bool)]]
        del samples,idx
        assert fingerprint(points)==trace['data_down']
        for key,path in zip(('d2s','s2d'),names[1:]):
            pc=o.geometry.PointCloud() if key=='d2s' else o.io.read_point_cloud(str(stl))
            if key=='d2s':pc.points=o.utility.Vector3dVector(points)
            else:pc.normals=o.utility.Vector3dVector()
            assert a[key].shape==(len(pc.points),3)
            pc.colors=o.utility.Vector3dVector(a[key].astype('f8')/255)
            assert o.io.write_point_cloud(str(dest/path),pc)
            del pc

def pack(n,key,undo=False):
    d,m,out,stl,trace=verify(n,key)
    names=['mesh-in-dtu-mm.ply',f'vis_{n:03d}_d2s.ply',f'vis_{n:03d}_s2d.ply']
    receipt=d/'scratch-pack.json';payload=d/'scratch-pack.npz'
    if receipt.exists():
        r=io.read(receipt);io.verified(payload,r['payload'])
        assert r['input']==io.sha(m) and r['region']==io.sha(d/'region.json')
        if undo:
            with tempfile.TemporaryDirectory(dir=d) as td:
                tmp=Path(td);materialize(tmp,n,m,stl,trace,payload,names)
                for name in names:io.verified(tmp/name,r['sha'][name])
                for name in names:
                    if (out/name).exists():io.verified(out/name,r['sha'][name])
                    else:os.link(tmp/name,out/name)
                print('UNPACK42',n,key,flush=True)
            return
    else:
        assert not undo
        paths=[regular(out/name,folder('W')) for name in names]
        digest={q.name:io.sha(q) for q in paths}
        g=o.io.read_triangle_mesh(str(paths[0]));samples=ev.sf.sample(np.asarray(g.vertices),np.asarray(g.triangles))
        del g
        assert len(samples)==trace['raw_sample_count']
        mask,_=ev.kernel(out/'native')
        sel=mask(ev.fast_shuffle(samples,np.random.default_rng(23)),.2)
        del samples
        colors=dict(bits=np.packbits(sel))
        for name,path in zip(('d2s','s2d'),paths[1:]):
            pc=o.io.read_point_cloud(str(path))
            assert pc.has_colors()
            colors[name]=np.rint(np.asarray(pc.colors)*255).astype('u1')
            del pc
        with tempfile.TemporaryDirectory(dir=d) as td:
            tmp=Path(td);f=tmp/payload.name
            np.savez_compressed(f,**colors)
            materialize(tmp,n,m,stl,trace,f,names)
            for name in names:io.verified(tmp/name,digest[name])
            if payload.exists():io.verified(payload,io.sha(f))
            else:os.link(f,payload)
            r=dict(sha=digest,input=io.sha(m),region=io.sha(d/'region.json'),payload=io.sha(payload),
               bytes=sum(q.stat().st_size for q in paths),compressed=payload.stat().st_size,code=io.sha(Path(__file__)))
            assert r['bytes']>r['compressed']
            io.put(receipt,r)
    assert r==io.read(receipt);io.verified(payload,r['payload'])
    released=0
    for name in names:
        path=out/name
        if path.exists():
            regular(path,folder('W'));io.verified(path,r['sha'][name]);released+=path.stat().st_size
            path.unlink()
    if released:print('PACK42',n,key,released,r['compressed'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--scan',nargs='+',required=True,type=int,choices=DEV)
    a.add_argument('--arms',nargs='+',required=True)
    a.add_argument('--undo',action='store_true')
    opt=a.parse_args();assert __debug__;torch.set_num_threads(2)
    for n in opt.scan:
        for key in opt.arms:
            if (root()/f'scan{n}'/key/'region.json').exists():pack(n,key,opt.undo)
