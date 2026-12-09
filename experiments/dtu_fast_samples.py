"""Vectorize identical per-face patterns and evaluate the seed-23 greedy radius rule in original order."""
import argparse
import ctypes as C
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np

from e1.io import read_json,sha
from .candidate_track_replay import ident
from .heldout_surface_truth import atomic_json


def pattern(nx,ny,block=100000):
    if nx==0 or ny==0:return
    total=(nx+1)*(ny+1)
    for j in range(0,total,block):
        i=np.arange(j,min(j+block,total),dtype=np.int64)
        x=(i//(ny+1)+.5)/nx;y=(i%(ny+1)+.5)/ny
        take=x+y<1
        if take.any():yield x[take],y[take]


def sample(vertices,faces):
    tri=vertices[faces];a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0]
    ar=np.linalg.norm(np.cross(a,b),axis=1);use=ar>0
    if not use.any():raise ValueError("No positive-area triangle")
    origin=tri[use,0];a=a[use];b=b[use]
    la=np.linalg.norm(a,axis=1);lb=np.linalg.norm(b,axis=1)
    spacing=.2*np.sqrt(la*lb/ar[use])
    bins=np.column_stack((np.floor(la/spacing),np.floor(lb/spacing))).astype(np.int64)
    pairs,inverse=np.unique(bins,axis=0,return_inverse=True);inverse=inverse.reshape(-1)
    lengths=np.array([sum(len(x) for x,_ in pattern(int(nx),int(ny))) for nx,ny in pairs],dtype=np.int64)
    offsets=len(vertices)+np.r_[0,np.cumsum(lengths[inverse])]
    output=np.empty((int(offsets[-1]),3),np.float64);output[:len(vertices)]=vertices
    order=np.argsort(inverse,kind="stable");stops=np.r_[0,np.cumsum(np.bincount(inverse))]
    for k,(nx,ny) in enumerate(pairs):
        if not lengths[k]:continue
        ids=order[stops[k]:stops[k+1]];written=0
        for x,y in pattern(int(nx),int(ny)):
            width=len(x);batch=max(1,100000//width);local=np.arange(width)
            for j in range(0,len(ids),batch):
                m=ids[j:j+batch]
                data=a[m,None,:]*x[None,:,None]+b[m,None,:]*y[None,:,None]+origin[m,None,:]
                output[offsets[m,None]+written+local]=data
            written+=width
        if written!=lengths[k]:raise ValueError("Changed sampling grid")
    return output


GREEDY=r"""
#include <cmath>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <algorithm>
struct Key {int64_t x,y,z; bool operator==(const Key& a)const {return x==a.x&&y==a.y&&z==a.z;}};
struct Hash {size_t operator()(const Key& k)const {
    return uint64_t(k.x)*11400714819323198485ull ^ uint64_t(k.y)*14029467366897019727ull ^ uint64_t(k.z)*1609587929392839161ull;
}};
extern "C" int64_t greedy(const double* data,int64_t n,double r,unsigned char* keep) {
  try {
    std::unordered_map<Key,std::vector<int64_t>,Hash> grid;
    grid.reserve(std::min<int64_t>(n/4+1,1000000));int64_t retained=0;
    for(int64_t i=0;i<n;i++){
      const double* p=data+3*i;
      Key k={(int64_t)std::floor(p[0]/r),(int64_t)std::floor(p[1]/r),(int64_t)std::floor(p[2]/r)};
      bool accepted=true;
      for(int dx=-1;dx<=1&&accepted;dx++)for(int dy=-1;dy<=1&&accepted;dy++)for(int dz=-1;dz<=1&&accepted;dz++){
        auto it=grid.find(Key{k.x+dx,k.y+dy,k.z+dz});
        if(it==grid.end())continue;
        for(auto j : it->second){
          const double* q=data+3*j;double x=p[0]-q[0],y=p[1]-q[1],z=p[2]-q[2];
          if((x*x+y*y)+z*z<=r*r){accepted=false;break;}
        }
      }
      keep[i]=accepted;
      if(accepted){grid[k].push_back(i);retained++;}
    }
    return retained;
  } catch (...) {return -1;}
}
"""


def thin(data,folder):
    data=np.ascontiguousarray(data,np.float64)
    if not np.isfinite(data).all() or abs(data).max()>1e10:raise ValueError("Invalid millimetre coordinates")
    compiler=shutil.which("c++") or shutil.which("g++")
    if compiler is None:raise RuntimeError("Install or select an existing C++ compiler")
    key=hashlib.sha256(GREEDY.encode()+subprocess.check_output([compiler,"--version"])).hexdigest()
    dest=folder/key;dest.mkdir(parents=True,exist_ok=True);shared=dest/"greedy.so"
    if not shared.exists():
        with TemporaryDirectory(dir=dest) as tmp:
            src=Path(tmp)/"greedy.cc";obj=Path(tmp)/"greedy.so";src.write_text(GREEDY,encoding="ascii")
            subprocess.run([compiler,"-std=c++11","-O3","-ffp-contract=off","-fPIC","-shared",str(src),"-o",str(obj)],check=True)
            os.replace(obj,shared)
    fn=C.CDLL(str(shared.resolve())).greedy
    fn.argtypes=[C.c_void_p,C.c_int64,C.c_double,C.c_void_p];fn.restype=C.c_int64
    mask=np.empty(len(data),np.uint8)
    count=fn(data.ctypes.data,len(data),.2,mask.ctypes.data)
    if count<0 or count!=int(mask.sum()):raise RuntimeError("Radius index failed")
    return mask.astype(bool),key


def get(mesh,root,o3d):
    identity=dict(mesh=sha(mesh),source=sha(__file__),numpy=np.__version__,open3d=o3d.__version__,seed=23,density_mm=.2)
    d=root/ident(identity)[:16];d.mkdir(parents=True,exist_ok=True)
    rec=d/"samples.json";dst=d/"data_down.npy"
    if not rec.is_file():
        times={};t=perf_counter()
        g=o3d.io.read_triangle_mesh(str(mesh));g.scale(1000.,center=(0.,0.,0.))
        with TemporaryDirectory(dir=d) as tmp:
            mm=Path(tmp)/"scaled.ply"
            if not o3d.io.write_triangle_mesh(str(mm),g):raise OSError("Could not serialize the official millimetre conversion")
            geom=o3d.io.read_triangle_mesh(str(mm))
        pts=sample(np.asarray(geom.vertices),np.asarray(geom.triangles))
        times["sample_s"]=perf_counter()-t;t=perf_counter()
        np.random.default_rng(23).shuffle(pts,axis=0);times["shuffle_s"]=perf_counter()-t;t=perf_counter()
        mask,compiler=thin(pts,root/"greedy-binaries");down=pts[mask];times["greedy_s"]=perf_counter()-t
        with NamedTemporaryFile(dir=d,delete=False) as f:
            name=f.name;np.save(f,down,allow_pickle=False)
        os.replace(name,dst)
        atomic_json(rec,dict(identity=identity,down_sha=sha(dst),before=len(pts),after=len(down),compiler_key=compiler,timings=times))
    record=read_json(rec)
    if record["identity"]!=identity or record["down_sha"]!=sha(dst):raise ValueError("Changed sample cache")
    print("SAMPLE",mesh,(record["before"],record["after"]),record["timings"],flush=True)
    return np.load(dst,mmap_mode="r",allow_pickle=False),dict(source="fast_samples",record_sha=sha(rec),down_sha=record["down_sha"])


def main():
    import open3d as o3d
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--scan",type=int,required=True)
    for f in ("mesh","out","reference"):p.add_argument("--"+f,type=Path,required=True)
    a=p.parse_args();metrics=read_json(a.reference/"metrics.json")
    if metrics["inputs"]["mesh"]!=sha(a.mesh) or metrics["inputs"]["scan"]!=a.scan:
        raise ValueError("Different authoritative mesh or scene")
    data,source=get(a.mesh,a.out/"samples",o3d);file=a.reference/f"vis_{a.scan:03d}_d2s.ply"
    official=np.asarray(o3d.io.read_point_cloud(str(file)).points).copy()
    same=len(data)==metrics["surface_samples_down"]==len(official) and np.array_equal(data,official)
    record=dict(auxiliary=source,mesh=metrics["inputs"]["mesh"],official_sha=sha(a.reference/"metrics.json"),
                vis_sha=sha(file),official_retained=len(official),auxiliary_retained=len(data),ordered_identical=same)
    out=a.out/"sample-checks"/ident(record)[:16]/"sample-check.json";atomic_json(out,record)
    print("SAMPLE CHECK",out,"identical",same,len(official),len(data),flush=True)
    if not same:raise SystemExit(2)

if __name__=="__main__":main()
