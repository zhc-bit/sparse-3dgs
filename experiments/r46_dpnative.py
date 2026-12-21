"""46P. Author's native TSDF at its own training scale, converted to K's metre coordinate frame.
Only the three source images are visible. Use a private working directory for all mesh-writer side effects.
"""
from . import r46_dptrain as T
from .r46_dptrain import Path,rec,I,C,P,HOME,SIX,IDS,torch,os,shutil,np,time,sys,argparse
from unittest.mock import patch
import ast
def folder(n,arm,t):
    assert n in SIX and arm in T.CAL and t.isalnum()
    return rec.checked(HOME/"native"/t/f"scan{n}"/arm)
def cli(n,m):
    k=4 if n in (55,63,97) else 1
    return ["--model_path",str(m),"--dataset_name","DTU","--sfm_type","mast3r_sfm","--iteration",str(T.ITER),
            "--skip_test","--skip_train","--num_cluster",str(k),"--voxel_size","0.002"]
def pin(path,src,dst):
    # Original entry point reads its own argparse Namespace. Permit only the flat literal created by the verified trainer.
    val=ast.parse((path/"cfg_args").read_text(),mode="eval").body
    assert isinstance(val,ast.Call) and isinstance(val.func,ast.Name) and val.func.id=="Namespace" and not val.args
    assert all(x.arg and x.arg.isidentifier() for x in val.keywords)
    d={x.arg:ast.literal_eval(x.value) for x in val.keywords}
    assert len(d)==len(val.keywords) and d["source_path"]==str(src) and d["model_path"]==str(path)
    assert d["iterations"]==10000 and d["resolution"]==2 and d["sh_degree"]==2 and not d["eval"]
    with rec.produce(dst/"cfg_args") as f:f.write((path/"cfg_args").read_bytes())
    code=rec.checked(path/T.POINT);file=rec.checked(dst/T.POINT)
    file.parent.mkdir(parents=True);os.link(code,file)
    assert file.is_file() and code.samefile(file)
    return d
def export(n,arm,t,tag,h):
    root=T.entry(arm)
    tr,state,src,m=T.verify(n,t,arm,h)
    d=folder(n,arm,tag);out=d/"model";args=cli(n,out)
    req=dict(scan=n,arm=arm,model=h,train=t,tag=tag,args=args,cal=T.CAL[arm],script=rec.sha(Path(__file__)),
          unit=m["unit"],origin=m["origin"],source=rec.sha(src/"verified.json"))
    T.work(d);rec.put(d/"request.json",req)
    cfg=pin(tr/"model",src,out)
    from scene import Scene
    from .r7_mesh import write_mesh
    import open3d as o
    init=Scene.__init__;audit=[]
    def observe(s,a,g,*v,**kw):
        assert a.model_path==str(out) and a.source_path==str(src) and a.sfm_type=="mast3r_sfm"
        assert a.resolution==2 and a.iteration==10000 and a.voxel_size==.002
        init(s,a,g,*v,**kw)
        assert s.loaded_iter==10000 and len(s.getTestCameras())==0 and len(s.getTrainCameras())==3
        assert not torch.backends.cuda.matmul.allow_tf32
        for c in s.getTrainCameras():
            i=IDS.index(int(c.image_name));k=np.asarray(m["K"][i]);e=np.asarray(m["unitE"][i])
            k[:2,2]+=.5;k[:2]/=2;k[:2,2]-=.5
            audit.append([int(c.image_name),*C.axis(c,k,e,arm=="DPP")])
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
    old=sys.stdout
    try:
        with patch.object(Scene,"__init__",observe):
            P.invoke(root/"render_and_mesh_extract.py",args)
    finally:sys.stdout=old
    torch.cuda.synchronize();dt=time.monotonic()-start
    assert sorted(x[0] for x in audit)==list(IDS)
    rec.match(out/T.POINT,state["files"]["model/"+T.POINT]);rec.verify(tr)
    folder0=out/"train/ours_10000";native=folder0/"fuse_post.ply";plain=folder0/"fuse.ply"
    mesh=o.io.read_triangle_mesh(str(native));u=np.asarray(mesh.vertices);tri=np.asarray(mesh.triangles)
    assert np.isfinite(u).all() and len(tri)>0
    x=u*float(m["unit"])+np.array(m["origin"])[None]
    inv=float(abs(((x-np.array(m["origin"])[None])/float(m["unit"]))-u).max());assert inv<1.e-10
    desc=write_mesh(d/"surface.ply",[(x,tri)])
    test=o.io.read_triangle_mesh(str(d/"surface.ply"))
    assert np.array_equal(np.asarray(test.triangles),tri) and np.array_equal(np.asarray(test.vertices),x)
    rec.put(d/"audit.json",dict(cameras=audit,max_inverse=inv,mesh=desc))
    rec.seal(d,req,[d/"request.json",d/"audit.json",d/"surface.ply",plain,native,out/"cfg_args",out/T.POINT],
             seconds=dt,peak=torch.cuda.max_memory_allocated(),mesh=desc)
    rec.verify(d,req)
    print("DP_NATIVE",arm,n,rec.sha(d/"verified.json"),len(x),len(tri),round(dt,3),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scan",type=int,choices=SIX);p.add_argument("arm",choices=T.CAL)
    p.add_argument("train");p.add_argument("tag");p.add_argument("pin")
    x=p.parse_args();assert __debug__
    export(x.scan,x.arm,x.train,x.tag,x.pin)
