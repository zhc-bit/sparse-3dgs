"""46P DPP. Reproducible off-axis interface to hanl2010/DP-GS dc1ce835.
For research or education only. Preserve the original licenses, notices and source for all adaptations.
The original checkout and the DPO extension remain read only. No changes to loss weights or training schedule.
"""
import re,json,hashlib,shutil,os
from pathlib import Path
S="submodules/diff-plane-rasterization/"
def changes():
    return {
    S+"rasterize_points.h":[("const float tan_fovy,","const float tan_fovy, const float cx, const float cy,",2)],
    S+"rasterize_points.cu":[("const float tan_fovy,","const float tan_fovy, const float cx, const float cy,",2),
        ("\ttan_fovy,","\ttan_fovy, cx, cy,",1),("\t  tan_fovy,","\t  tan_fovy, cx, cy,",1)],
    S+"cuda_rasterizer/rasterizer.h":[("const float tan_fovx, float tan_fovy,","const float tan_fovx, float tan_fovy, float cx, float cy,",2)],
    S+"cuda_rasterizer/rasterizer_impl.cu":[("const float tan_fovx, float tan_fovy,","const float tan_fovx, float tan_fovy, float cx, float cy,",2),
        ("float(width*0.5f), float(height*0.5f),","cx, cy,",1),
        ("focal_x, focal_y,\n\t\tbackground,","focal_x, focal_y, cx, cy,\n\t\tbackground,",1)],
    S+"cuda_rasterizer/backward.h":[("float fx, float fy,","float fx, float fy, float cx, float cy,",1)],
    S+"cuda_rasterizer/backward.cu":[("float fx, float fy,","float fx, float fy, float cx, float cy,",2),
        ("(pixf.x - W * 0.5) / fx, (pixf.y - H * 0.5) / fy","(pixf.x - cx) / fx, (pixf.y - cy) / fy",1),
        ("\t\tfx, fy,","\t\tfx, fy, cx, cy,",1)],
    S+"diff_plane_rasterization/__init__.py":[("tanfovy : float","tanfovy : float\n    cx : float\n    cy : float",1),
        ("raster_settings.tanfovy,","raster_settings.tanfovy, raster_settings.cx, raster_settings.cy,",2)],
    "gaussian_renderer/__init__.py":[("tanfovy=tanfovy,","tanfovy=tanfovy,\n            cx=float(viewpoint_camera.Cx), cy=float(viewpoint_camera.Cy),",1)],
    "scene/dataset_readers.py":[("    fy: float\n","    fy: float\n    cx: float\n    cy: float\n",1),
        ("fx=focal_length_x, fy=focal_length_y)","fx=focal_length_x, fy=focal_length_y, cx=float(intr.params[2]), cy=float(intr.params[3]))",1)],
    "utils/camera_utils.py":[("image_width=resolution[0], image_height=resolution[1],","image_width=resolution[0], image_height=resolution[1],\n                  principal=(cam_info.cx*resolution[0]/cam_info.width-0.5, cam_info.cy*resolution[1]/cam_info.height-0.5),",1)],
    "scene/cameras.py":[('preload_img=True, data_device = "cuda"','preload_img=True, data_device = "cuda", principal=None',1),
        ("self.Cy = 0.5 * self.image_height","self.Cy = 0.5 * self.image_height\n        if principal is not None: self.Cx,self.Cy=principal",1),
        ("        self.full_proj_transform = (self.world_view_transform.unsqueeze(0)","        if principal is not None:\n            self.projection_matrix[2,0]=2*(self.Cx+0.5)/self.image_width-1\n            self.projection_matrix[2,1]=2*(self.Cy+0.5)/self.image_height-1\n        self.full_proj_transform = (self.world_view_transform.unsqueeze(0)",1)],
    "utils/graphics_utils.py":[("pos[:, :, 0] = x_range + 0.5","pos[:, :, 0] = x_range",1),
        ("pos[:, :, 1] = y_range + 0.5","pos[:, :, 1] = y_range",1)],
    "utils/mesh_utils.py":[("cx = viewpoint_cam.image_width/2,","cx = viewpoint_cam.Cx,",1),
        ("cy = viewpoint_cam.image_height/2,","cy = viewpoint_cam.Cy,",1)]
    }
def transform(src):
    edits={}
    for name,ops in changes().items():
        s=(src/name).read_text(encoding="utf8")
        for old,new,count in ops:
            if s.count(old)!=count:raise RuntimeError((name,old,s.count(old),count))
            s=s.replace(old,new)
        if name.endswith(".py"):compile(s,name,"exec")
        edits[name]=s
    return edits
def build():
    from . import r46_dpinputs as I
    assert __debug__;src=I.SRC;rec=I.rec
    d=rec.checked(I.W/"external/dp-center1")
    I.external(True);edits=transform(src)
    f=I.HOME/"center1"
    q=dict(commit=I.CODE,tree=I.TREE,script=rec.sha(Path(__file__)))
    if not d.exists():
        d.mkdir()
        for name in ["gaussian_renderer","scene","utils","arguments",S.rstrip("/")]:
            shutil.copytree(src/name,d/name)
        for name in ["train.py","render_and_mesh_extract.py","LICENSE.md","requirements.txt"]:
            shutil.copyfile(src/name,d/name)
        for name,s in edits.items():
            assert rec.sha(d/name)==rec.sha(src/name)
            (d/name).write_bytes(s.encode())
        rec.put(f/"differences.json",dict(edits=changes(),description="OpenCV centre in rays and TSDF. Add half pixel only for NDC and COLMAP."))
        rec.put(f/"request.json",q)
        files={str(z.relative_to(d)):rec.sha(z) for z in d.rglob("*") if z.is_file()}
        rec.put(f/"tree.json",files)
        rec.seal(f,q,[f/"differences.json",f/"tree.json",f/"request.json"])
    rec.verify(f,q)
    for name,h in rec.read(f/"tree.json").items():
        rec.match(d/name,h)
        if name in edits:assert (d/name).read_bytes()==edits[name].encode()
        else:assert rec.sha(src/name)==h
    print("DP_PATCH",len(edits),rec.sha(f/"verified.json"),flush=True)
if __name__=="__main__":build()
