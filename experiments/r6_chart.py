"""One compact 4 by 4 normal mode per connected, measured chart.

Attach Gaussian centres barycentrically to the same piecewise-linear surface
written to disk. Transport both tangents through the exact face differential,
then orthogonalize in first-axis order and preserve the transported area.
This is a restricted local chart, not an unrestricted covariance fit.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from . import real_anchor_surface as io
from .r5_shared_chart import compact_basis


MAX_OFFSET=.002
HALF_WIDTH=.008
NORMAL_COS=.80
SLAB=.002
N_THREADS=2
CAP=.002
RATE=2.0e-5


def unit(x):
    return x/np.maximum(1.e-15,np.linalg.norm(x,axis=-1,keepdims=True))


def incidence(tri,nv):
    from scipy.sparse import csr_matrix
    row=tri.ravel()
    col=np.repeat(np.arange(len(tri),dtype=np.int32),3)
    return csr_matrix((np.ones(len(row),np.int8),(row,col)),shape=(nv,len(tri)))


def bind_charts(vert,tri,fids,points,disk_axes,score,normal,inc):
    """Flood a connected fan only through edges inside the seed's measured slab.
    Lock its rim and all vertices incident on a surface with another normal.
    """
    owner=np.full(len(vert),-1,np.int32)
    coefficient=np.zeros(len(vert),np.float64)
    fields=[]
    for i in np.argsort(-score,kind="stable"):
        seed=int(fids[i])
        if (owner[tri[seed]]>=0).any():
            continue
        axis=normal[seed]
        u=disk_axes[i,0]-axis*(axis@disk_axes[i,0])
        if np.linalg.norm(u)<1.e-6:
            continue
        u=unit(u)
        basis=np.stack((u,np.cross(axis,u),axis),axis=1)
        near=tri[seed]
        pool=near
        centre=points[i]
        # Grow by faces incident to current vertices. A new triangle must
        # share an edge rather than merely touching a participating vertex.
        for _ in range(12):
            touched=np.unique(inc[pool].indices)
            faces=tri[touched]
            keep=(np.abs(normal[touched]@axis)>=NORMAL_COS)&(np.isin(faces,pool).sum(1)>=2)
            candidates=np.unique(faces[keep])
            delta=(vert[candidates]-centre)@basis
            good=((np.abs(delta[:,:2])<=HALF_WIDTH).all(1)&(np.abs(delta[:,2])<=SLAB)&(owner[candidates]<0))
            grown=np.union1d(pool,candidates[good])
            if len(grown)==len(pool):
                break
            pool=grown
        touching=np.unique(inc[pool].indices)
        border=(~np.isin(tri[touching],pool).all(1))|(np.abs(normal[touching]@axis)<NORMAL_COS)
        active=np.setdiff1d(pool,tri[touching[border]].ravel())
        if not len(active) or not np.isin(near,active).any():
            continue
        delta=(vert[active]-centre)@basis
        uv=delta[:,:2]/(2*HALF_WIDTH)+.5
        # Project the constant 16-vector through the compact basis.
        weight=compact_basis(uv)[0].sum(1)
        if not (weight[np.isin(active,near)]>.05).any():
            continue
        owner[active]=len(fields)
        coefficient[active]=weight
        fields.append(axis)
    return owner,coefficient,np.asarray(fields).reshape(-1,3)


def qmul(q,r):
    a,u=q[:,:1],q[:,1:]
    b,v=r[:,:1],r[:,1:]
    return torch.cat((a*b-(u*v).sum(1,keepdim=True),a*v+b*u+torch.cross(u,v,dim=1)),1)


def transport(q,axes,stretch):
    """stretch holds the two transported, unscaled tangent directions."""
    u=F.normalize(stretch[:,0],dim=1)
    n=torch.cross(stretch[:,0],stretch[:,1],dim=1)
    v=torch.cross(F.normalize(n,dim=1),u,dim=1)
    triad=torch.stack((u,v,F.normalize(n,dim=1)),1)
    # Relative rotation is close to identity for an admissible compact move.
    mat=triad.transpose(1,2).bmm(axes)
    rel=torch.stack((1+mat[:,0,0]+mat[:,1,1]+mat[:,2,2],mat[:,2,1]-mat[:,1,2],
                     mat[:,0,2]-mat[:,2,0],mat[:,1,0]-mat[:,0,1]),1)
    s1=stretch[:,0].norm(dim=1).clamp_min(1e-8)
    s2=n.norm(dim=1).clamp_min(1e-8)/s1
    return qmul(F.normalize(rel,dim=1),q),torch.stack((s1,s2),1).log()


class Chart:
    @torch.no_grad()
    def __init__(self,run,ids):
        import open3d as o3d
        from utils.general_utils import build_rotation
        self.out=run.out
        self.parent=run.cfg.parent_mesh
        self.mode=run.mode
        self.mesh,scene=io.mesh_scene(self.parent,N_THREADS)
        self.vertices=np.asarray(self.mesh.vertices).copy()
        self.tri=np.asarray(self.mesh.triangles)
        self.book={}
        for cid,view in run.data.items():
            uv=view["anchor_uv"]
            rays=io.raw_rays(view,uv[np.isfinite(uv).all(1)])
            before,face,_=io.cast(scene,rays,N_THREADS)
            self.book[cid]=(rays,before,face)
        if self.mode in ("area","split","conflict"):
            from .r6_split import split_rows
            ids=split_rows(run,ids,scene)
        g=run.gaussians
        xyz=g._xyz[ids].cpu().numpy()
        axes=build_rotation(g._rotation[ids]).transpose(1,2)
        rot=axes.cpu().numpy()
        samples=scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(xyz,np.float32)),
                                             nthreads=N_THREADS) if len(xyz) else None
        points=samples["points"].numpy() if samples is not None else np.empty((0,3))
        faces=samples["primitive_ids"].numpy().astype(int) if samples is not None else np.empty(0,int)
        del scene
        v,t=self.vertices,self.tri
        normal=unit(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]))
        offset=np.linalg.norm(xyz-points,axis=1)
        align=np.abs((rot[:,2]*normal[faces]).sum(1))
        preliminary=np.flatnonzero((offset<=MAX_OFFSET)&(align>=NORMAL_COS))
        score=run.records["repair_grad"][preliminary]
        inc=incidence(t,len(v))
        owner,weight,fields=bind_charts(v,t,faces[preliminary],points[preliminary],rot[preliminary],
                                        score,normal,inc)
        face=t[faces[preliminary]]
        label=owner[face]
        chosen=label.max(1)
        one_field=(chosen>=0)&((label<0)|(label==chosen[:,None])).all(1)
        candidates=preliminary[one_field]
        face=face[one_field]
        patch=chosen[one_field]
        # Linear interpolation on the parent face, with a 3D gradient in
        # its tangent plane. Reject ill-conditioned support at this stage.
        tri_xyz=v[face]
        edges=tri_xyz[:,1:]-tri_xyz[:,:1]
        pinv=np.linalg.pinv(edges,rcond=1.e-8)
        grad=(pinv@(weight[face[:,1:]]-weight[face[:,:1]])[:,:,None]).squeeze(2)
        phi=weight[face[:,0]]+((points[candidates]-tri_xyz[:,0])*grad).sum(1)
        good=(phi>.01)&(phi<=1.0001)&(np.linalg.norm(grad,axis=1)*CAP<.65)
        ix=candidates[good]
        patch=patch[good]
        used=np.unique(patch)
        self.vid=np.flatnonzero(np.isin(owner,used))
        self.labels=owner[self.vid]
        self.direction=fields[self.labels]*weight[self.vid,None]
        self.incident=np.unique(inc[self.vid].indices)
        self.faces=self.tri[self.incident]
        self.rows=ids[torch.as_tensor(ix,device=ids.device,dtype=torch.long)]
        self.xyz=g._xyz[self.rows].detach().clone()
        self.quat=g._rotation[self.rows].detach().clone()
        self.scale=g._scaling[self.rows].detach().clone()
        self.axes=axes[torch.as_tensor(ix,device=ids.device,dtype=torch.long)]
        tensor=lambda x: torch.as_tensor(x,dtype=self.xyz.dtype,device=ids.device)
        self.assigned=torch.as_tensor(patch,dtype=torch.long,device=ids.device)
        self.axis=tensor(fields[patch])
        self.phi=tensor(phi[good,None])
        self.slope=(self.axes[:,:2]*tensor(grad[good])[:,None,:]).sum(2,keepdim=True)
        self.q=torch.zeros(len(fields),device=ids.device,dtype=self.xyz.dtype,requires_grad=True)
        self.optimizer=torch.optim.Adam([self.q],lr=RATE)
        self.refq,self.refs=transport(self.quat,self.axes,self.axes[:,:2])
        run.records.update(chart_rows=self.rows.cpu().numpy(),chart_parent_face=faces[ix],chart_id=patch,
                           chart_phi=phi[good],chart_grad=grad[good],chart_axis=fields,chart_vertex=self.vid,
                           chart_vertex_id=self.labels,chart_vertex_direction=self.direction,
                           association_offset=offset[ix],association_normal=align[ix])
        run.scopestats.update(charts=len(used),near_associated=len(preliminary),bound_rows=len(ix),
                              chart_vertices=len(self.vid),incident_faces=len(self.faces),
                              shape_policy=dict(centre_m=CAP,offset_m=MAX_OFFSET,slab_m=SLAB,
                                                half_width_m=HALF_WIDTH,cos=NORMAL_COS,rate=RATE,
                                                rank=1,parameterization="compact 4x4 normal mode and locked rim"))
        print("R6 binding",len(used),"charts",len(ix),"surfels",len(self.vid),"vertices",flush=True)

    def values(self,scale):
        delta=self.q[self.assigned,None]*scale*self.axis
        tangents=self.axes[:,:2]+self.slope*delta[:,None]
        rotation,stretch=transport(self.quat,self.axes,tangents)
        return (self.xyz+self.phi*delta,self.quat+(rotation-self.refq),self.scale+(stretch-self.refs))

    @torch.no_grad()
    def apply(self,g,scale):
        for param,new in zip((g._xyz,g._rotation,g._scaling),self.values(scale)):
            param[self.rows]=new

    @torch.no_grad()
    def step(self,g):
        with torch.enable_grad():
            values=self.values(1.)
            gradients=[p.grad[self.rows] if p.grad is not None else torch.zeros_like(v)
                       for p,v in zip((g._xyz,g._rotation,g._scaling),values)]
            self.optimizer.zero_grad(set_to_none=True)
            self.q.grad=torch.autograd.grad(values,self.q,grad_outputs=gradients)[0]
            if not torch.isfinite(self.q.grad).all():
                raise RuntimeError("Invalid chart gradient")
            self.optimizer.step()
        self.q.clamp_(-CAP,CAP)
        self.apply(g,1.)

    def state(self):
        return dict(control=self.q.detach(),optimizer=self.optimizer.state_dict())

    @torch.no_grad()
    def export(self,name,scale,guard=False):
        import open3d as o3d
        dest=self.out/name
        q=self.q.detach().cpu().numpy()*scale
        moved=self.direction*q[self.labels,None]
        v=np.asarray(self.mesh.vertices)
        v[self.vid]=self.vertices[self.vid]+moved
        def crossed(a):
            f=a[self.faces]
            return np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])
        before,after=crossed(self.vertices),crossed(v)
        area=np.linalg.norm(before,axis=1)*.5
        flips=int(((before*after).sum(1)<=0).sum())
        moved_face=np.any(v[self.faces]!=self.vertices[self.faces],axis=(1,2))
        stats=dict(scale=scale,flips=flips,changed_faces=int(moved_face.sum()),
                   area_mm2=float(area[moved_face].sum()*1.e6),
                   max_shift_m=float(np.linalg.norm(moved,axis=1).max(initial=0)))
        if not stats["changed_faces"]:
            import shutil
            shutil.copyfile(self.parent,dest)
        elif not o3d.io.write_triangle_mesh(str(dest),self.mesh,write_vertex_normals=False):
            raise IOError("Cannot write shared mesh")
        io.npz_atomic(self.out/(name+".controls.npz"),controls=q)
        if guard:
            mesh,scene=io.mesh_scene(dest,N_THREADS)
            if not np.array_equal(self.tri,np.asarray(mesh.triangles)):
                raise RuntimeError("Shared exporter changed topology")
            for cid,(rays,z,face) in self.book.items():
                new,f,_=io.cast(scene,rays,N_THREADS)
                diff=np.isfinite(new)!=np.isfinite(z)
                drift=np.where(np.isfinite(z)&np.isfinite(new),np.abs(new-z),0.)
                stats[str(cid)]=dict(anchors=len(z),hit_changed=int(diff.sum()),
                   pinned_motion=int((drift>.0002).sum()),changed_identity=int((face!=f).sum()),
                   max_motion_m=float(drift.max(initial=0.)))
            stats["passes_guards"]=bool(not flips and stats["changed_faces"] and all(
                 not stats[str(cid)]["hit_changed"] and not stats[str(cid)]["pinned_motion"] for cid in self.book))
        io.put(self.out/(name+".json"),stats)
        return stats
