"""8D1. Input-only check: intersect-all versus cast, tie cases and conservative restore."""
import argparse, time
from pathlib import Path
import numpy as np
from .r8_blocks import sensors,hits,emit
from .r7_mesh import folder,NS,scoped
from .r8_chart import parent8
from . import real_anchor_surface as io

def tri(s):
    return io.mesh_scene(io.verified(scoped(s['path']),s['sha']),2)
def cast(S,R):
    z,f,_=io.cast(S,R,2)
    return z*1000.,f
def broken(old,new,z,st):
    lost=np.isfinite(old)&~np.isfinite(new)
    hurt=(st>0)&(np.abs(z-old)<=5)&(~np.isfinite(new)|(np.abs(z-new)>5))
    return lost,hurt
def compare_lists(d,name,source,final,idx,ray,oldz,newz,oldf,newf,rm,wanted):
    # Reindexing leaves the coordinates and winding untouched. A CUDA renderer is not used.
    sel=ray[idx]
    ri,face,z=hits(source,sel)
    live=~rm[face]
    predicted=np.full(len(idx),np.inf)
    np.minimum.at(predicted,ri[live],z[live])
    ri2,face2,z2=hits(final,sel)
    fresh=np.full(len(idx),np.inf);np.minimum.at(fresh,ri2,z2)
    nid=np.full(len(idx),-1,dtype='i8')
    valid=newf[idx]>=0
    nid[valid]=np.flatnonzero(~rm)[newf[idx][valid]]
    visible=np.bincount(ri[face==nid[ri]],minlength=len(idx))>0
    w=wanted[idx]
    records=dict(affected=len(idx),post_closer=int((newz[idx]<w-.1).sum()),post_farther=int((newz[idx]>w+.1).sum()),
          post_miss=int((~valid).sum()),post_face_absent_from_list=int((valid&~visible).sum()),
          post_list_cast_disagree=int((valid&(np.abs(fresh-newz[idx])>.1)).sum()),
          deletion_predicted=int((np.abs(predicted-w)<=.1).sum()))
    io.npz_atomic(d/(name+'-replay.npz'),idx=idx,source_z=oldz[idx],source_f=oldf[idx],target=w,post_z=newz[idx],
         post_f=nid,before_ids=ri,before_face=face,before_z=z,after_ids=ri2,after_face=face2,after_z=z2,previous=predicted)
    return records
def repair(n):
    t=time.monotonic(); root=folder('R8');k=f'scan{n}'
    d=root/'8D1'/k;d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    lib=root/'6F8B/frozen.json';base=io.read(lib)[k]
    b=root/'8B'/k;rec=io.read(b/'sealed.json');assert rec['bank']==base
    bank=parent8(n);ray,target,st=sensors(n);reports={}
    for p,orig in [('con','connected'),('ov','overlay')]:
        bank[orig]=base[orig]
        parent,ps=tri(base[orig]);x,t0=np.asarray(parent.vertices),np.asarray(parent.triangles)
        oz,of=cast(ps,ray)
        with np.load(io.verified(b/(p+'-chains.npz'),rec['stats'][p]['file'])) as h:
            tasks=h['task_rays'];w=h['witness_depth']
        for kind in ['closure','union']:
            name=p+'_'+kind;bank[name]=base[name]
            record=rec['stats'][p]['solvers'][kind]
            with np.load(io.verified(b/(name+'-selection.npz'),record['selection'])) as q:
                rm=np.zeros(len(t0),bool);rm[q['removed']]=True
                done=q['tasks_done'];expect=tasks[done];old_verified=q['verified']
            m,S=tri(base[name])
            # Check all surviving face coordinates and vertex order before attributing numeric faults.
            f1=np.asarray(m.triangles);x1=np.asarray(m.vertices)
            oldidx=np.flatnonzero(~rm)
            assert len(f1)==len(oldidx)
            for start in range(0,len(f1),100000):
                sl=slice(start,start+100000)
                assert np.array_equal(x[t0[oldidx[sl]]],x1[f1[sl]])
            nz,nf=cast(S,ray)
            wanted=np.full(len(ray),np.nan);wanted[expect]=w[done]
            ok=np.abs(nz[expect]-w[done])<=.1
            holes,hurt=broken(oz,nz,target,st)
            ids=np.union1d(expect[~ok],np.flatnonzero(holes|hurt))
            stat=dict(promised=len(done),replayed=int(ok.sum()),miss=int((~ok).sum()),holes=int(holes.sum()),hurt=int(hurt.sum()),
                verified_changed=len(np.setxor1d(old_verified,np.flatnonzero(np.abs(nz[tasks]-w)<=.1))))
            if len(ids):stat.update(compare_lists(d,name,ps,S,ids,ray,oz,nz,of,nf,rm,wanted))
            del m,S
            remain=rm.copy()
            change=base[name];used=0
            for i in range(5):
                bad=np.flatnonzero(holes|hurt)
                if not len(bad):break
                assert (of[bad]>=0).all()
                before=int(remain.sum())
                remain[of[bad]]=False
                if int(remain.sum())==before or i==4:
                    remain[:]=False
                change=emit(d,name+'_safe'+str(i),x,t0,remain,base[orig])
                m,S=tri(change);nz,nf=cast(S,ray);del m,S
                holes,hurt=broken(oz,nz,target,st);used+=1
            assert not holes.any() and not hurt.any()
            good=np.abs(nz[expect]-w[done])<=.1
            stat.update(restored=int((rm&~remain).sum()),rounds=used,verified_post=int(good.sum()),holes_post=int(holes.sum()),
                         hurt_post=int(hurt.sum()),after=change['sha'],origin=base[name]['sha'])
            reports[name]=stat;bank[name+'_safe']=change
            io.npz_atomic(d/(name+'-actual.npz'),accepted=expect[good],unconfirmed=expect[~good],restored=np.flatnonzero(rm&~remain))
            print(n,name,*[stat.get(a,0) for a in ('promised','miss','holes','hurt','post_closer','post_farther',
                'post_face_absent_from_list','post_list_cast_disagree','restored','verified_post')],flush=True)
        del parent,ps,x,t0
    io.put(d/'sealed.json',dict(scan=n,code=io.sha(Path(__file__)),parent=io.sha(lib),bank=bank,stats=reports,seconds=time.monotonic()-t))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['build']);a.add_argument('--scan',type=int,choices=NS,required=True)
    p=a.parse_args();repair(p.scan)

