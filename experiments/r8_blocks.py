"""8B/C: input-only blocker library and fixed-endpoint closure comparisons.

Index order is (camera 22,25,28; row; column), in pixel coordinates.
No label files or held-out cameras are read here. All depth calculations in mm.
"""
from pathlib import Path
import argparse, time
import numpy as np
from scipy.ndimage import maximum_filter,minimum_filter
from . import real_anchor_surface as io
from .r7_mesh import NS,IDS,folder,points,reproject,write_mesh,scoped
from .r8_chart import chart,parent8
from .r8_closure import solve,incidence

def sensors(n,size=512):
    q={k:chart(n,k,size) for k in IDS}
    uv=np.indices((size,size))[::-1].reshape(2,-1).T
    parts=[]
    for k,v in q.items():
        g=v['g'];m=v['fuse']
        xyz=points(v,g);matches=np.zeros(g.size,np.int32)
        for j,w in q.items():
            if j==k: continue
            uvj,z,ok=reproject(w,xyz); x,y=uvj.T
            val=w['g'][y,x]
            matches+=(ok&(val>0)&(abs(z-val)<=.005))
        smooth=(maximum_filter(g,3)-minimum_filter(g,3)<=.010)
        low=(g>0)&(v['alpha']>=.9)&smooth
        high=(g>0)&(matches.reshape(g.shape)>0)
        best=v['strong'].astype(bool)&(m>0)
        strength=np.select([best,high,low],[3,2,1],default=0)
        parts.append((io.raw_rays(v,uv),m.ravel()*1000.,strength.ravel()))
    return tuple(np.concatenate(a) for a in zip(*parts))

def hits(scene,rays):
    import open3d as o
    parts=[]
    for start in range(0,len(rays),32768):
        p=np.ascontiguousarray(rays[start:start+32768],np.float32)
        a=scene.list_intersections(o.core.Tensor(p),nthreads=2)
        r=a['ray_ids'].numpy().astype('i8')+start
        f=a['primitive_ids'].numpy().astype('i8')
        z=a['t_hit'].numpy().astype(float)*1000.
        ok=(z>0)&np.isfinite(z)
        ix=np.flatnonzero(ok)
        ix=ix[np.lexsort((f[ix],z[ix],r[ix]))]
        parts.append((r[ix],f[ix],z[ix]))
    return tuple(np.concatenate(a) for a in zip(*parts))

def library(n,scene,nf,rays,target,strength,d,prefix):
    rid,face,depth=hits(scene,rays)
    first=np.r_[0,np.flatnonzero(np.diff(rid))+1];last=np.r_[first[1:]-1,len(rid)-1]
    front=np.full(len(rays),np.inf)
    front[rid[first]]=depth[first]
    old=np.full(len(rays),-1,dtype='i8')
    old[rid[first]]=face[first]
    refs=folder('R6')/f'6A/scan{n}/local/staging/scan{n}/derived-r3'
    _,raw,man=io.load_input(refs,n)
    _,_,anchors,_=io.triangulated_votes(scene,raw,nf,2)
    trusted=(strength>0)&(target>0)
    reason=trusted&(target-front>20.)
    widx=np.flatnonzero(reason[rid]&(np.abs(target[rid]-depth)<=5.))
    end=widx[np.r_[True,np.diff(rid[widx])!=0]] if len(widx) else widx
    tasks=rid[end]
    starts=first[np.searchsorted(rid[first],tasks)]
    cnt=end-starts
    assert np.all(cnt>0)
    rows=np.repeat(np.arange(len(tasks)),cnt)
    offsets=np.r_[0,np.cumsum(cnt)[:-1]]
    pos=np.arange(len(rows))+np.repeat(starts-offsets,cnt) if len(rows) else np.array([],np.int64)
    fs=face[pos]
    assert np.array_equal(tasks[rows],rid[pos])
    weights=strength[tasks]*4
    C=incidence(len(tasks),nf,rows,fs)
    endpoint=np.zeros(nf,bool);endpoint[face[end]]=True
    terminal=np.zeros(nf,bool);terminal[face[last]]=True
    match=np.zeros(nf,bool)
    match[old[trusted&(np.abs(target-front)<=5.)]]=True
    locks=anchors|terminal|match|endpoint
    non=(old>=0);non[tasks]=False
    price=2+4*np.bincount(old[non],minlength=nf)
    candidate_ids=np.unique(fs)
    edge_counts=np.diff(C.indptr)
    elig=(C@locks.astype('i4')==0)
    mult=elig&(edge_counts>1)
    load=np.bincount(C[elig].indices,minlength=nf)
    def bystrength(z):return np.bincount(z,minlength=4)[1:4].tolist()
    def blocked(mask):return int(np.sum((C@mask.astype('i4'))>0))
    stats=dict(scan=n,ray_count=len(rays),hits=len(face),parent_hits=len(first),trusted=bystrength(strength),
        near=bystrength(strength[reason]),backed=bystrength(strength[tasks]),eligible=bystrength(strength[tasks][elig]),
        multi=bystrength(strength[tasks][mult]),multiray_faces=int((load>1).sum()),active_faces=int((load>0).sum()),
        all_possible=len(tasks),all_eligible=int(elig.sum()),all_multi=int(mult.sum()),
        anchors=blocked(anchors),endpoint=blocked(endpoint),terminal=blocked(terminal),agree=blocked(match),
        nfaces=nf,inputs=man)
    print(prefix,'raw/allow/multi/shared',len(tasks),int(elig.sum()),int(mult.sum()),stats['multiray_faces'],
          'by weak/multi/photo',stats['eligible'],'locks',stats['endpoint'],stats['terminal'],stats['agree'],flush=True)
    record=d/f'{prefix}-chains.npz'
    io.npz_atomic(record,task_rays=tasks,target=target[tasks],witness=face[end],witness_depth=depth[end],
        first=front[tasks],weights=weights,rows=rows,faces=fs,candidates=candidate_ids,cost=price[candidate_ids],
        anchors=anchors[candidate_ids],match=match[candidate_ids],terminal=terminal[candidate_ids],
        locks=locks[candidate_ids],immutable=endpoint[candidate_ids],eligible=elig)
    stats.update(file=io.sha(record))
    return stats,(rows,fs,price,weights,locks,endpoint,tasks,depth[end],front,old,elig,C)

def emit(d,name,verts,tris,chosen,source):
    if not np.any(chosen):return source
    f=tris[~chosen]
    used=np.zeros(len(verts),bool);used[f]=True
    ids=np.cumsum(used,dtype='i4')-1
    return write_mesh(d/(name+'.ply'),[(verts[used],ids[f])])
def compare_methods(d,prefix,record,bank,rays,target,strength,stats,data,x,t):
    rows,fs,price,w,locks,endpoint,tasks,witness_z,front,old,elig,C=data
    seen={};report={}
    names=['closure','independent','greedy','single','first','union','no_guard']
    for method in names:
        arm=prefix+'_'+method
        fixed=endpoint if method=='no_guard' else locks
        if method=='first':
            cost=np.bincount(old[tasks][elig],weights=w[elig],minlength=len(price))
            X=(cost>price)&~fixed
            done=elig&((C@X.astype('i4'))==np.diff(C.indptr))
            v=int(w[done].sum());p=int(price[X].sum())
            result=dict(eligible=int(elig.sum()),selected=int(X.sum()),done=int(done.sum()),
               reward=v,price=p,objective=v-p,multi_done=int((done&(np.diff(C.indptr)>1)).sum()))
        else:
            X,done,result=solve(w,price,rows,fs,fixed,'closure' if method=='no_guard' else method)
        if method not in ('closure','no_guard'):
            assert result['objective']<=report['closure']['objective']
        if (X&fixed).any():raise AssertionError(arm)
        rawkey=__import__('hashlib').sha256(X.tobytes()).hexdigest()
        if rawkey in seen:
            key,recheck,real=seen[rawkey];meta=bank[key];result['copy']=key
        else:
            meta=emit(d,arm,x,t,X,record)
            if X.any():
                mesh,scene=io.mesh_scene(Path(meta['path']),2)
                z=io.cast(scene,rays,2)[0]*1000.
                del mesh,scene
            else:z=front
            real=np.abs(z[tasks]-witness_z)<=.1
            agree=(strength>0)&(np.abs(front-target)<=5.)
            moved=np.isfinite(front)&np.isfinite(z)&(np.abs(z-front)>.1)
            hurt=agree&(~np.isfinite(z)|(np.abs(z-target)>5.))
            recheck=dict(holes=int((np.isfinite(front)&~np.isfinite(z)).sum()),
                     moved=int(moved.sum()),agree_lost=int(hurt.sum()),at_witness=int(real.sum()),
                     true5=int((np.abs(z[tasks]-target[tasks])<=5.).sum()),
                     true20=int((np.abs(z[tasks]-target[tasks])<=20.).sum()))
            seen[rawkey]=(arm,recheck,real)
        bank[arm]=meta
        rec=d/(arm+'-selection.npz')
        io.npz_atomic(rec,removed=np.flatnonzero(X),tasks_done=np.flatnonzero(done),verified=np.flatnonzero(real))
        result.update(recheck,confirmed=int((real&done).sum()),missed=int((~real&done).sum()),incidental=int((real&~done).sum()))
        result.update(selection=io.sha(rec),mesh=meta['sha'])
        report[method]=result
        print(arm,*[result[k] for k in ('selected','done','objective','multi_done','at_witness','true20','holes','agree_lost')],flush=True)
    stats['solvers']=report
def build(n):
    r=folder('R8');k=f'scan{n}';d=r/'8B'/k
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    start=time.monotonic()
    v=parent8(n)
    prior=r/'6F8A/frozen.json'
    v['overlay']=io.read(prior)[k]['overlay']
    rays,target,st=sensors(n);reports={}
    for name,mode in [('connected','con'),('overlay','ov')]:
        rec=v[name]
        m,scene=io.mesh_scene(io.verified(scoped(rec['path']),rec['sha']),2)
        x,t=np.asarray(m.vertices),np.asarray(m.triangles)
        stat,data=library(n,scene,len(t),rays,target,st,d,mode)
        del scene
        compare_methods(d,mode,rec,v,rays,target,st,stat,data,x,t)
        reports[mode]=stat
        io.put(d/(mode+'-report.json'),stat)
        del m,x,t,data
    io.put(d/'sealed.json',dict(scan=n,code=io.sha(Path(__file__)),solver=io.sha(Path(__file__).with_name('r8_closure.py')),
        parent=io.sha(prior),stats=reports,seconds=time.monotonic()-start,bank=v))
    print('SEALED',n,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['build']);a.add_argument('--scan',type=int,choices=NS,required=True)
    p=a.parse_args();build(p.scan)

