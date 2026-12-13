"""16C3. Reversible, detached depth-layer trials and simultaneous path evidence.
Both layers must clear the existing surface. Old six probes are diagnostics only.
"""
from .r11_probe import *
from .r12_verify import load
from .r12_seams import back,topology
from .r16_bank import cached,retention
from .r16_cache import alternatives
from .r11_pair import routes
def audit(s,task,x,f,ids,mode,d):
    d.mkdir(parents=True,exist_ok=True)
    xyz=x.reshape(-1,3);probe=v.serialize_mesh(d/'patch.ply',xyz,f,2)
    if mode=='E':validate_weld(s,x,f,ids)
    inp=guarded(s,probe,xyz)
    edit=surfels(s,x,task['camera']);guard,_=s.G.replay(edit,d/'delta.npz')
    assert guard['rollback_rows_shared']
    routes=v.cone_routes(s,task,probe,xyz)
    good=[k for k,r in routes.items() if r['best']]
    blocked=[]
    mesh=all(not q['pins'] and not q['free'] for q in inp.values())
    if not mesh:blocked.append('anchor')
    if any(q['samples'] or q['virtual_in_real'] for q in inp.values()):blocked.append('visible')
    for key in ['256','512','1200']:
        if any(q[key]['intrusion'] for q in inp.values()):blocked.append('input'+key)
    if not guard['pass_work_prefix'] or not guard['native']['passes']:blocked.append('prefix')
    if guard['depth_changed'] or guard['rgb_changed']:blocked.append('rendered_change')
    if len(edit['_xyz'])>.05*len(s.G.centers):blocked.append('capacity')
    assert mode=='B' and not task['attached'] and ids is None
    if ((xyz<s.box[0])|(xyz>s.box[1])).any():blocked.append('outside')
    dist=None
    if mode=='B':
        import open3d as o
        dist=float(np.min(s.scene.compute_distance(o.core.Tensor(xyz.astype('f4')),nthreads=2).numpy()))
        if dist<.005:blocked.append('close')
    protected=not blocked
    if not good:blocked.append('ideal')
    trial=dict(mode=mode,task=task,area_mm2=float(np.linalg.norm(np.cross(xyz[f[:,1]]-xyz[f[:,0]],xyz[f[:,2]]-xyz[f[:,0]]),axis=1).sum()*.5e6),
        patch=io.sha(d/'patch.ply'),sample_clearance=dist,added=len(edit['_xyz']),input=inp,gaussian=guard,ideal=good,routes=routes,
        isolated=protected,anchor=mesh,failures=blocked,actual=[],generation=False)
    if good:
        vr=gauged(s,task,xyz,edit,routes);trial['gaussian_virtual']=vr
        trial['actual']=[key for key,z in vr.items() if z['success']]
        if not trial['actual']:blocked.append('G_virtual')
    trial['original_probe_only']=True
    trial.update(screen_pass=not blocked)
    v.write(d/'audit.json',trial)
    return trial


def context(n,c,s):
    banks,marks,_,_=cached(n,c)
    C=banks['space']
    anchors,h=retention(C['Q'],marks)
    aim=io.read(folder('R16')/'16A'/f'scan{n}'/f'cam{c}'/'meta.json')['target']
    cand=[(name,path) for name,path in alternatives(s.views,c,np.array(aim)) if name.startswith('space/')]
    assert len(cand)==26 and set(C['names'])=={k for k,path in cand}
    i,j=np.triu_indices(15,1)
    H={(name,int(ii)+1,int(jj)+1):int(vv) for name,row in zip(C['names'],h.reshape(-1,len(i))) for ii,jj,vv in zip(i,j,row)}
    return cand,anchors,H

def dual(s,task,pos,f,check,p,ctx):
    cand,anchors,H=ctx
    survey={};trials={}
    vals=[0]*5;raw=[0]*5;success=False;winner=None
    if all(q['isolated'] for q in check.values()):
        xyz=np.stack([x.reshape(-1,3) for x in pos.values()])
        objs=[io.mesh_scene(io.verified(p/q/'patch.ply',check[q]['patch']),2)[1] for q in pos]
        edits=[]
        for k in pos:
            with np.load(io.verified(p/k/'delta.npz',check[k]['gaussian']['delta_sha256'])) as z:
                edits.append({name:z[name] for name in z.files})
        survey=routes(s,task,xyz,objs,edits,cand)
        for name,r in survey.items():
            for q in r['pairs']:
                keep=H[(name,*q['frames'])]
                q['anchors']=keep
                raw=list(map(max,raw,q['counts']))
                if keep>=12 and keep*2>=anchors:
                    if q['counts'][2]>vals[2]:winner=dict(name=name,frames=q['frames'],anchors=keep)
                    vals=list(map(max,vals,q['counts']))
        if vals[0]:
            for k,x in pos.items():
                trials[k]=whole(s,x,f,None,'B',p/k)
            success=all(q['passes'] for q in trials.values())
    return dict(anchors=anchors,raw=raw,values=vals,winner=winner,exported=trials,survey=survey,
                common=success,pixel=success and vals[2]>0)
def generate(s,row):
    x,y,z,_,_,c=row
    a=np.linspace(-6,6,25);u,w=np.meshgrid(a,a)
    uv=np.stack([u+x,w+y],2)
    return {k:back(s.views[int(c)],uv,np.full_like(u,z+offset)) for k,offset in [('N',0.),('F',.020)]}

@torch.no_grad()
def run(n,stage='16C3',builder=generate):
    t=time.monotonic();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    root=folder('R16');d=root/stage/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    q=root/'16C2'/f'scan{n}'
    plan=io.read(io.verified(q/'planned.json',io.read(q/'sealed.json')['plan']))
    with np.load(io.verified(q/'ratings.npz',plan['ratings'])) as z:A=z['A'];X=z['X']
    files={};stats=collections.Counter();ctx={};s=load(n,d)
    f=topology(24,24,0)
    for idx,i in enumerate(plan['ix']):
        c=int(A[i,5]);p=d/f'task{i}';p.mkdir(exist_ok=True)
        if c not in ctx:ctx[c]=context(n,c,s)
        task=dict(scan=n,id=i,camera=c,center=A[i,:3].tolist(),attached=False)
        pos=builder(s,A[i])
        assert set(pos)=={'N','F'} and np.max(abs(np.stack([x[12,12] for x in pos.values()])-X[i]))<1e-5
        check={k:audit(s,task,x,f,None,'B',p/k) for k,x in pos.items()}
        survey=dual(s,task,pos,f,check,p,ctx[c])
        for k,r in check.items():
            for reason in r['failures']:stats[k+'_'+reason]+=1
            stats[k]+=int(r['isolated'])
        stats['both']+=int(all(a['isolated'] for a in check.values()))
        for key in ['common','pixel']:stats[key]+=int(survey[key])
        v.write(p/'joint.json',dict(task=task,audit={k:io.sha(p/k/'audit.json') for k in pos},**survey))
        files[str(i)]=io.sha(p/'joint.json')
        if idx%5==0:
            v.write(d/'progress.json',dict(stats=dict(stats),files=files))
            print('DONE_PART',n,idx+1,len(plan['ix']),*[stats[k] for k in ('N','F','both','common','pixel')],round(time.monotonic()-t,2),flush=True)
    v.write(d/'sealed.json',dict(scan=n,stats=dict(stats),files=files,parent=s.seal['parent'],source=io.sha(q/'sealed.json'),
             code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),generation=False))
    print('FAIL',n,dict(stats),flush=True)
    print('DONE',n,len(files),*[stats[k] for k in ('N','F','both','common','pixel')],round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    for n in parser.parse_args().scan:run(n)
