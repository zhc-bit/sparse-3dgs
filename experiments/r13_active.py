"""R13D. Compare equal-query decisions after finite calibrated preflight.
Prior labels, test geometry and image scores are not used to select a trajectory.
"""
from .r13_policy import *
from .r11_probe import whole
from .r12_reader import pattern,correspondence,correlate,render,long
from .r12_unmix import compare,sample
from .r13_scale import isolated,bind,safe
def build_record(n,s,task,checks,pp,z,d,selection,possible,supplied):
    ix=task['ix'];xyz,objects,edits=supplied
    for a,t in zip(xyz,['E','B']):np.testing.assert_allclose(a,z[t].reshape(-1,3),atol=1.e-9)
    exported={}
    if possible:
        for mode in ('E','B'):
            prev=io.read(pp/mode/'audit.json')
            if 'full' in prev:certificate=prev['full']
            else:certificate=whole(s,z[mode],z['faces'],z['ids'],mode,d/mode)
            io.verified(Path(certificate['mesh']['path']),certificate['mesh']['sha'])
            exported[mode]=certificate
    passes=bool(exported) and all(a['passes'] for a in exported.values())
    route=selection['score']
    c=int(route['start'])
    path=next(r for name,group,r in long.paths(s.views,c,np.array(task['center'])) if name==route['name'])
    i,j=int(float(route['first'])),int(float(route['last']))
    views=[path[i-1],path[j-1]]
    cams=[v.camera.calibrated_camera(view,s.G.torch,256,256) for view in views]
    xy,flow=correspondence(s,objects,views)
    diff=np.linalg.norm(flow[0]-flow[1],axis=1)
    base=dict(scan=n,ix=ix,c=c,name=route['name'],frames=[i,j],pred=float(route['score']),eligible=int(route['chosen0']),
        verified=passes,overlap=len(xy),motion=np.median(diff) if len(xy) else 0.)
    # Use identical projected intensity fields for the two possible objects. No mode colors.
    capture={'source':xy,'query':flow};checks0={};rows=[]
    for key,pixels in pattern(n,task,z).items():
        for k,edit in enumerate(edits):
            action={name:a.copy() for name,a in edit.items()}
            action['_features_dc'][:]=(pixels.reshape(-1,1,1)-.5)/.28209479177387814
            fn=key+str(k)
            g,_=s.G.replay(action,d/(fn+'.npz'))
            assert g['rollback_rows_shared']
            images=render(s,action,cams)
            capture[fn]=images
            checks0[fn]=g
    io.npz_atomic(d/'images.npz',**capture)
    # The reader has no label, texture field or true world coordinates as inputs.
    # Each perturbation is applied equally to the second-image samples of both models.
    offsets=[(0.,0.)]+[(dx*h,dy*h) for h in (.5,1.) for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]]
    for fn,g in checks0.items():
        safe=bool(g['pass_work_prefix'] and g['native']['passes'] and not g['rgb_changed'] and not g['depth_changed'])
        for dx,dy in offsets:
            vote,conf,std=correlate(capture[fn],xy,flow,dx,dy)
            truth=int(fn[-1])
            usable=bool(safe and passes and base['eligible'] and base['pred']>0)
            rows.append(dict(**base,texture=fn[:-1],true=truth,x=dx,y=dy,pixels=max(abs(dx),abs(dy)),safe=safe,usable=usable,
                   low_std=std,E=conf[0],B=conf[1],vote=vote,accept=vote>=0 and usable,
                   correct=usable and vote==truth,wrong=usable and vote>=0 and vote!=truth))
    table(d/'results.csv',rows)
    v.write(d/'verified.json',dict(**base,exports=exported,guards=checks0,images=io.sha(d/'images.npz'),scores=io.sha(d/'results.csv'),
          policies=selection,code=io.sha(Path(__file__))))
    print('READ',n,ix,route['name'],i,j,base['eligible'],int(passes),len(xy),round(base['motion'],3),
       sum(int(r['correct']) for r in rows if not r['pixels']),sum(int(r['wrong']) for r in rows if not r['pixels']),flush=True)
def process(s,task,checks,pp,rec,base,dest,supplied):
    _,_,edits=supplied
    c=rec['c'];i,j=rec['frames']
    path=next(r for name,group,r in long.paths(s.views,c,np.array(task['center'])) if name==rec['name'])
    cams=[v.camera.calibrated_camera(path[q-1],s.G.torch,256,256) for q in [i,j]]
    stack=[]
    for edit in edits:
        z=[]
        for value in [0.,1.]:
            a={k:x.copy() for k,x in edit.items()}
            a['_features_dc'][:]=(value-.5)/.28209479177387814
            z.append(render(s,a,cams))
        stack.append(z)
    bank=np.array(stack)
    io.npz_atomic(dest/'calibration.npz',bank=bank)
    with np.load(io.verified(base/'images.npz',rec['images'])) as p:data={k:p[k] for k in p.files}
    xy,flow=data['source'],data['query']
    assert len(xy)==rec['overlap'] and rec['verified'] and rec['eligible']
    with io.verified(base/'results.csv',rec['scores']).open() as f:rows=list(csv.DictReader(f))
    out=[]
    for r in rows:
        im=data[r['texture']+r['true']]
        scores=compare(im,bank,xy,flow,float(r['x']),float(r['y'])) if len(xy) else {k:(-1,0,0.,0.,0.) for k in ['range','common','unmix']}
        scores['initial']=int(r['vote']),len(xy),float(r['E']),float(r['B']),float(r['low_std'])
        for k,(vote,count,a,b,sd) in scores.items():
            truth=int(r['true']);u=r['usable']=='True'
            out.append(dict(scan=r['scan'],ix=r['ix'],texture=r['texture'],true=truth,x=r['x'],y=r['y'],pixels=r['pixels'],usable=u,
              method=k,count=count,E=a,B=b,st=sd,vote=vote,wrong=u and vote>=0 and vote!=truth,correct=u and vote==truth))
    table(dest/'results.csv',out)
    v.write(dest/'verified.json',dict(source=io.sha(base/'verified.json'),calib=io.sha(dest/'calibration.npz'),scores=io.sha(dest/'results.csv')))
    print('CAL',rec['scan'],rec['ix'],len(xy),[(k,sum(r['correct'] for r in out if r['method']==k and not float(r['pixels'])),sum(r['wrong'] for r in out if r['method']==k and not float(r['pixels']))) for k in scores],flush=True)

def menu(evidence,rows):
    pairs=[]
    for r in rows:
        for p in evidence[r['name']]['pairs']:
            if p['counts'][0]:
                i,j=p['frames'];points=p['counts'][0];motion=p['median_motion']
                pairs.append(dict(r,first=i,last=j,score=points*min(4.,motion),chosen0=points,
                      chosen1=p['counts'][2],chosen2=p['counts'][3],chosen_motion=motion))
    choices=dict(approx=max(rows,key=lambda r:float(r['score'])))
    if pairs:
        choices.update(area=max(pairs,key=lambda r:r['chosen0']),motion=max(pairs,key=lambda r:r['score']))
        choices['area']=dict(choices['area'],score=choices['area']['chosen0'])
    return choices
def catalog(n,rank):
    base=folder('R13')
    records=[];inputs={}
    src,_=source(n);src2,_=isolated(n)
    for stage in ('13B','13C1'):
        d=base/stage/f'scan{n}'/f'rank{rank}'
        meta=io.read(d/'sealed.json');inputs[stage]=io.sha(d/'sealed.json')
        for key,h in meta['files'].items():
            p=d/f'task{key}';r=io.read(io.verified(p/'verified.json',h))
            if stage=='13B':
                task,checks,pp=next(t for t in src if t[0]['ix']==int(key))
                factors=[1.]
            else:
                _,task,pp,checks=next(t for t in src2 if t[0]==int(key))
                factors=[z['factor'] for z in r['summary'] if z['both']]
            for scale in factors:
                tag=str(int(scale*100));name=key+'s'+tag
                suffix='' if scale==1. else '-'+tag
                csvfile='tested'+suffix+'.csv';jsonfile='traces'+suffix+'.json'
                assert r['task']==task and r['source']==io.sha(pp/'joint.json')
                if csvfile in r['files']:
                    with io.verified(p/csvfile,r['files'][csvfile]).open() as f:rows=list(csv.DictReader(f))
                    assert len(rows)==50
                    trace=io.read(io.verified(p/jsonfile,r['files'][jsonfile]))
                    policy=menu(trace,rows)
                else:
                    assert scale!=1. and max(t['upper'] for t in r['summary'])<64
                    policy={}
                records.append((name,dict(key=key,stage=stage,factor=scale,task=task,policy=policy,origin=h),checks,pp,p))
    assert len(set(t[0] for t in records))==len(records)
    return records,inputs
def evaluate2(n,rank):
    torch.set_num_threads(2);cv2.setNumThreads(1);t=time.monotonic()
    d=folder('R13')/'13D2'/f'scan{n}'/f'rank{rank}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    cases,h=catalog(n,rank)
    v.write(d/'planned.json',dict(source=h,cases={k:v0 for k,v0,_,_,_ in cases},code=io.sha(Path(__file__))))
    s=None;files={};total=0
    for name,reg,checks,pp,src in cases:
        if 'motion' not in reg['policy']:continue
        task=reg['task'];scale=reg['factor'];L=task['L'];w=task['w']
        dst=d/name;dst.mkdir(exist_ok=True)
        if (dst/'verified.json').exists():
            previous=io.read(dst/'verified.json')
            assert previous['reg']==reg and previous['code']==io.sha(Path(__file__))
            files[name]=io.sha(dst/'verified.json');continue
        if s is None:
            s=load(n,d)
            ref=prior10(n,'10B',['direct','flat_short']);ref['flat']=ref['flat_short']
            lab=end_table(n,ref,s.mesh,s.maps)
            keys={(w0,int(k[0])):k for w0,L0 in SIZES for k in chunks(lab,w0)}
        z=item(lab,keys[w,task['first']],L,s.verts,s.maps)
        if task.get('offset_mm'):z,_=curved(z,s.maps,task['offset_mm'],L)
        z['faces']=topology(w,L,z['i'])
        P,objects,edits,guards=bind(task,pp,checks)
        np.testing.assert_allclose(P,np.stack([z['E'],z['B']]),atol=2.e-8)
        if scale!=1.:
            tag=str(int(scale*100));prev=io.read(src/'verified.json')
            guards=io.read(io.verified(src/'guards.json',prev['files']['guards.json']))[tag]
            for k,edit in enumerate(edits):
                edit['_scaling']+=np.log(scale)
                with np.load(io.verified(src/(tag+'-'+str(k)+'.npz'),guards[k]['delta_sha256'])) as arr:
                    for field in edit:np.testing.assert_array_equal(arr[field],edit[field])
        assert all(safe(a) for a in guards)
        supplied=P.reshape(2,-1,3),objects,edits
        paths={};links={}
        for method,route in reg['policy'].items():
            key=route['name'],int(float(route['first'])),int(float(route['last']))
            if not int(route['chosen0']) or not float(route['score']):
                links[method]=None
                continue
            if key not in paths:
                if method=='approx' and scale==1.:
                    parent=src
                else:
                    parent=dst/method;dest=parent/'read';dest.mkdir(parents=True,exist_ok=True)
                    build_record(n,s,task,checks,pp,z,dest,{'score':route},True,supplied)
                    r0=io.read(dest/'verified.json')
                    if r0['verified']:
                        out=parent/'cal';out.mkdir(exist_ok=True)
                        process(s,task,checks,pp,r0,dest,out,supplied)
                    total+=1
                rd=parent/'read';r0=io.read(rd/'verified.json')
                assert r0['name']==key[0] and r0['frames']==list(key[1:]) and r0['eligible']==int(route['chosen0'])
                io.verified(rd/'results.csv',r0['scores'])
                entry=dict(path=str(parent),verified=r0['verified'],read=io.sha(rd/'verified.json'),original=method)
                if r0['verified']:
                    cd=parent/'cal';sig=io.read(cd/'verified.json')
                    assert sig['source']==entry['read']
                    io.verified(cd/'results.csv',sig['scores']);entry.update(cal=io.sha(cd/'verified.json'))
                paths[key]=entry
            links[method]=paths[key]
        v.write(dst/'verified.json',dict(reg=reg,links=links,code=io.sha(Path(__file__))))
        files[name]=io.sha(dst/'verified.json')
        print('QUERY',n,name,len(paths),len(files),round(time.monotonic()-t,1),flush=True)
    v.write(d/'sealed.json',dict(files=files,plan=io.sha(d/'planned.json'),source=h,new_reads=total,code=io.sha(Path(__file__)),
         seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,rank,len(cases),len(files),total,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rank',choices=[0,1],required=True,type=int)
    p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    a=p.parse_args()
    for n in a.scan:evaluate2(n,a.rank)
