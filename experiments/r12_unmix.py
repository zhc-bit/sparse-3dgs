"""12E. Separate foreground from parent-mesh evidence by two calibration colors.
No image label, known underlying colors, or held-out real inputs are supplied to readout.
"""
from .r12_reader import *
def sample(image,uv):
    x,y=uv.astype('f4').T
    return cv2.remap(image.astype('f4'),x[:,None],y[:,None],cv2.INTER_LINEAR).reshape(-1).astype(float)
def compare(images,calib,xy,flow,dx,dy):
    values={};target=[]
    for k in range(2):
        u=[xy,flow[k]+np.array([[dx,dy]])]
        z=np.stack([sample(images[t],u[t]) for t in [0,1]])
        lo,hi=np.stack([[sample(m[t],u[t]) for t in [0,1]] for m in calib[k]])
        target.append([z,lo,hi])
    z,lo,hi=np.stack(target).transpose(1,0,2,3)
    weight=(hi-lo)/255.
    keep=(weight>=.5).all((0,1))
    err=np.maximum.reduce([lo[:,:1]-z[:,:1],z[:,:1]-hi[:,:1],np.zeros_like(z[:,:1])])
    c=err.mean((1,2));i=int(np.argmin(c))
    values['range']=(i if abs(c[0]-c[1])>=2. and c[i]<1. else -1,len(xy),*c,0.)
    for key,a in [('common',z),('unmix',(z-lo)/np.maximum(weight,.1))]:
        n=int(keep.sum())
        if n<16:
            values[key]=(-1,n,-2.,-2.,0.)
            continue
        y=a[:,:,keep];y=y-y.mean(-1,keepdims=True)
        st=y.std(-1)
        r=(y[:,0]*y[:,1]).mean(-1)/np.maximum(1.e-6,st.prod(1))
        k=int(np.argmax(r))
        abstain=st[k].min()<2. or r[k]<=.5 or abs(r[0]-r[1])<.05
        values[key]=(-1 if abstain else k,n,*r,st[k].min())
    return values
def process(s,task,checks,pp,rec,base,dest):
    _,_,edits=pack_modes(task,checks,pp)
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
def run(n,stage):
    start=time.monotonic()
    d=folder('R12')/'12E'/stage/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    pool,paths,h=eligible(n,stage)
    source=folder('R12')/'12D'/stage/f'scan{n}'
    old=io.read(source/'sealed.json')
    files={};s=None
    for task,checks,pp in pool:
        ix=task['ix'];base=source/f'task{ix}'
        rec=io.read(io.verified(base/'verified.json',old['files'][str(ix)]))
        if not (rec['eligible'] and rec['verified'] and rec['pred']>0):continue
        if s is None:s=(load if stage=='long' else load_short)(n,d)
        dest=d/f'task{ix}';dest.mkdir(exist_ok=True)
        process(s,task,checks,pp,rec,base,dest)
        files[str(ix)]=io.sha(dest/'verified.json')
    v.write(d/'sealed.json',dict(files=files,source=io.sha(source/'sealed.json'),code=io.sha(Path(__file__)),elapsed=time.monotonic()-start))
    print('DONE',n,stage,len(files),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    a.add_argument('--parent',choices=['short','long'],required=True)
    cv2.setNumThreads(1);torch.set_num_threads(2)
    p=a.parse_args()
    for n in p.scan:run(n,p.parent)

