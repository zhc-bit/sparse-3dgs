"""R46B. Intervene separately on the motion, rematching and position solve."""
from . import r46_front as F,r39_measure as rm,r39_field as field,r33_joint as joint
from .r46_front import k,rec,read,path,meta,SIX
from .r32_motion import T,arr
from contextlib import ExitStack
from unittest.mock import patch
import os,argparse,numpy as np,torch,cv2,time
FRONT='a042fcdccebd88596e4894678f883eadddcacca6'
CONFIG={'K00':('Fixed',0,0),'K10':('Atlas',0,0),'K01':('Fixed',1,0),
    'K11':('Atlas',1,1),'K01Solve':('Fixed',1,1),'Magnitude':('Magnitude',1,1),'ShiftSign':('ShiftSign',1,1)}
def target(n,tag,key):
    assert key in CONFIG
    return path(n,tag,'46B-field')/key
def parent(n,tag):
    f=path(n,tag,'46B-front');b=path(n,tag,'46B-motion')
    v=rec.verify(f);u=rec.verify(b);r=u['request']
    assert r['front']==rec.sha(f/'verified.json') and r['commit']==v['request']['commit']==FRONT
    assert v['request']['scan']==n and v['request']['pin']==F.PIN and r['steps']==180
    name,trip,s=read(n)
    assert s==v['request']['signals'] and name==v['request']['name']
    with np.load(f/'front.npz',allow_pickle=False) as z:w=dict(z)
    assert {a:k.rawsha(w[a]) for a in w}==v['inputs']
    return w,trip,b,u
@torch.no_grad()
def build(n,w,trip,b,u,key,d):
    arm,measure,solve=CONFIG[key]
    req=dict(parent=rec.sha(b/'verified.json'),scan=n,arm=key,motion=arm,rematch=measure,solve=solve,
        sh=1,colour=24,reg=.035,optical=48,seed=601,**meta(__file__,rm.__file__,field.__file__,joint.__file__))
    rec.put(d/'request.json',req)
    if (d/'verified.json').exists():rec.verify(d,req);return
    k.reset39();k.precise();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    with np.load(b/arm/'state.npz',allow_pickle=False) as z:
        a=dict(z=arr(T(w['center'])+.001*T(z['delta'])),rgb=z['rgb'])
    assert {p:k.rawsha(x) for p,x in a.items()}==u['initial'][arm]
    K,E,img,_=trip;im=T(np.stack(img))/255.;z=T(a['z']);tr=[]
    m=T(w['keep'],torch.bool);Y=T(w['z'])*torch.exp(T(w['delta'])*.001)*1000.
    if measure:
        p=k.measure39(0,w,T(K),im,z)
        if solve:
            new,y,mask,counts=k.refine39(0,w,a,p,tr);k.table(d/'solver.csv',tr)
        else:
            goals,counts=joint.goals33(w,a,p,m,Y)
            y,mask=goals['combined'];new=z
        del p
    else:
        assert not solve
        new=z;y=Y;mask=m;counts=dict(original=int(m.sum()),extra=0)
    assert int(mask.sum())==counts['original']+counts['extra']
    if not solve:assert torch.equal(new,z)
    if arm=='Fixed' and not solve:assert torch.equal(new,T(w['center']))
    data=dict(z=arr(new),target=arr(y),mask=arr(mask))
    ids={i:k.rawsha(x) for i,x in data.items()}
    assert torch.isfinite(new).all() and torch.isfinite(y).all() and new.min()>.01
    torch.cuda.synchronize();t1=time.monotonic()
    views=dict(full=[(k.calibration(ka,e,*im.shape[1:3]),x) for ka,e,x in zip(arr(T(K)),E,im)],std=k.cameras(w))
    engine=k.Device(d,k.PROGRAM_W,('collect','pick','lines','solve','direct34'))
    tests=k.verify34(engine);files={}
    q=k.solve39(0,'field',w,data,engine,views,d,files)
    k.emit34(d,[q['rate']],q['checks'],q['trace'],q['paint'],q['source'],q['export'])
    assert len(q['export'])==3 and q['state']['count']==3*672*504
    assert {i:k.rawsha(x) for i,x in data.items()}==ids
    torch.cuda.synchronize();t2=time.monotonic();mesh=k.export(d,w)
    torch.cuda.synchronize();t3=time.monotonic()
    k.io.put(d/'fit.json',dict(state=q['state'],measurement=counts,mesh=mesh,tests=tests))
    rec.seal(d,req,sorted(f for f in d.rglob('*') if f.is_file() and f.name!='verified.json'),
        target=ids,changed=int((new!=z).sum()),anchors=int(mask.sum()),construction=t1-t,field=t2-t1,
        export=t3-t2,seconds=t3-t,peak=int(torch.cuda.max_memory_allocated()),generated=0)
    rec.verify(d,req)
    print('FIELD46',n,key,int(mask.sum()),int((new!=z).sum()),mesh['faces'],round(t3-t,3),rec.sha(d/'verified.json'),flush=True)
def blocked(*args,**kw):raise AssertionError('Forbidden second search or supervision')
def main():
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SIX,required=True)
    p.add_argument('--tag',required=True);p.add_argument('--front',required=True)
    p.add_argument('--phase',choices=['prior','new'],required=True);a=p.parse_args()
    assert __debug__ and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.set_num_threads(2);cv2.setNumThreads(1);k.precise()
    with ExitStack() as stack:
        if a.phase=='prior':
            for obj,names in [(k,['measure39','refine39']),(rm,['measure39','refine39','solve_chart','sweep','goals33']),(joint,['goals33'])]:
                for name in names:stack.enter_context(patch.object(obj,name,blocked))
        for n in a.scan:
            w,trip,b,u=parent(n,a.front)
            for key,(_,rematch,_) in CONFIG.items():
                if rematch==int(a.phase=='new'):build(n,w,trip,b,u,key,target(n,a.tag,key))
if __name__=='__main__':main()
