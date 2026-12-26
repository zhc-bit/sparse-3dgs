"""48B immutable common front end for ablation. Preserve all measurements for 49A.
Outputs encode source index as (camera * h + v) * w + u, never a target camera.
"""
import os,sys,time,gc
from pathlib import Path
from unittest.mock import patch
from itertools import permutations
import numpy as np, torch, cv2
from experiments import r46_fifteen as K,r42_native as N,r42_camera as cal,r41_triplet as k,r46_rowengine as D,r43_record as R,r39_measure as rm,r39_input as front
from experiments.r43_record import read,sha
J=R.checked(Path(os.environ['J']))
PIN='2bad1d48120f1b34c25db70c72872a632a5e3f8f81fbc96bde9522669c3e1b39'
assert __debug__ and sha(K.PLAN)==PIN and read(K.PLAN)['k5']==D.identity()
assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
DEV,SIX=K.DEV,K.SIX
sets={'dev':DEV,'six':SIX,'rest':K.NEW}
def folder(n):return R.checked(J/'results'/'48-inputs'/f'scan{n}')
def loadtrip(n,d):
    assert n in K.ALL
    with patch.object(K,'PART',{'0':K.ALL}):K.setup(n)
    r=read(K.SRC/f'scan{n}.json')
    assert r['units']=='m' and len(r['photos'])==3
    for v,item in zip(K.VIEWS,r['photos']):
        f=Path(item['file'])
        assert f.name==f'{v:06d}.png' and sha(f)==item['sha256']
    base=cal.folder
    with patch.object(cal,'DEV',K.ALL),patch.object(cal,'folder',lambda key:K.IN if key=='R41' else base(key)):
        name,trip,masks,signals,mat=cal.input42(n,'Native',d)
    assert name==f'scan{n}' and all(x.shape==(1200,1600,3) for x in trip[2])
    return trip
def save(dest,**a):
    assert all(not np.asarray(x).dtype.hasobject for x in a.values())
    with R.produce(dest) as f:np.savez_compressed(f,**a)
    with np.load(dest,allow_pickle=False) as f:
        assert set(f)==set(a)
        for key,x in a.items():assert k.rawsha(f[key])==k.rawsha(np.asarray(x))
def load(p):
    with np.load(p,allow_pickle=False) as f:return {t:f[t] for t in f.files}
def check(d):
    q=R.verify(d)
    assert q['request']['pin']==PIN and q['request']['layers']==8
    return q
def run(n,api,model,net):
    d=folder(n);d.mkdir(exist_ok=True,parents=True)
    request=dict(pin=PIN,layers=8,order='ascending per pass; permutations(0,1,2;2) edges',program=sha(Path(__file__).resolve()),source=sha(K.SRC/f'scan{n}.json'),
       network=k.base.UPSTREAM_SHA,raft=k.SHA,weights=k.base.FILES,modules={m.__name__:sha(Path(m.__file__).resolve()) for m in (front,cal,N,k,rm,D)},seed=601)
    if (d/'verified.json').exists():
        old=check(d);assert old['request']['program']==request['program']
        print('ALREADY',n,old['anchors']);return
    k.reset39();torch.cuda.reset_peak_memory_stats()
    t=N.sync();trip=loadtrip(n,d);begin=N.sync()
    raw={};flow={};order=[];edges=[];pairs={}
    net0,warp0,evid0=front.run_network39,front.readwarp,front.prepare_evidence39
    def network(m,a,tr,rows,hook):
        def capture(r,ii,res):
            hook(r,ii,res)
            for name,x in r.items():raw[f'p{len(order)}_{name}']=np.asarray(x).copy()
            order.append(dict(order=list(ii),res=res))
        return net0(m,a,tr,rows,capture)
    def warp(*a):
        q,valid=warp0(*a);edges.append((q,valid));return q,valid
    def evidence(w,signals):
        pairs.update(signals);return evid0(w,signals)
    with patch.object(front,'run_network39',network),patch.object(front,'readwarp',warp),patch.object(front,'prepare_evidence39',evidence):
        w,summary,peak=N.estimate(trip,api,model,net,None,d)
    stop=N.sync();assert len(raw)==40 and len(order)==8 and len(edges)==6 and len(pairs)==6
    assert w['z'].shape==(3,504,672) and w['keep'].size==1016064
    weights={name:k.rawsha(w[name]) for name in 'rgb z center keep low high delta basis'.split()}
    K0,E,z=map(k.T,(w['K'],w['E'],w['z']))
    with torch.no_grad():
        for (i,j),(q,valid) in zip(permutations(range(3),2),edges):
            P=front.geometry32(K0,E,i,j,z)
            center,u,v,t0=front.axis(P,z[i])
            epi=((q-center)*v).sum(-1)
            for name,x in dict(q=q,valid=valid,epi=epi,t0=t0,**pairs[i,j]).items():
                flow[f'e{i}{j}_{name}']=k.arr(x)
    print('NETWORK',n,int(w['keep'].sum()),round(stop-begin,3),weights['center'],flush=True)
    save(d/'evidence.npz',**w); save(d/'depth8.npz',**raw); save(d/'pairs.npz',**flow)
    R.put(d/'orders.json',order)
    files=sorted(f for f in d.iterdir() if f.is_file() and not f.name.startswith('.'))
    R.seal(d,request,files,inputs=weights,summary=summary,anchors=int(w['keep'].sum()),seconds=stop-begin,load_s=begin-t,
           archive_s=N.sync()-stop,peak=max(peak,torch.cuda.max_memory_allocated()),id_rule='index=(i*504+v)*672+u')
    check(d);print('FRONT',n,sha(d/'verified.json'),round(N.sync()-t,2),flush=True)
def init():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    assert torch.cuda.get_device_name().startswith('NVIDIA A100')
if __name__=='__main__':
    init()
    model,api,_=k.setup();net=k.getnet()
    for group in sys.argv[1:]:
        for n in sets[group]:
            run(n,api,model,net)
            gc.collect()
        R.put(J/'reports'/('inputs-'+group+'.json'),{str(n):sha(folder(n)/'verified.json') for n in sets[group]})
        print('LOCKED',group,flush=True)
