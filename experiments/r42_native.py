"""R42B independent K on native calibrated photos, their border control, and corrected matched photos."""
import argparse,sys,os,time
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch,cv2
from . import r42_mask as mask,r42_camera as cal,r41_triplet as k,r39_input as front,r32_transport as transport
from .r42_camera import root42,DEV,io,table,folder,scoped,arr,T
from .r32_motion import precise
from contextlib import nullcontext

@torch.no_grad()
def estimate(trip,api,model,net,m,d):
    rows=[];network=[]
    def save_grid(r,ii,res):
        # run_network39 restores ascending source order (argsort) before invoking this hook.
        # The apply() wrapper checked raw input order before that permutation.
        ordered=sorted(ii)
        ideal=cal.resize(trip[0][ordered],trip[2][0].shape[:2],(res*3//4,res))
        np.testing.assert_allclose(r['E'],trip[1][ordered],rtol=0,atol=1e-7)
        delta=float(abs(ideal-r['K']).max())
        assert delta<.0005,(ii,res,delta)
        network.append(dict(ii=ii,readout=ordered,res=res,max_error=delta,K=r['K'].tolist()))
    with k.kernel39('strict'),patch.object(front,'apply',cal.apply):
        w,basis=front.run_network39(model,api,trip,rows,save_grid)
    table(d/'sensors.csv',rows);io.put(d/'intrinsics.json',network)
    peak=max(int(x['peak']) for x in rows)
    assert len(rows)==8 and len(network)==8
    pairs,flow=front.neutral39(w,net) if m is None else mask.flow39(w,net,m['std'])
    assert len(flow)==6
    table(d/'matches.csv',flow)
    with (patch.object(transport,'coeff32',mask.edge(m['std'])) if m is not None else nullcontext()):
        evidence,summary=front.prepare_evidence39(w,pairs)
    w.update(evidence,ids=np.arange(3,dtype=np.int64),basis=arr(basis))
    if m is not None:
        invalid=~arr(m['std']);assert not w['keep'][invalid].any()
        for label in ('low','high','delta'):w[label][invalid]=0.
        w['basis']*=arr(m['std'])[:,None]
    return w,summary,peak

def sync():
    torch.cuda.synchronize()
    return time.monotonic()

def run(n,arm,api,model,net,out):
    assert n in DEV
    k.reset39();torch.cuda.reset_peak_memory_stats();start=sync()
    d=scoped(out/arm/f'scan{n}/K');assert out in d.parents
    d.mkdir(parents=True,exist_ok=True)
    name,trip,masks,signals,A=cal.input42(n,arm,d)
    assert name==f'scan{n}'
    m=mask.valid_map(masks) if arm=='Masked' else None
    identity=dict(inputs=signals,arm=arm,code={p.__name__:io.sha(Path(p.__file__)) for p in (k,cal,mask,sys.modules[__name__])},
                  da3=k.base.UPSTREAM_SHA,raft=k.SHA,model=k.base.FILES,steps=[180,49,48,24],video=0)
    stamp=d/'complete.json';config=d/'request.json'
    if config.exists():
        assert io.read(config)==identity
        if stamp.exists():
            q=io.read(stamp);assert q['identity']==identity
            for key,h in q['files'].items():io.verified(scoped(d/key),h)
            print('VERIFIED42',name,arm,flush=True);return
    else:io.put(config,identity)
    io.npz_atomic(d/'source.npz',rawK=trip[0],E=trip[1],matched=A,full=masks['full'],
                  valid=masks['std'] if m is None else arr(m['std']),fine=masks['fine'])
    t=sync()
    w,summary,peak=estimate(trip,api,model,net,m,d);t1=sync()
    io.npz_atomic(d/'sensor.npz',**{x:w[x] for x in ('K','E','rgb','z','center','keep','delta','low','high')})
    signs={key:k.rawsha(w[key]) for key in 'rgb z center keep low high delta basis'.split()}
    print('FRONT42',name,arm,round(t1-t,2),int(w['keep'].sum()),flush=True)
    t2=sync()
    a=k.movement(w,'K',d,identity) if m is None else mask.movement(w,m['std'],d,identity)
    t3=sync()
    with torch.no_grad():
        field,counts,tests=k.surface(trip,w,a,d) if m is None else mask.surface(trip,w,a,m,d)
        t4=sync()
        mesh=k.export(d,w) if m is None else mask.export(d,w,m)
    t5=sync()
    files={str(p.relative_to(d)):io.sha(scoped(p)) for p in d.rglob('*') if p.is_file() and p!=stamp}
    timing=dict(read=t-start,network_flow=t1-t,archive=t2-t1,movement=t3-t2,appearance_measure=t4-t3,mesh=t5-t4,checks=sync()-t5)
    result=dict(identity=identity,name=name,mode='K',inputs=signs,field=field,mesh=mesh,summary=summary,
        measurement=counts,tests=tests,files=files,timing=timing,field_s=t4-start,total_s=sync()-start,
        peak=max(peak,torch.cuda.max_memory_allocated()),video=0)
    assert mesh['vertices']>0 and field['count']==(3*672*504 if m is None else int(m['std'].sum()))
    io.put(stamp,result)
    print('EXPORT42',name,arm,field['count'],mesh['vertices'],mesh['faces'],round(result['total_s'],2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=DEV)
    p.add_argument('--arms',nargs='+',required=True,choices=['Native','Corrected','Masked'])
    p.add_argument('--dest',type=Path)
    a=p.parse_args();assert __debug__ and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.set_num_threads(2);cv2.setNumThreads(1)
    root=root42();check=io.read(root/'calibration/synthetic.json')
    assert all(x<.05 for x in check.values())
    out=scoped(a.dest) if a.dest else root
    assert folder('W') in out.parents
    model,api,_=k.setup();net=k.getnet()
    for n in a.scan:
        for arm in a.arms:run(n,arm,api,model,net,out)
