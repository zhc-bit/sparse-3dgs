"""Frozen front-end factorial diagnosis. Source truth is used only in a separate score process."""
import os,time,torch,numpy as np,cv2,argparse,sys
from pathlib import Path
from unittest.mock import patch
import torch.nn.functional as F
from . import r42_camera as cal,r41_triplet as k,r39_input as front
from .r42_camera import root42,DEV,io,folder,scoped,arr,T,table,precise
from .r42_native import sync

def sensor(family,edge):
    def apply(model,api,trip,side,source_hw):
        assert side in (672,1008) and tuple(source_hw)==(1200,1600)
        K,E,X,hs=trip
        size=side+(56 if family=='high' else 0)
        pad=0 if edge=='none' else (40 if side==672 else 20)
        pad_y=pad*3//4
        h=1200+2*pad_y;w=1600+2*pad
        assert h*4==w*3 and size%56==0
        more=[cv2.copyMakeBorder(x,pad_y,pad_y,pad,pad,cv2.BORDER_REPLICATE if edge=='copy' else cv2.BORDER_REFLECT_101) for x in X] if pad else X
        A=K.copy();A[:,0,2]+=pad;A[:,1,2]+=pad_y
        r,t=cal.apply(model,api,(A,E,more,hs),size,(h,w))
        # Map raw ray centres to the output lattice using the *actual* returned calibration.
        b=696 if side==672 else 1044;hw=(b*3//4,b)
        target=cal.resize(K,source_hw,hw)
        uv=front.uvgrid(*hw);xy=uv[...,:2]
        src=(xy+.5)*1600/b-.5
        ideal=(src+T([pad,pad_y])+.5)*size/w-.5
        p=torch.stack([(uv@torch.linalg.inv(T(l)).T@T(g).T)[...,:2] for l,g in zip(target,r['K'])])
        err=float(abs(p-ideal).max());assert err<.05
        # No new view information. Bilinear depth sampling, border replication, exact new RGB grid.
        norm=2*(p+.5)/T([size,size*3//4])-1.
        for key in ('z','conf'):
            r[key]=arr(F.grid_sample(T(r[key])[:,None],norm,mode='bilinear',padding_mode='border',align_corners=False)[:,0])
        r['rgb']=np.stack([cv2.resize(x,hw[::-1],interpolation=cv2.INTER_AREA) for x in X])
        r['K']=target.astype('f4')
        t.update(work=b,outer_pad=pad,angular_width=size*1600/w,max_project=err)
        return r,t
    return apply

def padded_flow(net):
    def predict(x,y,**kw):
        a,b=[F.pad(v,(0,0,3,3),mode='replicate') for v in (x,y)]
        assert tuple(a.shape[-2:])==(528,696)
        return [net(a,b,**kw)[-1][:,:,3:-3,:].contiguous()]
    return predict


arms=[(a,b) for a in ('base','high') for b in ('none','copy','mirror')]
def loc(n,a,b):return root42()/'factorial'/f'scan{n}'/(a+'-'+b)

def seal(n,a,b):
    d=loc(n,a,b);r=io.read(d/'sealed.json')
    assert [n,a,b]==r['identity'] and r['code']==io.sha(Path(__file__))
    for k0,h in r['files'].items():io.verified(d/k0,h)
    return d,r

@torch.no_grad()
def predict(n,a,b,model,api,net):
    d=loc(n,a,b);d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():seal(n,a,b);return
    k.reset39();torch.cuda.reset_peak_memory_stats();t0=sync()
    name,trip,_,signals,A=cal.input42(n,'Native',d)
    cache={};rows=[]
    def capture(r,ii,res):
        if len(ii)==2:cache[tuple(ii)]=r['z'].copy()
    with k.kernel39('strict'),patch.object(front,'apply',sensor(a,b)):
        w,basis=front.run_network39(model,api,trip,rows,capture)
    assert len(rows)==8 and len(cache)==6 and w['z'].shape==(3,522,696)
    table(d/'sensors.csv',rows)
    order=np.stack([np.abs(cache[i,j]-cache[j,i])*1000 for i,j in cache if i<j])
    assert order.shape==(3,2,522,696)
    pairs,flow=front.neutral39(w,padded_flow(net));assert len(flow)==6
    table(d/'matches.csv',flow)
    evidence,_=front.prepare_evidence39(w,pairs)
    w.update(evidence);raw=arr(basis);elapsed=sync()-t0
    assert np.isfinite(raw).all() and w['z'].min()>.01
    io.npz_atomic(d/'output.npz',**{key:w[key] for key in ['z','K','E','center','keep']})
    stats=dict(order=float(np.median(order)),order90=float(np.quantile(order,.9)),
               saturation=float(100*(np.abs(raw)>=15.89999).mean()),sat_pair=float(100*(np.abs(raw[:,:2])>=15.89999).mean()),
               sat_scale=float(100*(np.abs(raw[:,2])>=15.89999).mean()),keep=int(w['keep'].sum()),seconds=elapsed)
    files={p.name:io.sha(p) for p in d.iterdir() if p.is_file()}
    io.put(d/'sealed.json',dict(identity=[n,a,b],code=io.sha(Path(__file__)),files=files,signals=signals,stats=stats))
    print('FACTOR42',n,a,b,*(round(v,4) for v in stats.values()),flush=True)

def grade(n):
    from .r32_restore import referee
    from .r32_sources import SOURCES
    items=[seal(n,a,b) for a,b in arms]
    truths=[referee(n,i) for i in SOURCES]
    v,u=np.indices((522,696));j,i=[np.rint((q+.5)*1600/696-.5).astype(int) for q in (u,v)]
    target=np.stack([y[i,j].astype('f8') for y,_ in truths]);ok=target>0
    sel=np.minimum.reduce([i,j,1199-i,1599-j])>=64
    out=root42()/'factorial'/f'scan{n}';rows=[];base=None
    for (d,r),(a,b) in zip(items,arms):
        with np.load(d/'output.npz') as data:
            if base is None:base=(data['K'],data['E'])
            assert all(np.array_equal(data[k0],t) for k0,t in zip(('K','E'),base))
            stage={('base','none'):'Fit696',('high','copy'):'Both696'}.get((a,b))
            repeat={}
            if stage:
                old=root42()/'density'/stage/f'scan{n}/K'
                with np.load(io.verified(old/'sensor.npz',io.read(old/'complete.json')['files']['sensor.npz'])) as x:
                    repeat={key:float(np.max(np.abs(x[key].astype('f8')-data[key]))) for key in ('z','center','keep')}
            for zone,mask in [('full',ok),('inner',ok&sel),('rim',ok&~sel),('anchor',ok&data['keep'].astype(bool))]:
                row=dict(scan=n,arm=d.name,zone=zone,n=int(mask.sum()),**r['stats'])
                for key in ('z','center'):
                    err=(data[key].astype('f8')*1000-target)[mask]
                    row[key+'_bias']=float(np.median(err)) if err.size else None
                    row[key+'_abs']=float(np.median(np.abs(err))) if err.size else None
                    row[key+'_L5']=float(np.minimum(np.abs(err),5.).mean()) if err.size else None
                    row[key+'_L200']=float(np.minimum(np.abs(err),200.).mean()) if err.size else None
                    row[key+'_repeat']=repeat.get(key)
                row['keep_repeat']=repeat.get('keep')
                rows.append(row)
                if zone=='full':print('SENSE42',n,d.name,*(round(row[k0],5) for k0 in ['z_bias','z_abs','center_abs','center_L200']),repeat,flush=True)
    table(out/'scores.csv',rows)
    io.put(out/'audit.json',dict(sources=[h for _,h in truths],scores=io.sha(out/'scores.csv'),
        verified={d.name:io.sha(d/'sealed.json') for d,_ in items},valid=int(ok.sum())))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=DEV)
    p.add_argument('--score',action='store_true')
    opt=p.parse_args();assert __debug__ and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.set_num_threads(2);cv2.setNumThreads(1)
    if opt.score:
        for n in opt.scan:grade(n)
    else:
        m,api,_=k.setup();net=k.getnet()
        for n in opt.scan:
            for a,b in arms:predict(n,a,b,m,api,net)
