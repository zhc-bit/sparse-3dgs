"""R42D scoring. All images rendered at 1600x1200 on black. No fitting imports evaluation output.
Loss maps code: 0 outside depth foreground; 1 void; 2 insufficient; 3 correct; 4/5 early/late 5-20;
6/7 early/late >20. ID PNG is little-endian RGB24 (Gaussian index + 1); zero is no hit.
"""
import argparse,os,sys,csv,time,hashlib
from pathlib import Path
import cv2,torch,numpy as np
from .r32_sources import DEV,folder,io,table,scoped
from .r32_motion import precise,T,arr
from .r34_fov import target,ready,bank34,msha,measure
from .r42_geo import Zones,ZONES
from . import r42_serve as model
from .r33_eval import depths

def png(path,img):
    p=path.with_suffix('.tmp.png')
    assert cv2.imwrite(str(p),img,[cv2.IMWRITE_PNG_COMPRESSION,1])
    p.replace(path)
    return io.sha(path)

def archive(d,o,state):
    a=arr((o['rgb'].clamp(0,1)*255).round().byte())
    files={'rgb.png':png(d/'rgb.png',a[...,::-1]),'error.png':png(d/'error.png',state)}
    i=arr(o['id'])+1;assert np.all(i>=0) and i.max()<2**24
    pix=np.ascontiguousarray(i.astype('<i4')).view('u1').reshape(*i.shape,4)
    files['id.png']=png(d/'id.png',pix[...,2::-1])
    # Exact decode, including the first surfel (external value 1).
    pos=cv2.imread(str(d/'id.png'),cv2.IMREAD_COLOR)[:,:,::-1].astype('i4')
    assert np.array_equal(pos[...,0]+256*pos[...,1]+65536*pos[...,2],i)
    return files

def records(n,key,v,zones,obs,ref,y,truth,fg):
    # Fixed foreground with positive reference depth. Invalidation never changes its denominator.
    valid=fg&(y>0)
    yy=y[valid].double()
    z=obs['z'][valid];alpha=obs['alpha'][valid]
    ishit=(z>.01)&(alpha>=.5)
    assert torch.equal(ishit,obs['id'][valid]>=0)
    diff=depths(z)-yy
    error=abs(diff);L5=error.clamp_max(5.);L200=error.clamp_max(200.)
    baseline=abs(depths(ref['z'][valid])-yy)
    damage5=(baseline<=5)&(error>5)
    damage20=(baseline<=20)&(error>20)
    undo20=(baseline>20)&(error<=20)
    raw=obs['rgb'].clamp(0,1)[valid];real=truth[valid]
    sse=(raw-real).square().mean(1).double()
    bright=(real*255.).mean(1)>=60.
    dark=(raw.amax(1)<=8./255.)&bright;zero=(raw.amax(1)==0)&bright
    case=torch.ones_like(z,dtype=torch.uint8)
    case[(~ishit)&(alpha>0)]=2
    case[ishit&(error<=5)]=3
    case[ishit&(diff< -5)&(diff>=-20)]=4
    case[ishit&(diff>5)&(diff<=20)]=5
    case[ishit&(diff< -20)]=6
    case[ishit&(diff>20)]=7
    assert torch.equal(case>=3,ishit)
    maps=torch.zeros_like(y,dtype=torch.uint8);maps[valid]=case
    labels=arr(zones%8).astype('i4');code=arr(case).astype('i4')
    h=labels*7+code-1
    assert h.min()>=0 and h.max()<42
    fields=dict(L5=L5,L200=L200,SSE=sse,black=zero,dark=dark,H5=damage5,H20=damage20,repair20=undo20,
                alpha=alpha,bright=bright)
    rows=[]
    counts=np.bincount(h,minlength=42)
    matrix={k:np.bincount(h,weights=arr(x).astype('f8'),minlength=42) for k,x in fields.items()}
    for j,nc in enumerate(counts):
        if nc:
            rows.append(dict(scan=n,arm=key,camera=v,zone=ZONES[j//7],case=j%7+1,pixels=int(nc),omega=len(z),
                **{k:float(m[j]) for k,m in matrix.items()}))
    assert sum(t['pixels'] for t in rows)==len(z)
    s0=(truth*255.).mean(-1)>=60.
    mx=obs['rgb'].clamp(0,1).amax(2)
    summary=dict(H20=int(damage20.sum()),H5=int(damage5.sum()),repair20=int(undo20.sum()),
        early20=int((case==6).sum()),late20=int((case==7).sum()),
        empty=int((case==1).sum()),insufficient=int((case==2).sum()),black=int(zero.sum()),dark=int(dark.sum()),
        darkhit=int((dark&ishit).sum()),bright=int(bright.sum()),dark_all=int((s0&(mx<=8./255.)).sum()),
        black_all=int((s0&(mx==0)).sum()),dark_fg=int((fg&s0&(mx<=8./255.)).sum()))
    return rows,summary,arr(maps)

def add_domain(sets,zones,valid):
    masks=dict(sets)
    domain=torch.zeros_like(valid);domain[valid]=(zones%8)>=4
    # A full SSIM window must be contained in the fixed common region.
    a=cv2.erode(arr(domain).astype('u1'),np.ones((11,11),'u1'))[5:-5,5:-5]
    if a.any():masks['common']=(domain,T(a,torch.bool))
    return masks

def checkrows(rows,r):
    fg=next(q for q in rows if q['part']=='fg')
    assert fg['miss']==fg['empty']+fg['insufficient']
    for field in ('L5','L200'):
        assert abs(sum(q[field] for q in r)/fg['n']-fg[field])<1e-6
    assert sum(q['pixels'] for q in r)==fg['n']

def commit_view(n,key,v,d,request,k,e,im,y,sets,labels,ref,model_arg):
    stamp=d/'verified.json'
    if stamp.exists():
        s=io.read(stamp)
        assert request==s['request'] and s['view']==v
        for f,h in s['files'].items():io.verified(d/f,h)
        return s
    st=time.monotonic();o=ref if key=='K' else model.image(model_arg,k,e)
    torch.cuda.synchronize();dt=time.monotonic()-st
    hashes={u:msha(o[u]) for u in ('z','alpha','rgb','id')}
    fg=sets['fg'][0];d.mkdir(exist_ok=True,parents=True)
    rows=measure(n,key,v,dt,o['rgb'],o['z'],o['alpha'],im,y,sets)
    parts,a,state=records(n,key,v,labels,o,ref,y,im,fg)
    for r in rows:r['miss_rate']=r['miss']/r['n']
    for r in rows:
        if r['part']=='fg':r.update(a)
    checkrows(rows,parts)
    files=archive(d,o,state)
    record=dict(request=request,view=v,files=files,sha=hashes,metrics=rows,zones=parts)
    io.put(stamp,record)
    return record

def finish(n,key,d,info,records):
    assert len(records)==25 and len(set(q['view'] for q in records))==25
    rows=[p for q in records for p in q['metrics']]
    fields=set(k for r in rows for k in r)
    missing=sorted(fields-set(rows[0]))
    for f in missing:rows[0][f]=None
    table(d/'metrics.csv',rows)
    table(d/'zones.csv',[p for q in records for p in q['zones']])
    table(d/'hash.csv',[dict(view=q['view'],**q['sha']) for q in records])
    means=[]
    for part in ['fg','whole','common']:
        a=[r for r in rows if r['part']==part];assert len(a)==25
        mean=lambda x:float(np.mean(x))
        z=dict(scan=n,arm=key,part=part,**{f:mean([p[f] for p in a]) for f in ('L5','L200','miss_rate','psnr','ssim','mse')})
        for k in ('early','late','H5','H20','repair20','early20','late20','empty','insufficient','black','dark','darkhit','bright'):
            z[k]=mean([p[k]/p['n'] for p in a]) if all(k in p and p[k]!=None for p in a) else None
        means.append(z)
    table(d/'summary.csv',means)
    files={p:io.sha(d/p) for p in ['metrics.csv','summary.csv','zones.csv','hash.csv']}
    for q in records:
        k=f"v{q['view']:02d}/verified.json";files[k]=io.sha(d/k)
    io.put(d/'verified.json',dict(request=info,files=files,views=25,summary=means))
    print('VIEW42',n,key,*(round(means[0][k],7) for k in ('L5','L200','miss_rate','psnr','ssim','H20','dark','darkhit')),flush=True)

@torch.no_grad()
def run(n,keys):
    assert n in DEV and len(set(keys))==len(keys)
    precise();torch.cuda.reset_peak_memory_stats()
    root=target(DEV);assert ready(DEV)==io.read(root/'eligibility.json')
    bank,proof,_,hh=bank34(n,DEV,root)
    assert len(bank)==25
    material={k:model.load(n,k) for k in dict.fromkeys(['K']+keys)}
    orig=folder('W')/f'results/42A/audit/scan{n}'
    with io.verified(orig/'traces.csv',io.read(orig/'ok.json')['files']['traces.csv']).open() as f:
        hashes={int(r['camera']):r for r in csv.DictReader(f) if r['arm']=='independent'}
    geo=Zones(n);d0=folder('W')/f'results/views42/scan{n}';d0.mkdir(exist_ok=True,parents=True)
    base=dict(scan=n,proof=hh,source=geo.hashes,K=material['K'][2],code=io.sha(Path(__file__)),
        renderer=io.sha(Path(model.__file__)),geometry=io.sha(Path(sys.modules[Zones.__module__].__file__)))
    io.put(d0/'camera-evidence.json',dict(proof=proof,manifest=hh))
    ident={key:dict(**base,arm=key,model=material[key][2],count=material[key][3]) for key in keys}
    history={key:[] for key in keys}
    for j,(v,k,e,im,y,sets) in enumerate(bank):
        fg=sets['fg'][0];valid=fg&(y>0)
        labels=geo.camera(k,e,y.double(),valid)
        common=add_domain(sets,labels,valid)
        ref=model.image(material['K'],k,e)
        for field,w in [('z','median'),('rgb','rgb'),('alpha','alpha')]:assert msha(ref[field])==hashes[v][w]
        for key in keys:
            row=commit_view(n,key,v,d0/key/f'v{v:02d}',ident[key],k,e,im,y,common,labels,ref,material[key])
            history[key].append(row)
        if (j+1)%5==0:print('IMAGES42',n,keys,j+1,torch.cuda.max_memory_allocated(),flush=True)
    for key in keys:finish(n,key,d0/key,ident[key],history[key])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=DEV)
    p.add_argument('--arms',nargs='+',required=True,choices=['K','Native','Masked','Corrected','M0','M1','Fit696','Both696'])
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1)
    model.check_id()
    for n in a.scan:run(n,a.arms)
