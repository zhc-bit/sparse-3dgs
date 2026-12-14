"""R34. Measure the full sensor gap on fixed models, matched inputs and calibrated GT.
Forensic analysis only. No pixel labels or selected coordinates are passed to training.
"""
from .r34_read import *
from .r34_matcha import identification
from .r32_sources import camera
import itertools
ZONE=('outside','ambiguous','blocked','cropped','single','multi','unknown')
CASE=('void','faint','thin','early','late','mid','no_gt')
def attribution(w,n,k,e,y,sets):
    # Raw DTU camera z in mm. K/E from the same hashed calibration as the source.
    fg=sets['fg'][0];inner=sets['core'][0][fg]
    val=y[fg].double();yy,xx=torch.where(fg)
    uv=torch.stack([xx,yy,torch.ones_like(xx)],-1).double()
    mat=lambda a:T(a,torch.float64)
    X=((uv@torch.linalg.inv(mat(k)).T)*val[:,None]-1000*mat(e[:3,3]))@mat(e[:3,:3])
    a,b=camera(n,SOURCES)
    (_,_,_,_),sz,_=original34(n,True)
    height,width=sz
    train=np.einsum('ij,vjk->vik',np.diag([width/672,height/504,1]),w['K'])
    np.testing.assert_allclose(w['E'],b,atol=1.e-6,rtol=0)
    counts=torch.zeros((7,len(uv)),device=val.device,dtype=torch.int32);hashes={}
    for i,src in enumerate(SOURCES):
        ref,h=referee(n,src);hashes[str(src)]=h
        z=mat(ref);p=X@mat(b[i,:3,:3]).T+1000*mat(b[i,:3,3])
        u=(p@mat(a[i]).T)[:,:2]/p[:,2:].clamp_min(.001)
        r=(p@mat(train[i]).T)[:,:2]/p[:,2:].clamp_min(.001)
        ok=(p[:,2]>0)&(u[:,0]>=0)&(u[:,1]>=0)&(u[:,0]<1599)&(u[:,1]<1199)
        actual=ok&(r.min(1).values>=0)&(r[:,0]<width-1)&(r[:,1]<height-1)
        x,v=u.round().long().T;x=x.clamp(0,1599);v=v.clamp(0,1199)
        t=z[v,x];hit=ok&(t>0)&((t-p[:,2]).abs()<=5)
        x,v=u.floor().long().T;x=x.clamp(0,1598);v=v.clamp(0,1198)
        ranges=torch.stack([z[v+y1,x+x1] for x1,y1 in itertools.product((0,1),repeat=2)])
        occ=ok&(ranges.min(0).values>0)&((p[:,2]-ranges.max(0).values)>5)
        strict=ok&(ranges.min(0).values>0)&((ranges-p[:,2]).abs().max(0).values<=5)
        edge=actual&((r.min(1).values<24)|(r[:,0]>=width-25)|(r[:,1]>=height-25))
        counts+=torch.stack([ok,occ,hit,hit&actual,hit&actual&edge,strict&actual,actual]).int()
    ok,occ,vis,seen,border,strong,interior=counts
    status=torch.zeros_like(seen)
    status[ok>0]=1
    # Only three fully in-frame and consistently occluded raw views support this label.
    status[occ==3]=2;status[vis>0]=3;status[seen>0]=4;status[seen>=2]=5;status[val<=0]=6
    return dict(index=(2*status+inner).long(),z=val,edge=(border>0)&(border==seen)&(val>0),
        in_fov=(interior>0),strict=(strong>0)&(val>0),hashes=hashes)

def summaries(n,label,v,aux,c,z,alpha,truth,ref,metric):
    E=(c-truth).square().mean(1).double()
    norm=((c/alpha[:,None].clamp_min(.1)).clamp(0,1)-truth).square().mean(1).double()
    hit=z>.01;err=depths(z)-aux['z'];valid=aux['z']>0
    mid=(err.abs()<=5.)&valid
    state=torch.full_like(aux['index'],6)
    state[mid]=5;state[(err< -5)&valid]=3;state[(err>5)&valid]=4
    state[alpha<.9]=2;state[~hit]=1;state[alpha<.001]=0
    state[~valid]=6
    loss=lambda t:torch.where(valid,err.abs().clamp_max(t),0.)
    den=int(valid.sum());a=loss(5.);b=loss(200.)
    assert len(E)==int(metric['pixels']) and den==int(metric['n'])
    assert abs(float(E.mean())-float(metric['mse']))<1.e-9
    assert abs(float(a.sum())/den-float(metric['L5']))<1.e-7
    assert abs(float(b.sum())/den-float(metric['L200']))<1.e-7
    assert int((valid&~hit).sum())==int(metric['miss'])
    if label=='shared':ref[v]=(E,hit,mid,a,b)
    se,sh,sm,sa,sb=ref[v]
    # Difference of logarithms is a constant times the difference of means on each camera.
    # Allocate this exact difference to additive color errors, not per-mask dB means.
    x=float(E.mean());y=float(se.mean())
    fac=(-10/math.log(10.)/(x if x==y else (x-y)/math.log(x/y)))/len(E)
    normmean=float(norm.mean())
    cols=dict(pixels=torch.ones_like(E),valid=valid,SSE=E,unit=norm,net=E-se,shared=se,
        psnr_delta=(E-se)*fac,L5_delta=(a-sa)/den,L200_delta=(b-sb)/den,
        dL200_miss=200.*(((~hit)&valid).double()-((~sh)&valid).double())/den,
        alpha=alpha,edge=aux['edge'],strict=aux['strict'],in_fov=aux['in_fov']&valid,
        missing=valid&~hit,sharedmiss=valid&~sh,extra=valid&~hit&sh,rescue=valid&hit&~sh,
        within=mid,sharedwithin=sm,miss_near=valid&~hit&sm,strict_miss=aux['strict']&~hit,
        strict_sse=(E-se)*aux['strict'],strict_tail=((b-sb)/den)*aux['strict'],
        strict_db=(E-se)*fac*aux['strict'],norm_db=(norm-E)*(-10./math.log(10.)/(x if x==normmean else (x-normmean)/math.log(x/normmean)))/len(E))
    idx=aux['index']*len(CASE)+state
    m=len(ZONE)*len(CASE)*2
    val=torch.stack([torch.bincount(idx,weights=t.double(),minlength=m) for t in cols.values()],1).cpu().numpy()
    assert int(val[:,0].sum())==len(E)
    rows=[]
    for j,r in enumerate(val):
        if r[0]==0:continue
        g,t=divmod(j,len(CASE));i,u=divmod(g,2)
        rows.append(dict(scan=n,arm=label,camera=v,region='core' if u else 'outer',zone=ZONE[i],case=CASE[t],
           **dict(zip(cols,r.tolist()))))
    assert abs(sum(r['psnr_delta'] for r in rows)+10.*math.log10(x/y))<1.e-6
    return rows
def load_rows(n,t,file):
    with sealed(n,t,file+'.csv').open() as f:return list(csv.DictReader(f))
@torch.no_grad()
def analyze(n,tag,groups,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    for src,k in lock.items():assert receipt(n,src)[2]==k[str(n)]
    if (scene(n,tag)/'sealed.json').exists():
        q=receipt(n,tag)[1]
        assert q['lock']==lock and q['arms']==groups
        sealed(n,tag,'zone.csv');return
    d=out(n,tag);files={};rows=[]
    manifest=scoped(folder('R33')/'audit'/('masks' if n in DEV else 'transfermasks')/'source.json')
    bank,proof=test_inputs(n,manifest)
    repo=scoped(folder('R2')/'src/MAtCha-official')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    w=get(n,source(n,'34E')[0],'full_std')
    ref={};areas={};fps={};ms={};packs={}
    for v,k,e,im,y,sets in bank:areas[v]=attribution(w,n,k,e,y,sets)
    for src in lock:
        a=receipt(n,src)[1]
        io.verified(manifest,a['manifest']);assert proof==a['proof']
        packs[src]=a
        fps[src]={(r['arm'],int(r['view'])):r for r in load_rows(n,src,'fingerprint')}
        ms[src]={(r['arm'],int(r['camera'])):r for r in load_rows(n,src,'full') if r['part']=='fg'}
    for label,(src,arm) in groups.items():
        s,key=packs[src]['arms'][arm]
        assert packs[src]['lock'][s][str(n)]==receipt(n,s)[2]
        if s.startswith('34M'):
            info=identification(n,s)[1];assert info==receipt(n,s)[1]['models']
            model=official_model(info,key,GaussianModel);func=photometric
        else:_,model,ids=predict(n,s,key);func=scaled
        for v,k,e,im,y,sets in bank:
            z,rgb,_,alpha,dt=func(k,e,1200,1600,model,1)
            p=fps[src][arm,v];metric=ms[src][arm,v]
            assert msha(z)==p['median'] and msha(alpha)==p['alpha'] and msha(rgb)==p['rgb'],(n,v,label)
            mask=sets['fg'][0];aux=areas[v]
            c=rgb[mask].clamp(0.,1.);z=z.squeeze()[mask];alpha=alpha.squeeze()[mask]
            rows+=summaries(n,label,v,aux,c,z,alpha,im[mask],ref,metric)
        del model
        table(d/'zone.csv',rows)
        a=[r for r in rows if r['arm']==label]
        print('ZONE',n,label,*[round(sum(x[j] for x in a)/len(SIDES),6) for j in ('L5_delta','L200_delta','psnr_delta','missing','rescue')],
              round(time.monotonic()-tic,2),flush=True)
    finish(n,tag,d,files,__file__,lock=lock,arms=groups,truth=areas[SIDES[0]]['hashes'],
       seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+',required=True)
    a=p.parse_args();groups,lock=args34(a);assert next(iter(groups))=='shared'
    for n in a.scan:analyze(n,a.out,groups,lock)