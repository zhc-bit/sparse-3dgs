"""R33F: after freeze, audit novel chart centers and all displaced sensor rays.
A newly non-black pixel is never a success event unless its depth agrees with the held measurement.
"""
from .r33_zone import *
from .r33_formal import dataset
from .r32_audit import domain,loadmat,cKDTree,o3d
from .r6_dtu_nvrtc import Engine
def reference_cloud(n,d):
    b=dataset(n)
    fs=[scoped(b/k) for k in (f'ObsMask/ObsMask{n}_10.mat',f'ObsMask/Plane{n}.mat',f'Points/stl/stl{n:03d}_total.ply')]
    obs=loadmat(fs[0]);plane=loadmat(fs[1])['P'].reshape(4)
    cloud=np.asarray(o3d.io.read_point_cloud(str(fs[2])).points).copy()
    return obs,plane,Engine('cuda',d).fit(cloud),{p.name:io.sha(p) for p in fs},cloud
def assess_centers(n,d,src,keys):
    obs,plane,idx,hs,cloud=reference_cloud(n,d);rows=[]
    engine_tree=None
    for k in keys:
        a=get(n,src,k)
        if 'X' not in a:continue
        p=a['X'].astype('f8')*1000.
        mask,above=domain(p,obs,plane)
        dist=idx.kneighbors(p,1,True)[0][:,0]
        if engine_tree is None:
            engine_tree=cKDTree(cloud)
            assert np.max(np.abs(engine_tree.query(p[::31])[0]-dist[::31]))<1.e-7
        for name,u in [('all',np.ones_like(mask)),('obs',mask),('object',mask&above)]:
            r=dist[u]
            rows.append(dict(scan=n,arm=k,part=name,total=len(p),points=len(r),within1=int((r<=1.).sum()),
              within5=int((r<=5.).sum()),bad=int((r>20.).sum()),cap20=float(r.clip(max=20.).sum()),
              sum=float(r.sum())))
        table(d/'centers.csv',rows)
    return hs
def ray_data(n,src,label,v,k,e,model,stamp,mask):
    z,c,a,opacity,dt=scaled(k,e,1200,1600,model,1)
    p=stamp[label,v]
    assert msha(z)==p['median'] and msha(opacity)==p['alpha'] and msha(c)==p['rgb']
    return depths(z[mask]),c[mask].clamp(0.,1.)
def analyze_pair(n,label,v,aux,truth,base,proposal):
    old,co=base;z,c=proposal;y=aux['z']
    eo=abs(old-y);err=abs(z-y);seen=y>0
    good=(err<=5.)&seen;prev=(eo<=5.)&seen;orig=old.isfinite();hit=z.isfinite()
    new=(~orig)&hit&seen;drop=orig&(~hit)&seen
    dc=(truth-co).square().mean(-1)-(truth-c).square().mean(-1)
    inc=(eo.clamp_max(200.)-err.clamp_max(200.))*seen
    stable=((z-old).abs()>5.)&orig&hit&seen
    cols=dict(n=torch.ones_like(y),valid=seen,oldhit=orig&seen,missing=(~orig)&seen,
        added=new,correct=new&good,far=new&(err>20),before=prev,after=good,drop=drop,
        harmed=prev&(~good),saved=(~prev)&good,replaced=stable,early=new&(z<y-5.),late=new&(z>y+5.),
        gain200=inc,gain5=(eo.clamp_max(5.)-err.clamp_max(5.))*seen,gainRGB=dc,lossRGB=(-dc).clamp_min(0))
    data=torch.stack([torch.bincount(aux['index'],weights=x.double(),minlength=2*len(ZONE)) for x in cols.values()],1)
    assert int(data[:,0].sum())==len(y)
    rows=[]
    for j,r in enumerate(arr(data)):
        if not r[0]:continue
        rows.append(dict(scan=n,arm=label,camera=v,region='core' if j%2 else 'outer',zone=ZONE[j//2],
               **dict(zip(cols,r.tolist()))))
    return rows
@torch.no_grad()
def test(n,tag,src,ev,ref,base,lock):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    for name,h in lock.items():assert receipt(n,name)[2]==h[str(n)]
    if (scene(n,tag)/'sealed.json').exists():
        d,q,h=receipt(n,tag);assert q['lock']==lock
        for p,h in q['files'].items():io.verified(d/p,h)
        return
    keys=receipt(n,src)[1]['arms'];d=out(n,tag);files={};rows=[]
    hs=assess_centers(n,d,src,keys)
    bank,proof=test_inputs(n,home()/'audit'/'transfermasks'/'source.json')
    def stamps(s):
        q=receipt(n,s)[1];assert q['proof']==proof
        with sealed(n,s,'fingerprint.csv').open() as f:
            return {(a['arm'],int(a['view'])):a for a in csv.DictReader(f)}
    parent=stamps(ref);trials=stamps(ev)
    origin,key=receipt(n,ref)[1]['arms'][base]
    assert receipt(n,ref)[1]['lock'][origin][str(n)]==receipt(n,origin)[2]
    assert receipt(n,ev)[1]['lock'][src][str(n)]==receipt(n,src)[2]
    w,A,ids=predict(n,origin,key);data=[]
    for v,k,e,im,y,sets in bank:
        mask=sets['fg'][0];aux=attribution(w,n,k,e,y,sets)
        a=ray_data(n,origin,base,v,k,e,A,parent,mask)
        data.append((v,k,e,mask,aux,im[mask],a))
    for arm in keys:
        _,B,_=predict(n,src,arm)
        for v,k,e,mask,aux,truth,old in data:
            b=ray_data(n,src,arm,v,k,e,B,trials,mask)
            rows+=analyze_pair(n,arm,v,aux,truth,old,b)
        table(d/'rays.csv',rows)
        R=[x for x in rows if x['arm']==arm]
        print('RAYS',n,arm,*[round(sum(x[k] for x in R)) for k in ('added','correct','saved','harmed','gainRGB')],
              round(time.monotonic()-t,2),flush=True)
    for f in d.glob('*.json'):files[f.name]=io.sha(f)
    finish(n,tag,d,files,__file__,lock=lock,arms=keys,proof=proof,geometry=hs,base=base,
         seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,type=int,choices=TRANSFER)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    p.add_argument('--ref',default='33TLightFull');p.add_argument('--base',default='bothrgb');a=p.parse_args()
    assert (home()/'33TSeal/frozen.json').is_file()
    ev=a.src+'Full';lock={k:freeze(k,TRANSFER) for k in (ev,a.src,a.ref)}
    cv2.setNumThreads(1);torch.set_num_threads(1)
    for n in a.scan:test(n,a.out,a.src,ev,a.ref,a.base,lock)
