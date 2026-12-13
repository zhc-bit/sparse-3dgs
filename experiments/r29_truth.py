"""29C2. Audit query fields against physical reference depths after all estimates are frozen.
Reuse the already verified files for scans 37,40,106. Only scan 24 is added.
"""
from .r28_truth import *
from .r29_path import out29,b29,verified29,lock29

def locks():
    return {s:lock29(s) for s in ['29C1a','29C1b']}
def fetch24():
    sealed=locks();t=time.monotonic()
    selected=[24]
    root=folder('R29')/'audit29';root.mkdir(exist_ok=True)
    r2=folder('R2')/'data'
    prev={n:io.read(r2/'frozen-surface-truth'/f'scan{n}'/'truth.json') for n in selected}
    with ExitStack() as stack:
        stream=stack.enter_context(RangeReader(ARCHIVES['depth']))
        a=stack.enter_context(zipfile.ZipFile(stream))
        central=[(i.filename,i.file_size,i.compress_size,i.CRC) for i in a.infolist()]
        sig=hashlib.sha256(json.dumps(central,separators=(',',':')).encode()).hexdigest()
        assert all(prev[n]['zip_directory_sha256']==sig and prev[n]['archive']==ARCHIVES['depth'] for n in selected)
        print('PIN',len(central),sig,flush=True)
        for n in selected:
            d=root/f'scan{n}';d.mkdir(exist_ok=True);p=d/'data.json'
            old=io.read(p) if p.exists() else {}
            known=old.get('views',{})
            assert not old or (old['digest']==sig and old['lock']==sealed)
            for v in TARGETS:
                if str(v) in known:
                    u=known[str(v)];io.verified(d/u['file'],u['sha256'])
                else:
                    name=f'depth_map_{v:04d}.pfm';info=selected_info(a,n,v)
                    existing=r2/'scan40-all-holdout'/f'scan{n}'/name
                    u=dict(file=name,**acquire(a,info,d/name,existing));known[str(v)]=u
                    atomic_json(p,dict(scan=n,views=known,lock=sealed,digest=sig,archive=ARCHIVES['depth']))
                print('PFM',n,v,u['source'],u['sha256'],round(time.monotonic()-t,2),flush=True)
    print('DONE',len(selected)*len(TARGETS),flush=True)

def read24(n,lock):
    d=folder('R29')/'audit29'/f'scan{n}';info=io.read(d/'data.json')
    assert info['lock']==lock and len(info['views'])==len(TARGETS)
    a={};sig={}
    for v in TARGETS:
        u=info['views'][str(v)]
        with io.verified(d/u['file'],u['sha256']).open('rb') as f:
            assert f.readline().strip()==b'Pf' and f.readline().split()==[b'1600',b'1200'] and float(f.readline())==-1.
            g=np.fromfile(f,'<f4').reshape(1200,1600)[::-1]
            assert np.isfinite(g).all()
        a[v]=g;sig[str(v)]=u['sha256']
    anchors=[]
    for cam in IDS:
        g,h=reference(n,cam);sig[str(cam)]=h
        k,e=lens(n,cam,1.,504);k=np.diag([1/.42,1/.42,1.])@k
        im=np.where(np.isfinite(g)&(g>0),g,0.)
        anchors.append((k,e,im,minimum_filter(im,3),maximum_filter(im,3)))
    return a,anchors,sig


def reference29(n,v,Y,anchors):
    grid=np.indices((256,256));py=np.floor((grid[0]+.5)*1200./256.).astype(int)
    px=np.floor((grid[1]+.5)*1200./256.).astype(int)+200
    z=Y[py,px].astype(float)
    k,e=lens(n,v,1.,504);k=np.diag([1/.42,1/.42,1.])@k
    X=np.stack([px,py,np.ones_like(px)],-1)@np.linalg.inv(k).T@e[:3,:3]
    X=X*(z*.001)[...,None]-e[:3,3]@e[:3,:3]
    h,o,b=occ(anchors,X.reshape(-1,3))
    h,o,b=[x.reshape(256,256)&(z>0) for x in (h,o,b)]
    return z,h,o,b
def score29(z,old,y,h,o,active,hidden,seen,free,region):
    selected=active&region;ok=(y>0)&region
    v=ok&selected
    e0=np.where(old>0,np.minimum(200.,np.abs(old-y)),200.)
    e1=np.where(z>0,np.minimum(200.,np.abs(z-y)),200.)
    n=lambda g:int((v&g).sum())
    r=ok&~active
    return dict(region=int(region.sum()),valid=int(ok.sum()),active=int(selected.sum()),labeled=int(v.sum()),
            holes=n(old<=0),strict=n(h),seen=n(o),unknown=n(~h&~o),free_pred=n(free),seen_pred=n(seen),hidden_pred=n(hidden),
            strict_total=int((ok&h).sum()),hole_total=int((ok&(old<=0)).sum()),missed_hole=int((r&(old<=0)).sum()),
            old5=n(e0<=5.),new5=n(e1<=5.),bad20=n(e1>20.),hurt20=n((e0<=20.)&(e1>20.)),rescue20=n((e0>20.)&(e1<=20.)),
            strict5=n(h&(e1<=5.)),strictbad=n(h&(e1>20.)),strict_holes=n(h&(old<=0)),strict_hurt=n(h&(e0<=20.)&(e1>20.)),
            strict_pred=n(hidden&h),strict_pred5=n(hidden&h&(e1<=5.)),hidden_bad=n(hidden&(e1>20.)),hidden5=n(hidden&(e1<=5.)),
            hole5=n((old<=0)&(e1<=5.)),holebad=n((old<=0)&(e1>20.)),correct_lost=n((e0<=5.)&(e1>5.)),
            gain=float((e0[v]-e1[v]).sum()),gain_valid=float((e0[v&(old>0)]-e1[v&(old>0)]).sum()),
            gain_strict=float((e0[v&h]-e1[v&h]).sum()),before=float(e0[v].sum()),after=float(e1[v].sum()),
            base=float(e0[ok].sum()),strict_base=float(e0[h&ok].sum()))
def evaluate29(n,out,lock,oldlock):
    d=out29(n,out);t=time.monotonic();A=[];B=[];files={};sig={}
    depth,anchors,sig=read24(n,lock) if n==24 else read_truth(n,oldlock)
    td={}
    if b28(n,'28D3')[1]['tasks']:
        Y=rows(verified28(n,'28D3','profile.csv'))
        for j in sorted(set(int(r['task']) for r in Y)):
            with np.load(verified28(n,'28D3','pred%d.npz'%j)) as z:
                td[j]={int(cam):(mv,af) for cam,mv,af in zip(z['view'],z['mask'],z['after'])}
    for v in TARGETS:
        y,h,o,b=reference29(n,v,depth[v],anchors)
        masks=[u[v][0] for u in td.values()]
        candidate=np.logical_or.reduce(masks) if masks else np.zeros_like(h)
        for src in lock:
            with np.load(verified29(n,src,f'view{v}.npz')) as f:data={k:f[k] for k in f}
            before=data['before'];reg=np.ones_like(h)
            for method in ('direct','center','stable'):
                z=data[method];cnt=data[method+'_count']
                flags=[data[method+'_'+x] for x in ['hidden','seen','free']]
                for m in range(1,8):
                    meta=dict(scan=n,view=v,src=src,method=method,minviews=m)
                    good=(cnt>=m)&(z>0);region={'all':reg,'old_add':candidate,'outside':~candidate}
                    if method=='stable':region.update(predhidden=flags[0],predunknown=~(flags[0]|flags[1]|flags[2]),
                         kept=~flags[2],predseen=flags[1],predfree=flags[2])
                    for k,r in region.items():
                        A.append(dict(**meta,where=k,**score29(z,before,y,h,o,good,*flags,r)))
                    if method=='stable' and m in [1,2,3,4]:
                        for j,parts in td.items():
                            r,af=parts[v];u=r&good&(y>0)
                            B.append(dict(**meta,task=j,**score29(z,before,y,h,o,good,*flags,r),
                               agree5=int((u&(abs(z-af)<=5.)).sum()),origin5=int((u&(abs(y-af)<=5.)).sum()),
                               originbad=int((u&(abs(y-af)>20.)).sum())))
        print('AUDIT',n,v,int((y>0).sum()),int(h.sum()),int(candidate.sum()),len(A),round(time.monotonic()-t,2),flush=True)
        table(d/'summary.csv',A)
        if B:table(d/'options.csv',B)
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,files=files,inputs=lock,historical=oldlock,truth=sig,code=io.sha(Path(__file__)),
         rows=len(A),tasks=len(B),seconds=time.monotonic()-t))
    print('DONE',n,len(A),len(B),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',choices=NS,type=int)
    p.add_argument('--fetch24',action='store_true');p.add_argument('--out',default='29C2')
    a=p.parse_args()
    if a.fetch24:fetch24()
    else:
        assert a.scan
        L=locks();old=lock28('28D3')
        for n in a.scan:evaluate29(n,a.out,L,old)
