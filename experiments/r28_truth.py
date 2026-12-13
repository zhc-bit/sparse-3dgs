"""28D5. Post-freeze photo depth evaluation. Do not import from reconstruction.
Use only audited selected members of the same depth ZIP as the second round.
"""
from .r28_tracks import out28,b28,verified28,lock28,NS,IDS,TARGETS,io,folder,lens,table
from .r20_close import rows
from .r10_strata import reference
from .heldout_surface_truth import acquire,selected_info,RangeReader,ARCHIVES,atomic_json
from .r25_tracks import project
from scipy.ndimage import minimum_filter,maximum_filter
from pathlib import Path
from contextlib import ExitStack
import zipfile,hashlib,json,numpy as np,time,argparse

def fetch(stage):
    sealed=lock28(stage);t=time.monotonic()
    selected=[n for n in NS if b28(n,stage)[1]['tasks']]
    root=folder('R28')/'audit28';root.mkdir(exist_ok=True)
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

def read_truth(n,lock):
    d=folder('R28')/'audit28'/f'scan{n}';info=io.read(d/'data.json')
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

def occ(anchors,X):
    # Conservative observed/occluded labels with a 3x3 depth guard.
    # Out of frame and unavailable support never count as fully occluded.
    h=np.ones(len(X),bool);seen=np.zeros_like(h);free=np.zeros_like(h)
    for k,e,g,lo,hi in anchors:
        p,z=project(k,e,X);z=z*1000
        u,v=np.rint(p).astype(int).T
        inside=(u>=1)&(v>=1)&(u<1599)&(v<1199)&(z>0)
        y,x=np.clip(v,0,1199),np.clip(u,0,1599)
        valid=inside&(lo[y,x]>0)
        h&=valid&(z>hi[y,x]+5.)
        seen|=inside&(g[y,x]>0)&(np.abs(g[y,x]-z)<=5.)
        free|=valid&(z<lo[y,x]-5.)
    assert not (h&(seen|free)).any()
    return h,seen,free

def rays(n,v,fields,g,anchors,i):
    y,x=np.where(fields['mask'][i]);py=np.floor((y+.5)*1200./256.).astype(int);px=np.floor((x+.5)*1200./256.).astype(int)+200
    z=g[py,px].astype(float)
    z0,z1=[fields[k][i,y,x].astype(float) for k in ('before','after')]
    assert (z1>0).all()
    k,e=lens(n,v,1.,504);k=np.diag([1/.42,1/.42,1.])@k
    R=np.c_[px,py,np.ones(len(y))]@np.linalg.inv(k).T@e[:3,:3];O=-e[:3,3]@e[:3,:3]
    h,seen,free=occ(anchors,O+R*z[:,None]*.001)
    ah,aseen,afree=occ(anchors,O+R*z1[:,None]*.001)
    err0=np.where(z0>0,np.minimum(np.abs(z-z0),200.),200.)
    err1=np.minimum(np.abs(z-z1),200.)
    ok=z>0
    return dict(c=np.ones(len(z)),valid=ok,strict=ok&h,seen=ok&seen,unknown=ok&~(h|seen),conflict=ok&free,
           proposal_hidden=ah,proposal_seen=aseen,proposal_free=afree,holes=ok&(z0<=0),gain=(err0-err1)*ok,
           before=err0*ok,after=err1*ok,net5=((err1<=5.).astype(int)-(err0<=5.).astype(int))*ok,
           hurt=ok&(err0<=20.)&(err1>20.),rescue=ok&(err0>20.)&(err1<=20.),within5=ok&(err1<=5.),bad=ok&(err1>20.),
           strict_gain=(err0-err1)*ok*h,strict5=ok&h&(err1<=5.),strictbad=ok&h&(err1>20.),
           strict_hurt=ok&h&(err0<=20.)&(err1>20.),strict_rescue=ok&h&(err0>20.)&(err1<=20.))

def evaluate(n,src,out,lock):
    d=out28(n,out);t=time.monotonic();A=[];B=[];C=[];files={};sig={}
    if b28(n,src)[1]['tasks']:
        depths,anchors,sig=read_truth(n,lock)
        Y=rows(verified28(n,src,'profile.csv'))
        for j in sorted(set(int(r['task']) for r in Y)):
            with np.load(verified28(n,src,'pred%d.npz'%j)) as z:fields={k:z[k] for k in z}
            stats={}
            for i,v in enumerate(fields['view'].tolist()):
                s=rays(n,v,fields,depths[v],anchors,i)
                stats[v]={k:float(x.sum()) for k,x in s.items()}
                A.append(dict(scan=n,task=j,view=v,**stats[v]))
            assert set(stats)==set(TARGETS)
            for k in ['exact','src1','pooled']:
                P=[r for r in Y if int(r['task'])==j and r['kind']==k]
                assert len(P)==5
                p=P[0];sel=[int(p['v1']),int(p['v2'])]
                for part in ['pair','other','all']:
                    views=[v for v in stats if part=='all' or (v in sel)==(part=='pair')]
                    U={key:sum(stats[v][key] for v in views) for key in stats[sel[0]]}
                    eligible=sum(stats[v]['valid']>=32 for v in views)>=2
                    pos=int(eligible and U['within5']>=.8*U['valid'] and U['gain']>0)
                    neg=int(eligible and U['bad']>=.8*U['valid'] and U['gain']<0)
                    a=dict(scan=n,task=j,kind=k,part=part,v1=sel[0],v2=sel[1],eligible=int(eligible),pos=pos,neg=neg,**U)
                    B.append(a)
                    for r in P:
                        C.append(dict(**a,method=r['method'],accept=int(r['verified']),mm=r['joint'],margin=r['margin'],peak=r['peak']))
    for name,R in [('views',A),('truth',B),('decisions',C)]:
        if R:table(d/(name+'.csv'),R);files[name+'.csv']=io.sha(d/(name+'.csv'))
    io.put(d/'sealed.json',dict(scan=n,src=src,code=io.sha(Path(__file__)),inputs=lock,files=files,truth=sig,
               rows=len(C),seconds=time.monotonic()-t))
    print('DONE',n,len(A),len(B),len(C),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--src',default='28D3');p.add_argument('--out',default='28D5')
    p.add_argument('--fetch',action='store_true');a=p.parse_args()
    if a.fetch:fetch(a.src)
    else:
        lock=lock28(a.src)
        for n in NS:evaluate(n,a.src,a.out,lock)

