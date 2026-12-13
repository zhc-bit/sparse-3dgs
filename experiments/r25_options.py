"""25A2. Export independent hypotheses and test calibrated tile visibility in the full scene."""
from .r25_atlas import *
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation,Slerp
POSES=(.6,.8,1.)
SIZES=((504,672),(256,256))
def lens(n,v,f,h):
    k,a=calib(n,25);l,b=calib(n,v)
    if f==1.:R=b.copy();K=l.copy()
    else:
        rots=Rotation.from_matrix(np.stack([a[:3,:3],b[:3,:3]]))
        r=Slerp([0,1],rots)(f).as_matrix()
        center=lambda x: -x[:3,:3].T@x[:3,3]
        R=np.eye(4);R[:3,:3]=r;R[:3,3]=-r@((1-f)*center(a)+f*center(b))
        K=(1-f)*k+f*l
    if h==256:
        a=256./1200.;K=np.array([[a,0,(.5-200)*a-.5],[0,a,.5*a-.5],[0,0,1.]])@np.diag([1/SCALE,1/SCALE,1])@K
    return K,R
def layerbank(Q):
    G={}
    for v,(z,c,col,k,e) in Q.items():
        G[v]=form(z,k,e,col)[0]
        assert len(G[v][0])==H*W
    return G
def crop(G,ix):return tuple(x[ix] for x in G)
def tiles(n,L,src):
    # Dense coverage of each connected component. Superset is fixed before action tests.
    bank=[];all_counts=[]
    for v in TARGETS:
        with np.load(verified25(n,src,f'field{v}.npz')) as z:
            labels=z['component'].ravel()
            ih=z['hit'].ravel()
            assert np.array_equal(labels>=0,z['reveal'].ravel())
        xyz=L[v][0].double().cpu().numpy()
        x=labels[labels>=0]
        for k in np.flatnonzero(np.bincount(x)>=64):
            ids=np.flatnonzero(labels==k);p=xyz[ids];tree=cKDTree(p)
            _,i=np.unique(np.floor(p/.004).astype(int),axis=0,return_index=True)
            index=tree.query_ball_point(p[i],r=.014,workers=1)
            for j,idx in zip(i,index):
                if len(idx)<64:continue
                selected=np.sort(ids[idx])
                score=len(idx)+int(ih[selected].clip(0,2).sum())
                bank.append((score,v,int(ids[j]),p[j],selected))
        all_counts.append(len(bank))
    out=[]
    for item in sorted(bank,key=lambda t:(-t[0],t[1],t[2])):
        if all(np.linalg.norm(item[3]-a[3])>=.030 for a in out):out.append(item)
        if len(out)==32:break
    return out,len(bank)
def export(d,i,v,p,center,sel,L):
    f=f'option{i}.npz';A=crop(L[v],sel)
    # Topology on the actual induced projection domain, without bridging across gaps.
    index=np.full(H*W,-1,np.int32);index[sel]=np.arange(len(sel))
    ix=sel[(sel%W<W-1)&(sel//W<H-1)]
    q=np.stack([index[ix+j] for j in (0,1,W,W+1)],-1)
    tr=np.concatenate([q[:,[0,2,3]],q[:,[0,3,1]]])
    tr=tr[(tr>=0).all(1)]
    pts=A[0].cpu().numpy()
    edges=pts[tr]-pts[tr[:,[1,2,0]]]
    tr=tr[(np.linalg.norm(edges,axis=2).max(1)<=.008)]
    io.npz_atomic(d/f,cam=np.array(v),anchor=np.array(p),xyz=center,indices=sel,tri=tr,
                   **{k:b.cpu().numpy() for k,b in zip('XQSCA',A)})
    with np.load(d/f) as u:
        B=tuple(T(u[k]) for k in 'XQSCA')
        assert digest(B)==digest(A) and np.array_equal(u['indices'],sel)
        assert np.allclose(B[0].cpu().numpy()[np.where(sel==p)[0][0]],center)
    return f,B,len(tr)
def render0(cam,G):
    a=render(cam,*G)
    return {k:a[k] for k in ('rgb','depth','alpha')}
def source_risk(n,i,C,G):
    rows=[]
    for a,r,o in C:
        t=render0(r,G)
        valid=(o['alpha']>=.5)&(o['depth']>.01)
        seen=(t['alpha']>=.5)&(t['depth']>.01)
        diff=(o['depth']-t['depth']).abs()*1000.
        db=(o['rgb']-t['rgb']).abs()*255.
        rows.append(dict(scan=n,task=i,cam=int(a),boundary=int((valid!=seen).sum()),rgb2=int((db>2.).any(-1).sum()),
             rgbmax=float(db.max()),rgbmean=float(db.mean()),m02=int((valid&seen&(diff>.2)).sum()),
             m5=int((valid&seen&(diff>5.)).sum()),dmax=float(diff[valid&seen].max())))
    return rows
def valid_poses(n,G):
    P={}
    for h,w in SIZES:
        for v in TARGETS:
            for step,f in enumerate(POSES):
                K,E=lens(n,v,f,h);c=calibration(K,E,h,w)
                P[h,v,step]=(c,render0(c,G))
    return P
def delta(o,t):
    valid=(o['alpha']>=.5)&(o['depth']>.01)
    seen=(t['alpha']>=.5)&(t['depth']>.01)
    diff=(o['depth']-t['depth'])*1000.
    new=seen&(~valid|(diff>5.))
    rgb=(o['rgb']-t['rgb']).abs().mean(-1)*255.
    return new,rgb,valid
def compare(n,i,full,P):
    for (h,v,s),(c,o) in P.items():
        t=render0(c,full)
        new,rgb,valid=delta(o,t)
        m=new.byte().cpu().numpy()
        size=int(m.sum());width=0.
        if size:
            width=2.*float(cv2.distanceTransform(np.pad(m,1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE).max())-1.
        yield dict(scan=n,task=i,cam=v,step=s,h=h,count=size,width=width,ok=int(size>=64 and width>=4.),
          rgb5=int((new&(rgb>5.)).sum()),holes=int((new&~valid).sum()),rgb_mean=float(rgb[new].mean()) if size else 0.)
def routes(rows,h):
    good=[]
    for v in TARGETS:
        R=[x for x in rows if x['h']==h and x['cam']==v]
        if sum(x['ok'] for x in R)>=2:good.append(v)
    return good
def frame_sources(w,G):
    R=[]
    for i,a in enumerate(IDS):
        c=calibration(w['K'][i],w['E'][i],H,W);R.append((a,c,render0(c,G)))
    return R
def good_source(R):return all(x['boundary']+x['m02']+x['rgb2']==0 for x in R)
@torch.no_grad()
def run(n,out,src,prior):
    st=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out25(n,out);w,z0,G,Q=seed_scene(n);sig=digest(G)
    assert sig==b25(n,src)[1]['parent']
    L=layerbank(Q);bank,total=tiles(n,L,src)
    print('BANK',n,total,len(bank),flush=True)
    Z=[];B=[];S=[];files={}
    C=frame_sources(w,G);P=valid_poses(n,G)
    for i,(score,v,p,center,sel) in enumerate(bank):
        f,layer,ntri=export(d,i,v,p,center,sel,L)
        files[f]=io.sha(d/f)
        obj=fuse([G,layer]);assert digest(crop(obj,slice(0,len(G[0]))))==sig
        test=source_risk(n,i,C,obj);S.extend(test);safe=good_source(test)
        measures=list(compare(n,i,obj,P));B.extend(measures)
        work=routes(measures,H);small=routes(measures,256)
        both=sorted(set(work)&set(small))
        Z.append(dict(scan=n,task=i,cam=v,anchor=p,score=score,N=len(sel),faces=ntri,safe=int(safe),
             work=len(work),small=len(small),paired=len(both),peers=len(set(work)-{v}),peer256=len(set(small)-{v}),
             bothpeer=len(set(both)-{v}),admit=int(safe and ntri>0 and bool(set(both)-{v})),
             action=digest(obj),restore=sig,source=f))
        for fname,data in [('tasks',Z),('views',B),('source',S)]:table(d/(fname+'.csv'),data)
        io.put(d/'progress.json',dict(scan=n,last=i,files=files,prior=prior))
        print('TASK',n,i,v,len(sel),safe,work,small,round(time.monotonic()-st,2),flush=True)
    assert len(S)==len(Z)*3 and len(B)==len(Z)*48
    if Z:
        for f in ['tasks.csv','views.csv','source.csv']:files[f]=io.sha(d/f)
    assert digest(G)==sig
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),prior=prior,src=src,proposed=total,tasks=len(Z),
          parent=sig,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(Z),sum(x['admit'] for x in Z),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',default='25A1');p.add_argument('--out',default='25A2');a=p.parse_args()
    prior=lock25(a.src)
    for n in a.scan:run(n,a.out,a.src,prior)
