"""44D2c. Triangulate extra RGB photographs under calibrated local warps.
No depth, auxiliary veto image, scan, or evaluation camera is available in this fit.
"""
from . import r44_pairgate as P,r27_match as G
from .r44_pairgate import R,W,rec,sh,L,rk
import torch,numpy as np,cv2,time,argparse,gc
from scipy.spatial import cKDTree
def unit(x):return x/np.maximum(1.e-12,np.linalg.norm(x,axis=-1,keepdims=True))
def where(n,tag):return R.location(n,tag,'44D-rayfit')
def book(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(44)/'results'/'44D-rayfit-lock'/tag)
def flow(net,a,b):
    def T(x):return torch.as_tensor(x,device='cuda').permute(0,3,1,2).contiguous().float()*2.-1.
    f=net(T(a),T(b),num_flow_updates=12)[-1].permute(0,2,3,1)
    assert torch.isfinite(f).all()
    return sh.numpy(f).copy()
def grid(h,w):return np.stack(np.meshgrid(np.arange(w),np.arange(h)),axis=2).astype('f4')
def warp(image,x):
    return cv2.remap(image,x.astype('f4'),None,cv2.INTER_LINEAR)
def inside(uv,w,h):return (uv[...,0]>=4)&(uv[...,0]<w-5)&(uv[...,1]>=4)&(uv[...,1]<h-5)
def pairs(a,b,f,g,valid,focus):
    h,w=a.shape[:2];uv=grid(h,w);v=uv+f;back=v+warp(g,v)
    cyc=np.linalg.norm(back-uv,axis=-1)
    ok=inside(uv,w,h)&inside(v,w,h)&focus&valid[0]
    ok&=warp(valid[1].astype('f4'),v)>.999
    good=ok&(cyc<=1.)
    u,v=uv[good],v[good]
    def window(pic,x):
        y=cv2.cvtColor(pic,cv2.COLOR_RGB2GRAY)
        if not len(x):return np.empty(0),np.empty((0,49))
        offset=grid(7,7).reshape(-1,2)-3.
        samples=np.concatenate([warp(y,part[:,None]+offset[None]) for part in np.array_split(x,(len(x)//4096)+1) if len(part)])
        samples-=samples.mean(1,keepdims=True);sd=np.sqrt((samples**2).mean(1))
        return sd,samples/np.maximum(sd[:,None],1.e-7)
    sa,xa=window(a,u);sb,xb=window(b,v)
    ncc=(xa*xb).mean(1)
    texture=(np.minimum(sa,sb)>=5./255.)
    yes=texture&(ncc>=.8)
    return (u[yes].astype('f8'),v[yes].astype('f8'),ncc[yes],cyc[good][yes]),dict(domain=int(focus.sum()),
        eligible=int(ok.sum()),reciprocal=int(good.sum()),texture=int(texture.sum()),matched=int(yes.sum()))
def basis(k,e,c):
    a,b=[R.P.center(h) for h in e]
    normal=unit(unit(c-a)+unit(c-b))
    u=unit((b-a)-((b-a)@normal)*normal)
    v=unit(np.cross(normal,u))
    assert np.isclose(np.linalg.norm(v),1.)
    return np.stack([u,v],0)*.0004,normal
def project(c,M,i,uv,k,e):
    x=c+(uv.reshape(-1,2)-79.5)@M
    p,z=R.P.project(x,k[i],e[i]);assert (z>.1).all()
    return p.reshape(uv.shape)
def chips(c,M,k,e,rgb):
    maps=[project(c,M,i,grid(160,160).astype('f8'),k,e) for i in (0,1)]
    chips=[];valid=[]
    for I,uv in zip(rgb,maps):
        img=warp(I,uv);ok=inside(uv,1600,1200)
        img[~ok]=.5;chips.append(img)
        valid.append(cv2.erode(ok.astype('u1'),np.ones((7,7),'u1')).astype(bool))
    return np.stack(chips),np.stack(valid)
def candidates(c,M,normal,k,e,task,data):
    u,v,ncc,cycle=data
    if M is not None:u,v=[project(c,M,j,uv,k,e) for j,uv in enumerate([u,v])]
    if len(u):
        q=cv2.triangulatePoints(k[0]@e[0,:3],k[1]@e[1,:3],np.ascontiguousarray(u.T),np.ascontiguousarray(v.T)).T
    else:q=np.empty((0,4))
    h=q[:,3];good=np.isfinite(q).all(1)&(abs(h)>1.e-10)
    x=q[:,:3]/np.where(good,h,1.)[:,None];errors=[];dirs=[]
    for i,t in enumerate([u,v]):
        uv,z=R.P.project(x,k[i],e[i]);delta=np.linalg.norm(uv-t,axis=1)
        good&=inside(t,1600,1200)&(z>.1)&(delta<=1.)
        errors.append(delta);dirs.append(unit(x-R.P.center(e[i])))
    angle=np.degrees(np.arccos(np.clip((dirs[0]*dirs[1]).sum(1),-1.,1.)))
    good&=angle>3.;dist=np.linalg.norm(x-c,axis=1)
    mask=good&(dist<=.015)
    d=dict(x=x[mask],a=u[mask],b=v[mask],ncc=ncc[mask],cycle=cycle[mask],err=np.maximum(*errors)[mask],
        angle=angle[mask],offset=(x[mask]-c)@normal*1000.,task=np.full(int(mask.sum()),task,'i4'))
    y=d['x'];l=len(y);r=np.zeros(l,'i4');spectrum=np.zeros((l,3));disk=np.zeros(l,bool)
    if l:
        tree=cKDTree(y);near=tree.query_ball_point(y,.003);r=np.array(list(map(len,near)),'i4')
        for j,ix in enumerate(near):
            if len(ix)<5:continue
            points=(y[ix]-y[ix].mean(0))*1000.
            a=np.linalg.eigvalsh(points.T@points/len(ix));spectrum[j]=a
            disk[j]=a[1]>.04 and a[0]<=.25*a[1]
    d.update(neighbours=r,spectrum=spectrum,disk=disk)
    cells=lambda ix:len(np.unique(np.floor(y[ix]*1000.).astype('i8'),axis=0))
    z=dict(triangulated=int(good.sum()),sphere=l,coherent=int((r>=5).sum()),cells=cells(r>=5),
        disk=int(disk.sum()),planarCells=cells(disk),planeNear=int((abs(d['offset'])<.5).sum()))
    return d,z
def focus(c,k,e):
    corners=c+(np.indices((2,2,2)).reshape(3,-1).T*2.-1.)*.015
    uv,z=R.P.project(corners,k,e);assert z.min()>.1
    x,y=np.floor(uv.min(0)).astype(int);u,v=np.ceil(uv.max(0)).astype(int)
    mask=np.zeros((1200,1600),bool)
    if u>=0 and v>=0:mask[max(0,y):min(1200,v+1),max(0,x):min(1600,u+1)]=True
    return mask
def payload(n,tag):
    d=where(n,tag);r=rec.verify(d);a=rk.arr(d/'pairs.npz')
    assert r['request']['cameras']==[46,42] and r['digest']==L.digest(a) and r['request']['scan']==n
    assert r['request']['anchors']==P.controls()['book'][str(n)]['digest']
    return r,a
@torch.no_grad()
def run(n,tag,net):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    o,h,_=W.source(n,'tasks1',P.controls());centres=h['x'][h['centres']].astype('f8')
    k,e,rgb,proof,_=P.actual(n,'fit','D2a')
    k=sh.numpy(k).astype('f8');e=sh.numpy(e).astype('f8');rgb=sh.numpy(rgb)
    assert rgb.shape==(2,1200,1600,3) and centres.shape==(24,3)
    req=dict(scan=n,tag=tag,cameras=list(P.PAIRS['fit']),rgb=proof,pose=P.CAMPIN,anchors=o['hash'],steps=12,
        raft=G.SHA,pitch=.0004,width=160,radius=.015,ncc=.8,texture=5.,mutual=1.,minangle=3.,support=5,
        **W.protocol(__file__,P.__file__,G.__file__))
    d=where(n,tag)
    if (d/'verified.json').exists():rec.verify(d,req);payload(n,tag);return
    rec.put(d/'request.json',req)
    rows=[];a={'centres':centres,'K':k,'E':e}
    f=flow(net,rgb[:1],rgb[1:])[0];g=flow(net,rgb[1:],rgb[:1])[0]
    ones=np.ones((1200,1600),bool)
    for arm in ('Direct','Plane'):
        points=[]
        for p in range(0,24,4):
            cs=centres[p:p+4];bases=[basis(k,e,c) for c in cs]
            if arm=='Plane':
                tmp=[chips(c,b[0],k,e,rgb) for c,b in zip(cs,bases)]
                z=np.stack([v[0] for v in tmp]);bf=flow(net,z[:,0],z[:,1]);bg=flow(net,z[:,1],z[:,0])
            for j,(c,(M,normal)) in enumerate(zip(cs,bases)):
                t=p+j
                if arm=='Plane':
                    I,mask=tmp[j];data,counts=pairs(*I,bf[j],bg[j],mask,np.ones((160,160),bool))
                else:
                    data,counts=pairs(*rgb,f,g,(ones,ones),focus(c,k[0],e[0]));M=None
                q,stats=candidates(c,M,normal,k,e,t,data);points.append(q)
                rows.append(dict(scan=n,arm=arm,task=t,**counts,**stats))
        a.update({arm+'_'+key:np.concatenate([v[key] for v in points]) for key in points[0]})
        x=[r for r in rows if r['arm']==arm]
        print('TRI44C',n,arm,*(sum(r[key] for r in x) for key in ('matched','triangulated','sphere','coherent','cells','disk')),
            sum(r['coherent']>0 for r in x),sum(r['disk']>0 for r in x),flush=True)
    rec.table(d/'tasks.csv',rows);rk.pack(d/'pairs.npz',**a)
    rec.seal(d,req,[d/f for f in ('request.json','tasks.csv','pairs.npz')],digest=L.digest(a),seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    payload(n,tag);print('RAYFIT44',n,rec.sha(d/'verified.json'),flush=True)
def seal(tag):
    b={}
    for n in rec.DEV:
        doc,_=payload(n,tag);assert doc['request']['commit']==W.protocol()['commit']
        b[str(n)]=rec.sha(where(n,tag)/'verified.json')
    req=dict(tag=tag,book=b,cameras=[46,42],**W.protocol(__file__,P.__file__,G.__file__))
    d=book(tag);rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json'])
    rec.verify(d,req);print('LOCKRAY44',tag,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    p.add_argument('--seal',action='store_true');a=p.parse_args();cv2.setNumThreads(1)
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;R.setup();net=G.getnet()
        for n in a.scan:run(n,a.tag,net);gc.collect();torch.cuda.empty_cache()
