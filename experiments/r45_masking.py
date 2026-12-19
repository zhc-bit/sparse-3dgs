"""45A4. Withhold visible patches as controlled proxies for later inpainting.
Identical condition checks at fixed coordinates do not establish geometric blindness.
No generation, unseen camera, external depth, mask or scanner records.
"""
from . import r45_calibration as D
from .r45_paths import R,P,rec,sh,SOURCES,source,path,meta
import numpy as np,cv2,hashlib,argparse,time,torch,gc
from scipy.spatial import cKDTree
DENSE={"24":"f4f9f73d76f1c7dd9f3175976f6dc05cb7ed24a31487b297cd198cb7d61301d3","37":"8b9ccb1cd154c6d3b858e4906b8a4920ced7a57fa376041a9c1a23b4734be644","40":"06fca7c71eae037b7f371d1917da67eeb4b0ef58002640790e7c0a9fb0e8a7d0","106":"e4a1140ea98291bd5f028df26104c2f1850370d05cf56af319e2d67b26051b99"}
DEPTHS=np.array([0,6,-6,12,-12],dtype='f8')*.001
def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def crop0(uv):
    # A mask on a fixed 32-pixel lattice. No subpixel centres in the interface.
    return np.rint(uv/32.).astype('i8')*32-256
def candidates(x,images,vis,K,E,part,h):
    y,u=np.mgrid[273:891:12,273:1279:12];q=np.column_stack([u.ravel(),y.ravel()])
    z=vis[1]['z'][y,u].ravel().astype('f8')
    xyz=P.unproject(q,z,K[1].astype('f8'),E[1].astype('f8'))
    m=(z>.2)
    ids=[m.sum()]
    for i in (1,0,2):
        t=D.state(xyz,vis[i],K[i],E[i],part['stable2'])
        lo=crop0(t['uv']);ok=(lo>=0).all(1)&(lo[:,0]+512<=1552)&(lo[:,1]+512<=1164)
        m&=t['same']&t['front']&(abs(t['margin'])<=3.)&ok
        ids.append(m.sum())
    tree=cKDTree(h['x'][h['centres']].astype('f8'));m&=tree.query(xyz)[0]>.03
    ids.append(m.sum());sel=np.where(m)[0]
    # Select by geometry and a public deterministic raster order, before reading RGB.
    rng=np.random.default_rng(451904+x.n)
    chosen=[]
    for j in rng.permutation(sel):
        if chosen and np.min(np.linalg.norm(xyz[chosen]-xyz[j],axis=1))<=.030:continue
        chosen.append(j)
        if len(chosen)==16:break
    return xyz[chosen],list(map(int,ids))
def interface(canvas,top,k,mask,seed):
    x,y=top;im=canvas[y:y+512,x:x+512].copy();assert im.shape==(512,512,3)
    im[mask]=127
    K=k.copy();K[:2,2]-=top
    noise=np.random.default_rng(seed).standard_normal((4,64,64),dtype=np.float32)
    return im,K,noise
def check(canvas,top,k,mask,seed):
    x,y=top;variants=[]
    for val in (0,255):
        w=canvas.copy();w[y:y+512,x:x+512][mask]=val
        variants.append(interface(w,top,k,mask,seed))
    original=interface(canvas,top,k,mask,seed)
    for res in variants:assert all(np.array_equal(a,b) for a,b in zip(original,res))
    return original
def samples(q,uv):
    return cv2.remap(q,uv.astype('f4'),None,cv2.INTER_LINEAR).astype('f8')/255.
def score(left,right):
    def prep(x):
        x=x-x.mean(1,keepdims=True);std=np.sqrt((x*x).mean(axis=(1,2)))
        return x/np.maximum(1.e-7,std)[:,None,None],std
    a,b=prep(left);x,y=prep(right)
    return (a*x).mean(axis=(1,2)),np.minimum(b,y)
def judge(a,b):
    c,t=score(a,b)
    g=c[0]-c[1:].max()
    return dict(ncc=float(c[0]),gap=float(g),texture=float(t[0]),best=int(np.argmax(c)),
        read=int(c[0]>=.8 and g>=.04 and t[0]>=.02))
def test(n,j,pt,images,K,E,mask):
    d=pt-P.center(E[1]);d/=np.linalg.norm(d)
    r=E[1,:3,:3];a,b=np.meshgrid(np.arange(-4,5)*.0008,np.arange(-4,5)*.0008)
    w=pt+DEPTHS[:,None,None]*d+(a.reshape(-1,1)*r[0]+b.reshape(-1,1)*r[1])[None]
    by=[];info=[];dest={}
    for i in range(3):
        uv,z=P.project(w.reshape(-1,3),K[i],E[i]);uv=uv.reshape(len(DEPTHS),81,2);assert z.min()>.2
        top=crop0(uv[0,40]);local=uv-top
        assert local.min()>0 and local.max()<511
        xx,yy=top;pic=np.ascontiguousarray(images[i][yy:yy+512,xx:xx+512])
        im,k,noise=check(images[i],top,K[i],mask,451904+n*100+j*3+i)
        assert np.array_equal((pic==im)[~mask],np.ones_like(pic[~mask],bool))
        u,v=local.reshape(-1,2).T;u=np.floor(u).astype('i8');v=np.floor(v).astype('i8')
        inside=all(mask[v+dv,u+du].all() for du in (0,1) for dv in (0,1))
        assert inside
        np.testing.assert_allclose(P.project(w.reshape(-1,3),k,E[i])[0],local.reshape(-1,2),rtol=0,atol=1.e-6)
        telea=cv2.inpaint(im,mask.astype('u1')*255,3.,cv2.INPAINT_TELEA)
        # A known surface copy remapped into each side, by the correct or a wrong plane.
        block=f'p{j:02d}s{i}'
        dest[block+'rgb']=im;dest[block+'K']=k;dest[block+'E']=E[i];dest[block+'noise']=noise
        info.append(dict(scan=n,task=j,source=SOURCES[i],x=int(xx),y=int(yy),image=sha(im),camera=sha(k),noise=sha(noise),mask=sha(mask),
            gt=sha(pic),unchanged=int(inside),rawMean=float(pic[mask].mean()),teleaMAE=float(np.abs(telea[mask].astype(float)-pic[mask]).mean())))
        by.append((samples(pic,local),samples(im,local),samples(telea,local)))
    x,y=by[0][0],by[2][0];ref=by[1][0]
    scores=[]
    for name,a,b in [('true',x,y),('empty',by[0][1],by[2][1]),('telea',by[0][2],by[2][2]),
                  ('wrongTexture',x,y[:,::-1]),('copyCorrect',x,np.repeat(x[0:1],len(x),axis=0)),
                  ('copyWrong',x,np.repeat(x[3:4],len(x),axis=0))]:
        q=judge(a,b)
        scores.append(dict(scan=n,task=j,method=name,ref_l1=float(abs(a[0]-ref[0]).mean()+abs(b[0]-ref[0]).mean())*.5,**q))
    return info,scores,dest
@torch.no_grad()
def run(n,tag):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    X,part,h,pin=source(n);prev=path(n,'dense1','45A-dense')
    rec.match(prev/'verified.json',DENSE[str(n)]);assert rec.verify(prev)['request']['scan']==n
    d=path(n,tag,'45A-masking')
    req=dict(scan=n,tag=tag,task=pin,source=X.req,prior=DENSE[str(n)],seed=451904,generated=0,
        depths_mm=[0,6,-6,12,-12],mask=160,crop=512,confirm=3.,pitch=12,**meta(__file__,D.__file__,R.eq.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    K,E,images,_=R.eq.gettrip(n,'K');K=K.astype('f8');E=E.astype('f8')
    real=[v for v in X.actual if v.key.startswith('matched-')]
    assert tuple(v.source for v in real)==SOURCES and all(np.array_equal(k,v.k) for k,v in zip(K,real))
    vis=[R.cpu(R.render(X.obj,v)) for v in real]
    pts,counts=candidates(X,images,vis,K,E,part,h)
    mask=np.zeros((512,512),bool);mask[176:336,176:336]=True
    data={'mask':mask};tr=[];checks=[];files=[d/'request.json']
    for j,pt in enumerate(pts):
        p,q,a=test(n,j,pt,images,K,E,mask);tr+=p;checks+=q;data.update(a)
    for name,vals in [('conditions',data),('audit',dict(centres=pts))]:
        f=d/(name+'.npz')
        with rec.produce(f) as stream:np.savez_compressed(stream,**vals)
        with np.load(f,allow_pickle=False) as a:assert all(np.array_equal(a[k],v) for k,v in vals.items())
        files.append(f)
    result=dict(scan=n,valid=counts[0],anchor=counts[1],left=counts[2],right=counts[3],separated=counts[4],chosen=len(pts),
        **{a:sum(x['read'] for x in checks if x['method']==a) for a in ['true','empty','telea','wrongTexture','copyCorrect','copyWrong']})
    assert result['empty']==0 and all(x['unchanged'] for x in tr)
    for f,t in [('summary',[result]),('checks',checks),('inputs',tr)]:
        if t:rec.table(d/(f+'.csv'),t);files.append(d/(f+'.csv'))
    rec.seal(d,req,files,summary=result,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('CONTROL45',*result.values(),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True);p.add_argument('--tag',required=True)
    a=p.parse_args();R.setup();cv2.setNumThreads(1)
    for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
