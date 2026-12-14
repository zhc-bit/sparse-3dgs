"""R34A. Physical measurements from the three original sensors, without the internal crop.
Sealed R32 inputs are read-only. R33 carries the different field-of-view matched control.
"""
from .r33_optical import *
from . import r33_optical as old
from .r32_sources import raw as sensor, _read
from .r33_challenge import cycle,stack_33,grid_33,position,cost,gather,choose
import cv2
def home():return folder('R34')
def scene(n,tag):
    if tag.startswith('32'):return prior.scene(n,tag)
    if tag.startswith('33'):return old.scene(n,tag)
    assert n in SPLIT and tag.startswith('34') and tag.replace('_','').isalnum()
    d=home()/tag/f'scan{n}';assert d==scoped(d)
    return d
def out(n,tag):
    assert tag.startswith('34')
    d=scene(n,tag);d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def receipt(n,tag):
    d=scene(n,tag);f=d/'sealed.json';q=io.read(f)
    assert q['scan']==n and q['stage']==tag
    return d,q,io.sha(f)
def sealed(n,tag,name):
    d,q,h=receipt(n,tag)
    return io.verified(scoped(d/name),q['files'][name])
def get(n,tag,name):
    with np.load(sealed(n,tag,name+'.npz'),allow_pickle=False) as f:return {k:f[k] for k in f}
def finish(n,tag,d,files,code,**meta):
    assert tag.startswith('34') and d==scene(n,tag) and not (d/'sealed.json').exists()
    for f in d.glob('*.csv'):files[f.name]=io.sha(f)
    io.put(d/'sealed.json',dict(scan=n,stage=tag,files=files,code=io.sha(Path(code)),**meta))
def freeze(tag,ns):
    ns=list(ns);proof={str(n):receipt(n,tag)[2] for n in ns}
    if tag.startswith('34'):
        p=home()/tag/('lock-'+'-'.join(map(str,ns))+'.json')
        if p.exists():assert io.read(p)==proof
        else:io.put(p,proof)
    return proof

def source(n,tag=''):
    assert n in SPLIT
    if tag.startswith('34E'):
        s='34E' if n in DEV else '34ET'
        return tuple(s+v for v in ['Input','Field','Solve'])
    if n in DEV:return ('32A1','32C2Full','32C3FullAll')
    return ('34TInput','34TField','34TSolve')
def crop_source(n):return old.source(n)
def full_payload(n,tag=''):
    j,c,s=source(n,tag);q=receipt(n,s)[1]
    assert q['source']==receipt(n,j)[2] and q['inputs']==j
    assert q['parent']==receipt(n,c)[2] and q['correspondence']==c
    a=get(n,j,'full_std');b=get(n,s,'middle');G=build(a,b['z'],b['rgb'])
    assert digest(G)==q['states']['middle']['digest']
    return a,b,G
def original34(n,matched):
    K,E,paths,hs=sensor(n,SOURCES)
    if not matched:return (K,E,paths,hs),(1200,1600),{}
    import csv
    from scipy.spatial.transform import Rotation
    d=scene(n,'34M' if n in DEV else '34MT');p=d/'native'
    with (d/'resolved.csv').open() as r:qa=list(csv.DictReader(r))
    assert len(qa)==3 and {int(u['source']) for u in qa}==set(SOURCES)
    rec=io.read(scoped(p/'round2-sfm.json'))
    assert rec['fingerprint']['manifest']==io.sha(d/'input/input.json')
    assert io.read(d/'input/input.json')['inputs']==hs
    cal=p/'sparse/0';H=[];files=[];signature=[];size=[]
    info={int(x[0]):x for x in [t.split() for t in (cal/'cameras.txt').read_text().splitlines() if 'PINHOLE' in t]}
    extr={int(x[9][:-4]):x for x in [t.split() for t in (cal/'images.txt').read_text().splitlines() if t.endswith('.png')]}
    for j,v in enumerate(SOURCES):
        row,=[u for u in qa if int(u['source'])==v]
        a=extr[v];b=info[int(a[8])]
        rr=Rotation.from_quat(list(map(float,[*a[2:5],a[1]]))).as_matrix()
        t=np.asarray(a[5:8],float)
        assert abs(rr-E[j,:3,:3]).max()<1.e-6 and abs(t-E[j,:3,3]).max()<1.e-6
        f='images/'+a[9];key=rec['artifacts'][f]
        arc=io.verified(scoped(p/f),key);assert key==row['image'] and hs[1+j]==row['raw']
        fx,fy,cx,cy=map(float,b[4:]);h,w=int(b[3]),int(b[2]);assert 4*h==3*w
        size.append((h,w));H.append(np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]))
        files.append(str(arc));signature.append(key)
    assert len(set(size))==1
    hashes={f.name:io.sha(f) for f in (cal/'cameras.txt',cal/'images.txt',d/'resolved.csv')}
    return (np.stack(H),E,files,signature),size[0],hashes
def photos(n,w):
    matched=bool(w.get('matched',False))
    (K,E,paths,hs),(h,b),record=original34(n,matched)
    np.testing.assert_allclose(w['E'],E,rtol=0,atol=1.e-6)
    np.testing.assert_allclose(w['K'],np.diag([672/b,504/h,1.])@K,atol=.0004,rtol=1.e-6)
    im=np.stack([_read(scoped(Path(p)),3) for p in paths])
    assert im.shape==(3,h,b,3) and im.dtype==np.uint8
    if matched:assert receipt(n,source(n,'34E')[0])[1]['pixels']==hs
    return T(K),T(im)/255.,hs
def aligned(n,w):
    # Map raw -> internal -> raw pixel coordinates; never treat the crop as another image.
    crop=get(n,crop_source(n)[0],'full_std')
    np.testing.assert_array_equal(crop['ids'],w['ids'])
    np.testing.assert_allclose(crop['E'],w['E'],rtol=0.,atol=1.e-6)
    h,b=w['z'].shape[1:];assert (h,b)==(504,672)
    uv=uvgrid(h,b).double()
    rows=[]
    for i,v in enumerate(SOURCES):
        a=T(crop['K'][i],torch.float64)@torch.linalg.inv(T(w['K'][i],torch.float64))
        q=uv@a.T;t=q@torch.linalg.inv(a).T
        valid=(q[...,:2]>=1).all(-1)&(q[...,:2]<T([b-2,h-2])).all(-1)
        err=float(abs(t-uv).max());assert err<1.e-8
        col=sample(T(crop['rgb'][i]),q[...,:2].float())
        d=abs(col-T(w['rgb'][i])).mean(-1)[valid]
        rows.append(dict(scan=n,source=v,pixels=h*b,shared=int(valid.sum()),frac=float(valid.double().mean()),
                 max_inverse=err,mae=float(d.mean()),p90=float(torch.quantile(d,.90))))
    return rows
def sweep(n,w,K,im,z,i,j,steps,width):
    h,b=z.shape[-2:];uv=uvgrid(h,b)
    A=sample(im[i],(uv@torch.linalg.inv(T(w['K'][i])).T@K[i].T)[...,:2])
    channels=T([.299,.587,.114])
    lum=A@channels;right=im[j]@channels
    fold=((uv[...,0]+uv[...,1]).long()%2).float();fold=torch.stack([fold,1.-fold])
    P=grid_33(w,K,z,i,j);x=torch.linspace(-12,12,steps,device='cuda')
    rows=[];zero=steps//2
    for dt in x.split(6):
        co,t=position(P,z[i]+.001*dt[:,None,None])
        good=(co>=1).all(-1)&(co<T([im.shape[2]-2,im.shape[1]-2])).all(-1)&(t>.15)
        B=sample(right,co)
        rows.append(cost(lum,B,good,fold,width))
    a,b0=torch.cat(rows,dim=1).unbind()
    d0,idx,y0=choose(a,x);d1,jdx,y1=choose(b0,x)
    C=.5*(a+b0);d,k,v=choose(C,x)
    alt=torch.where((x[:,None,None]-x[k]).abs()>=2.,C,3.).amin(0)
    gain=C[zero]-v;cross=(b0[zero]-gather(b0,idx));chk=gather(b0,idx)
    q,t=transfer(w['K'][i],w['E'][i],w['K'][j],w['E'][j],uv,z[i]+d*.001)
    visible=(q>=1.).all(-1)&(q<T([b-2,h-2])).all(-1)&(t>.15)
    gap=(t-sample(z[j],q))*1000.
    ok=visible&(v<1.20)
    valid=ok&(abs(d)<11.9)&(v<.32)&(alt-v>.04)&(gap.abs()<15.)
    folded=valid&(abs(d0-d1)<=1.)&(chk<.38)
    return dict(d=d,one=d0,other=d1,score=v,uniqueness=alt-v,gain=gain,held=cross,held_score=chk,
            gap=gap,ok=ok,valid=valid,folded=folded,q=q,t=t)
@torch.no_grad()
def produce(n,tag,steps,width):
    precise();d=out(n,tag);files={};t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    s=source(n,tag)[2];w,a,G=full_payload(n,tag);z=T(a['z'])
    K,im,hs=photos(n,w);bank={};rows=[]
    parent=receipt(n,s)[1];j,c,_=source(n,tag)
    assert parent['source']==receipt(n,j)[2] and parent['inputs']==j
    assert parent['parent']==receipt(n,c)[2] and parent['correspondence']==c
    assert receipt(n,c)[1]['inputs']==j
    table(d/'aligned.csv',aligned(n,w));summary=[];states={}
    for name,model in [('raw',build(w,w['z'],T(w['rgb'])/255.)),('middle',G)]:
        rr,pack=replay33(w,model,idmap(z),n,name,False)
        archive(d,files,name,**pack);summary+=rr
        states[name]=dict(digest=digest(model),count=len(model[0]))
    table(d/'source.csv',summary)
    assert width%2==1 and steps%2==1
    for i,j in permutations(range(3),2):
        bank[i,j]=sweep(n,w,K,im,z,i,j,steps,width)
        v=bank[i,j]
        print('MEASURE',n,i,j,int(v['ok'].sum()),int(v['folded'].sum()),round(time.monotonic()-t,2),flush=True)
    for i,j in bank:
        cycle(z,bank,i,j);p=bank[i,j]
        archive(d,files,f'pair{i}{j}',**{('dz' if k=='d' else k):arr(v) for k,v in p.items() if k not in ['q','t']})
    r=stack_33(w,bank)
    for k,v in r.items():
        if not k.endswith('_valid'):
            valid=r[k+'_valid']
            rows.append(dict(scan=n,arm=k,valid=int(valid.sum()),avg=float(v[valid].abs().mean()),
                             positive=int((v>.25).sum()),negative=int((v<-.25).sum())))
    archive(d,files,'panel',**{k:arr(v) for k,v in r.items()});table(d/'support.csv',rows)
    finish(n,tag,d,files,__file__,type='photo',arms=list(states),states=states,parent=s,reference=receipt(n,s)[2],source=hs,width=width,steps=steps,
        keys=[v['arm'] for v in rows],elapsed=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--width',type=int,default=7)
    p.add_argument('--steps',type=int,default=49)
    a=p.parse_args()
    for n in a.scan:produce(n,a.out,a.steps,a.width)