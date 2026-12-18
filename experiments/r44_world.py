"""R44D information test, analytic visibility and paired alternate worlds.

This is a controlled observability experiment. No real camera or scan is
loaded. The truth and pairing keys in this file are evaluator privileges,
never import them in a method. Every blinded file contains just pixels and
its own calibration. Cross-view associations below are strictly ORACLE.
"""
import argparse,csv,hashlib,itertools,json,os,uuid
from pathlib import Path
import numpy as np
W,H,F=256,192,390.
K=np.array([[F,0,(W-1)/2],[0,F,(H-1)/2],[0,0,1.]])
KIN=np.linalg.inv(K)
SX=np.arange(3);FIT=np.array([3,4]);VAL=np.array([5,6]);TEST=np.arange(7,28)
Y,X=np.mgrid[:H,:W]
XY=np.stack([X,Y],axis=-1)
GEOM=('extension','disjoint','thin','contested')
TEX=('normal','repeating','weak')
SEEDS=(440061,440071)
SPACE=tuple(itertools.product(GEOM,TEX,range(2),SEEDS))
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as a:
        for v in iter(lambda:a.read(1048576),b''):h.update(v)
    return h.hexdigest()
def csvsave(path,items):
    with path.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader();w.writerows(items)
def dump(path,obj):
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def hom(x):
    return np.concatenate([x,np.ones(x.shape[:-1]+(1,))],axis=-1)
def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def rig(level):
    a,b=[(142,208),(185,250)][level]
    base=[(-48,-3),(0,0),(48,3),(-a,-7),(b,7),(-b,7),(a,-7)]
    hold=[(x,round(23*np.sin(i*1.11)+10*np.cos(.83*i),4)) for i,x in enumerate(np.linspace(-258,258,21))]
    coords=np.array([(*p,0.) for p in base+hold])
    assert np.unique(coords,axis=0).shape==(28,3)
    fwd=unit(np.array([0.,0.,740.])-coords)
    right=unit(np.cross([0.,1.,0.],fwd));down=np.cross(fwd,right)
    R=np.stack([right,down,fwd],axis=1)
    assert np.max(np.abs(R@R.transpose(0,2,1)-np.eye(3)))<1.e-13
    assert np.min(np.linalg.det(R))>.99999
    return coords,R
def ray(xy,r):
    return hom(xy)@KIN.T@r
def uvz(x,c,r):
    h=((x-c)@r.T)@K.T
    return h[...,:2]/h[...,2:],h[...,2]
def world(g,t,level,seed,exists):
    rng=np.random.default_rng(seed)
    dx,dy=rng.uniform(-.7,.7),rng.uniform(-2,2)
    z=760+rng.uniform(-5,5);phase=rng.uniform(-3,3,size=3)
    w=7 if g=='thin' else 54
    target=(1,z,dx-w/2,dx+w/2,dy-38,dy+38)
    planes=[(0,1020.,-999.,999.,-999.,999.)]
    if g=='contested':
        planes.extend([(5,838.,-37.,42.,-42.,51.),(4,636.,-34.,-20.,-21.,44.)])
    edge=dx-w/2
    if g=='extension':planes.append((2,z,-184.,edge,dy-38,dy+38))
    else:planes.append((2,z-32.,-176.,edge-32.,dy-51,dy+48))
    if exists:planes.append(target)
    planes.append((3,520.,-42.,42.,-75.,75.))
    # Painter's algorithm for frontoparallel planes with half-open edges.
    planes.sort(key=lambda q:-q[1])
    gx,gy=np.meshgrid(target[2]+.5+np.arange(w),target[4]+.5+np.arange(76))
    grid=np.stack([gx,gy,np.full_like(gx,z)],-1).reshape(-1,3)
    return planes,phase,grid
def visible(planes,c,d):
    shape=d.shape[:-1];ids=np.full(shape,-1,dtype=np.int8)
    z=np.full(shape,np.inf)
    assert np.all(d[...,2]>0.)
    for k,depth,x1,x2,y1,y2 in planes:
        dist=(depth-c[2])/d[...,2];x=c[0]+dist*d[...,0];y=c[1]+dist*d[...,1]
        take=(x>=x1)&(x<x2)&(y>=y1)&(y<y2)
        ids[take]=k;z[take]=dist[take]
    assert np.min(ids)>=0 and np.isfinite(z).all()
    return ids,z
def pigment(x,y,ids,g,t,phase):
    # In the repeating condition use the same material at several depths.
    # The continuous extension has no color seam at the target boundary.
    a=np.where((ids==2)&(g=='extension'),1,ids).astype(float)
    p=phase[0];q=phase[1];s=phase[2]
    if t=='repeating':
        u=np.cos(2*np.pi*x/12+p);v=np.sin(2*np.pi*y/14+q)
        rgb=np.stack([140+64*u,120+50*v,128+67*u*v],axis=-1)
    elif t=='weak':
        rgb=np.stack([137+1.2*np.sin(x*.026+p)+.9*a,130+.7*np.cos(y*.024+q)-.6*a,
                      133+.8*np.sin(.029*x+y*.041+s)+.5*a],axis=-1)
    else:
        u=p+a*.91;v=q+a*1.37
        rgb=np.stack([129+52*np.sin(.26*x+.11*y+u)+34*np.cos(.425*y+v)+18*np.sin(.043*x*y/8+s),
          124+47*np.cos(.302*y-.169*x+v)+47*np.sin(.07*y-.058*x+u),
          128+49*np.sin(.213*x+.209*y+s+a)+52*np.cos(.143*y-.312*x+u)],axis=-1)
    return np.rint(rgb).clip(0,255).astype('uint8')
def render(case,exists,coords,R):
    g,t,level,seed=case;planes,phase,grid=world(*case,exists)
    pixels=[];truth=[];depth=[];maxerr=0.
    for c,r in zip(coords,R):
        d=ray(XY,r);ids,z=visible(planes,c,d)
        p=c+z[...,None]*d
        xy,zc=uvz(p[::13,::17],c,r)
        maxerr=max(maxerr,float(abs(xy-XY[::13,::17]).max()),float(abs(zc-z[::13,::17]).max()))
        pixels.append(pigment(p[...,0],p[...,1],ids,g,t,phase));truth.append(ids);depth.append(z.astype('f4'))
    assert maxerr<1.e-9
    return dict(rgb=np.stack(pixels),layer=np.stack(truth),z=np.stack(depth),grid=grid,planes=planes,residual=maxerr)
def px(uv):
    index=np.floor(uv+.5).astype(np.int64)
    ok=(index[:,0]>=0)&(index[:,0]<W)&(index[:,1]>=0)&(index[:,1]<H)
    return index[:,1].clip(0,H-1),index[:,0].clip(0,W-1),ok
def analytic(coords,R,data):
    grid=data['grid'];support=[];exact=[];proj=[]
    for i,(c,r) in enumerate(zip(coords,R)):
        uv,z=uvz(grid,c,r);proj.append(uv)
        y,x,ok=px(uv)
        layer,d=visible(data['planes'],c,ray(uv,r))
        vis=(layer==1)&ok
        assert np.all(abs(d[vis]-z[vis])<1.e-8)
        exact.append(vis);support.append(vis&(data['layer'][i,y,x]==1))
    return np.array(support),np.array(exact),np.array(proj)
def triang(coords,R,uv):
    # Least-squares closest approach. Each viewing ray has a free positive range.
    a,b=FIT
    p=unit(ray(uv[a],R[a]));q=unit(ray(uv[b],R[b]))
    ab=coords[b]-coords[a]
    dot=np.sum(p*q,axis=1);den=1.-dot**2
    assert den.min()>1.e-6
    s=(p@ab-dot*(q@ab))/den;t=(dot*(p@ab)-q@ab)/den
    assert s.min()>0 and t.min()>0
    P=coords[a]+p*s[:,None];Q=coords[b]+q*t[:,None]
    return (P+Q)*.5,np.degrees(np.arccos(dot)),np.linalg.norm(P-Q,axis=1)
def oracle(coords,R,yes):
    grid=yes['grid'];support,exact,uv=analytic(coords,R,yes)
    def pool(S):
        return S[FIT].all(0)&S[VAL].any(0)&S[TEST].any(0)
    raw=pool(exact);m=pool(support);strict=m&support[VAL].all(0)
    assert np.all(~m|raw)
    out=dict(area=len(grid),fit_area=int(support[FIT].all(0).sum()),exact_area=int(raw.sum()),
        visible_area=int(m.sum()),both_val=int(strict.sum()),test_only=int(support[TEST].any(0).sum()),
        source_area=int(support[SX].any(0).sum()))
    for mode,uv1 in [('exact',uv),('pixel',np.floor(uv+.5))]:
        pts,angle,gap=triang(coords,R,uv1)
        delta=np.linalg.norm(pts-grid,axis=1)
        check=np.stack([np.linalg.norm(uvz(pts,coords[i],R[i])[0]-uv[i],axis=1) for i in VAL])
        valid=support[VAL]&m[None]
        if mode=='exact':assert max(delta.max(),gap.max())<1.e-8
        for key,x in [('deg',angle[m]),('err_mm',delta[m]),('skew_mm',gap[m]),('val_px',check[valid])]:
            for a in (0,50,95,100):
                out[f'{mode}_{key}_{a}']=float(np.percentile(x,a)) if len(x) else None
        out[mode+'_ok1']=int((m&(delta<=1)).sum());out[mode+'_ok5']=int((m&(delta<=5)).sum())
    return out
def save_case(root,name,data,C,R):
    files={}
    for role,index in [('source',SX),('donor',FIT),('check',VAL),('eval',TEST)]:
        path=root/role/(name+'.npz')
        np.savez(path,rgb=data['rgb'][index],C=C[index],R=R[index],K=K)
        files[role]=sha(path)
    path=root/'truth'/(name+'.npz')
    np.savez_compressed(path,layer=data['layer'],z=data['z'],grid=data['grid'],planes=np.array(data['planes']))
    files['truth']=sha(path)
    return files
def build(root):
    if os.name=='nt':assert root.drive.upper()=='D:'
    else:assert Path('/UNICOMFS/sysu_xdliang_5/VRLab') in root.parents
    assert root==root.resolve() and not root.exists()
    for d in ('source','donor','check','eval','truth','pairing'):(root/d).mkdir(parents=True)
    rows=[];manifest={}
    for i,case in enumerate(SPACE):
        g,t,l,s=case;C,R=rig(l)
        # The caller sees only one case at a time, no ordering, ID, or label inside its npz.
        yes,no=[render(case,p,C,R) for p in (True,False)]
        ids=[uuid.uuid4().hex for _ in range(2)]
        import secrets
        packets=[(True,yes,ids[0]),(False,no,ids[1])]
        if secrets.randbits(1):packets.reverse()
        for exist,d,key in packets:
            files=save_case(root,key,d,C,R)
            manifest[key]=dict(pair=i,present=exist,files=files)
        diff=(yes['rgb']!=no['rgb']).any(-1)
        dep=yes['z']!=no['z'];lay=yes['layer']!=no['layer']
        assert np.array_equal(lay,yes['layer']==1) and np.array_equal(dep,lay) and not np.any(diff&~lay)
        lock=manifest[ids[0]]['files']['source']==manifest[ids[1]]['files']['source']
        obs=oracle(C,R,yes)
        row=dict(pair=i,g=g,t=t,level=l,seed=s,present=ids[0],empty=ids[1],
                 source_equal=int(lock),coord_max=max(yes['residual'],no['residual']))
        for role,index in [('src',SX),('fit',FIT),('val',VAL),('test',TEST)]:
            for k,arr in [('diff',diff),('dep',dep),('id',lay)]:
                row[role+'_'+k]=int(arr[index].sum())
                row[role+'_'+k+'_min']=int(arr[index].sum((1,2)).min())
        row.update(obs);rows.append(row)
        dump(root/'pairing'/f'{i:02d}.json',dict(summary=row,files={k:manifest[k] for k in ids}))
        if i%4==3:print('PAIR44',i+1,g,t,sum(r['source_equal'] for r in rows),sum(r['visible_area'] for r in rows),flush=True)
    csvsave(root/'pairs.csv',rows)
    assert len(rows)==48 and len(manifest)==96
    meta=dict(program=sha(Path(__file__)),pairs=sha(root/'pairs.csv'),cases=manifest,version=1,
        order=['source x3','fit Lnear Rfar','check Lfar Rnear','eval x21'],formula='Xcam=(Xworld-C) @ R.T, uv=pi(K @ Xcam)')
    dump(root/'sealed.json',meta)
    print('CONTROLLED44',len(rows),sum(r['source_equal'] for r in rows),sum(r['src_diff'] for r in rows),
        sum(r['visible_area']>0 for r in rows),sum(r['visible_area'] for r in rows),sha(root/'sealed.json'),flush=True)
    assert all(r['source_equal'] and not (r['src_diff'] or r['src_dep'] or r['src_id'] or r['source_area']) for r in rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();build(a.output.resolve())
