"""D2d new analytic worlds. This module is never imported by any matching worker.
New camera locations, tilt, orientation, spatial phase, object size, texture
frequencies and paired photometric stress. Unseen at the time of D2c lock.
"""
import argparse,os,hashlib,csv,itertools,json,time,uuid,secrets
from pathlib import Path
import numpy as np
from . import r44_world as A
from . import r44_stereo as M
SEEDS=(440091,440101)
CASES=tuple(itertools.product(A.GEOM,A.TEX,range(2),SEEDS))
ROLES=(('source',A.SX),('donor',A.FIT),('check',A.VAL),('eval',A.TEST))
def rig(level):
    a,b=[(150.,218.),(180.,242.)][level]
    base=[(-46.,4.),(0.,0.),(46.,-5.),(-a-2,-16),(b-3,18),(-b-1,12),(a+4,-19)]
    obs=[(x,24*np.cos(2.1*i)+12*np.sin(.57*i)) for i,x in enumerate(np.linspace(-260.,260.,21))]
    C=np.array([(x,y,0.) for x,y in base+obs])
    axis=A.unit(np.array([2.,-3.,745.])-C)
    hx=A.unit(np.cross([0.,1.,0.],axis));hy=np.cross(axis,hx)
    R=np.stack([hx,hy,axis],1)
    assert np.max(abs(R@R.transpose(0,2,1)-np.eye(3)))<1.e-12
    assert np.min(np.linalg.det(R))>.99999 and len(np.unique(C,axis=0))==28
    return C,R
def parameters(case):
    g,t,l,s=case
    j=int(s==SEEDS[1]);rng=np.random.default_rng(s)
    x0,y0=rng.uniform(-1.7,1.7),rng.uniform(-2.3,2.3)
    z=[738.,786.][j]+rng.uniform(-2.,2.)
    ax=[.13,-.23][j];ay=[-.17,.14][j]
    w,h=([8.,6.][j],44.) if g=='thin' else ([48.,52.][j],[66.,68.][j])
    angle=([90.,39.][j] if g=='thin' else [-2.,3.][j])*np.pi/180
    return (x0,y0,z,ax,ay,w,h,angle),rng.uniform(-np.pi,np.pi,3)
def target_z(x,y,cfg):
    dx,dy,z,a,b,*_=cfg
    return z+a*(x-dx)+b*(y-dy)
def box(x,y,cfg):
    dx,dy,z,a,b,w,h,t=cfg
    u=(x-dx)*np.cos(t)+(y-dy)*np.sin(t)
    v=-(x-dx)*np.sin(t)+(y-dy)*np.cos(t)
    return (u>=-w/2)&(u<w/2)&(v>=-h/2)&(v<h/2), (u<-w/2)&(u>=-190)&(v>=-h/2)&(v<h/2)
def intersect(case,cfg,c,ray,exists):
    g,t,l,s=case
    dx,dy,z,a,b,w,h,theta=cfg
    denom=ray[...,2];assert np.min(denom)>0.
    dist=(1006.-c[2])/denom;tag=np.zeros_like(dist,'i1')
    def add(k,d,ok):
        m=ok&(d>0)&(d<dist);dist[m]=d[m];tag[m]=k
    def rectangle(k,z,x1,x2,y1,y2):
        d=(z-c[2])/denom;X=c[0]+d*ray[...,0];Y=c[1]+d*ray[...,1]
        add(k,d,(X>=x1)&(X<x2)&(Y>=y1)&(Y<y2))
    if g=='contested':
        rectangle(5,856.,-44.,33.,-48.,40.);rectangle(4,621.,-32.,-16.,-44.,24.)
    if g!='extension':rectangle(2,706.,-190.,-59.,-37.,62.)
    den=denom-a*ray[...,0]-b*ray[...,1];assert np.min(den)>0.
    d=(target_z(c[0],c[1],cfg)-c[2])/den
    inside,border=box(c[0]+d*ray[...,0],c[1]+d*ray[...,1],cfg)
    if g=='extension':add(2,d,border)
    if exists:add(1,d,inside)
    rectangle(3,514.,-41.,43.,-73.,72.)
    return tag,dist
def render(case,exists,C,R):
    cfg,phase=parameters(case)
    g,t,l,s=case
    rgb=[];labels=[];zs=[];mx=0.
    for c,r in zip(C,R):
        D=A.ray(A.XY,r)
        tag,d=intersect(case,cfg,c,D,exists);p=c+d[...,None]*D
        X=p[...,0];Y=p[...,1]
        # Rotate and stretch the material coordinates at every depth, never by label.
        rgb.append(A.pigment(1.127*X-.213*Y,.192*X+.913*Y,tag,g,t,phase))
        labels.append(tag);zs.append(d.astype('f4'))
        uv,Z=A.uvz(p[::11,::17],c,r)
        mx=max(mx,float(abs(uv-A.XY[::11,::17]).max()),float(abs(Z-d[::11,::17]).max()))
    assert mx<1.e-9
    return dict(rgb=np.stack(rgb),layer=np.stack(labels),z=np.stack(zs),coord=mx)
def perturb(images,seed):
    out=np.empty_like(images)
    for i,x in enumerate(images):
        rng=np.random.default_rng([seed,1924,i])
        v=rng.uniform(.98,1.02)*x+rng.uniform(-2.,2.,3)+rng.normal(0,1.,size=x.shape)
        out[i]=np.rint(v).clip(0,255).astype('u1')
    return out
def opportunity(case,gt,C,R):
    cfg,_=parameters(case)
    valid,_=box(M.X,M.Y,cfg)
    P=np.stack([M.X,M.Y,target_z(M.X,M.Y,cfg)],-1).reshape(-1,3)
    exact=[];visible=[]
    for i,(c,r) in enumerate(zip(C,R)):
        uv,z=A.uvz(P,c,r);pixy,pixx,ok=A.px(uv)
        tag,d=intersect(case,cfg,c,A.ray(uv,r),True)
        m=(tag==1)&ok&valid.ravel();assert np.all(abs(z[m]-d[m])<1.e-7)
        exact.append(m);visible.append(m&(gt['layer'][i,pixy,pixx]==1))
    visible=np.stack(visible);exact=np.stack(exact)
    mask=lambda M:M[A.FIT].all(0)&M[A.VAL].any(0)&M[A.TEST].any(0)
    return dict(n_grid=int(valid.sum()),overlap=int(mask(visible).sum()),exact=int(mask(exact).sum()),
                source=int(visible[A.SX].sum()),two_checks=int((mask(visible)&visible[A.VAL].all(0)).sum()))
def save(root,key,case,data,C,R):
    f={}
    for role,index in ROLES:
        path=root/role/(key+'.npz')
        np.savez(path,rgb=data['rgb'][index],C=C[index],R=R[index],K=A.K)
        f[role]=A.sha(path)
    path=root/'truth'/(key+'.npz')
    cfg,phase=parameters(case)
    np.savez_compressed(path,layer=data['layer'],z=data['z'],cfg=cfg,phase=phase)
    f['truth']=A.sha(path)
    return f
def build(root):
    M.ensure(root,False)
    roots=[root/'clean',root/'shift']
    for dr in roots:
        for k in ['source','donor','check','eval','truth','pairing']:(dr/k).mkdir(parents=True)
    records=[{},{}];reports=[[],[]]
    # Query mask and geometry depend on case only, independent of rendering condition.
    for n,case in enumerate(CASES):
        g,t,l,s=case;C,R=rig(l)
        yes,no=[render(case,i,C,R) for i in (True,False)]
        metrics=opportunity(case,yes,C,R)
        lay=yes['layer']!=no['layer']
        assert np.array_equal(lay,yes['layer']==1) and np.array_equal(lay,yes['z']!=no['z'])
        for j,dst in enumerate(roots):
            if j:
                for q in (yes,no):q['rgb']=perturb(q['rgb'],s)
            diff=(yes['rgb']!=no['rgb']).any(-1)
            assert not np.any(diff&~lay)
            pos,neg=uuid.uuid4().hex,uuid.uuid4().hex
            cases=[(pos,True,yes),(neg,False,no)]
            if secrets.randbits(1):cases.reverse()
            for key,presence,world in cases:
                files=save(dst,key,case,world,C,R)
                records[j][key]=dict(pair=n,present=presence,files=files)
            same=records[j][pos]['files']['source']==records[j][neg]['files']['source']
            row=dict(pair=n,g=g,t=t,level=l,seed=s,present=pos,empty=neg,subset=dst.name,
                source_equal=int(same),max_coord_error=max(yes['coord'],no['coord']),**metrics)
            for role,idx in ROLES:
                row[role+'_leak']=int(lay[idx].sum());row[role+'_difference']=int(diff[idx].sum())
                row[role+'_min']=int(diff[idx].sum((1,2)).min())
            reports[j].append(row)
            A.dump(dst/'pairing'/f'{n:02d}.json',dict(summary=row,files={k:records[j][k] for k in (pos,neg)}))
        if n%4==3:print('TILT44',n+1,g,t,flush=True)
    for j,dst in enumerate(roots):
        assert len(records[j])==96 and len(reports[j])==48
        A.csvsave(dst/'pairs.csv',reports[j])
        manifest=dict(program=A.sha(Path(__file__)),base=A.sha(Path(A.__file__)),pairs=A.sha(dst/'pairs.csv'),
                      cases=records[j],subset=dst.name,version=2)
        A.dump(dst/'sealed.json',manifest)
        print('NEW44',dst.name,sum(q['source_equal'] for q in reports[j]),sum(q['source_difference'] for q in reports[j]),
              sum(q['overlap']>=10 for q in reports[j]),A.sha(dst/'sealed.json'),flush=True)
        assert all(q['source_equal'] and q['source_leak']==0 and q['source']==0 for q in reports[j])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('out',type=Path);a=cli.parse_args();build(a.out.resolve())
