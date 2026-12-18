"""R44 D2g oracle diagnostic only. Never import this in any prediction worker.
The positive and empty tasks receive the same candidate plane. This measures
photometric identifiability conditional on a privileged task, NOT reconstruction.
"""
from pathlib import Path
import argparse,hashlib,csv,json,time
import numpy as np
from . import r44_stereo as M, r44_photofit as F
PINS=dict(clean='54f19b63cf61fa16abec0441f3ae687d06076fd46bafb4dbc424d83dd0e78201',
          shift='4f6df2a157d682def1502504c3b5f6eef0a05f652fbf2666146fe79e12b6505b')
NEAR=np.arange(-40.,41.,4.)
FAR=np.arange(840.,1041.,40.)
PHOTO=('Base','Center','Blur')
KEYS=('Horizontal','Vertical','Square','Axis','Rotate','Tilt','Joint','Sparse','Whole')
EPS=1.e-10

def footprint(cfg):
    x,y,z,a,b,w,h,theta=cfg
    along=np.array([-np.sin(theta),np.cos(theta)])
    across=np.array([np.cos(theta),np.sin(theta)])
    axis=np.eye(2)[np.abs(along).argmax()]
    center=np.array([x,y]);s=np.arange(-8.,9.,2.)[:,None]
    def sample(t,u):
        v,k=np.meshgrid(t,u)
        return v.reshape(-1,1)*across+k.reshape(-1,1)*along
    def grid(n):return (np.arange(int(n//2))-(int(n//2)-1)*.5)*2.
    box=np.array([(i,j) for i in (-2.,0.,2.) for j in (-2.,0.,2.)])
    lines=[s*np.array([1,0]),s*np.array([0,1]),box,s*axis,s*along,s*axis,s*along,
           sample(np.array([-1.,0.,1.])*w/3.,np.array([-1.,0.,1.])*h/3.),
           sample(grid(w),grid(h))]
    assert all(len(g)==9 for g in lines[:-1])
    xy=np.concatenate(lines);centers=center+xy
    truth=np.c_[centers,z+xy@np.array([a,b])]
    sloped=np.repeat([0,0,0,0,0,1,1,1,1],list(map(len,lines))).astype(bool)
    ends=np.r_[0,np.cumsum(list(map(len,lines)))]
    part=dict(zip(KEYS,(slice(i,j) for i,j in zip(ends,ends[1:]))))
    assert np.array_equal(truth[part['Axis']],truth[part['Tilt']])
    assert np.array_equal(truth[part['Rotate']],truth[part['Joint']])
    return truth,sloped,part

def bundle(cfg,c):
    x,y,z,a,b,*_=cfg
    p,s,part=footprint(cfg)
    depths=np.r_[z+NEAR,FAR,FAR]
    # Local supports are level or tilted. At each farther intercept use both
    # the actual plane tilt and a horizontal one, independent of support type.
    slope=np.broadcast_to(s[None],(len(depths),len(s))).copy()
    slope[-12:-6]=True;slope[-6:]=False
    direction=p-c
    top=depths[:,None]-c[2]+slope*((c[0]-x)*a+(c[1]-y)*b)
    bot=direction[None,:,2]-slope*(direction[None,:,0]*a+direction[None,:,1]*b)
    assert np.min(bot)>0 and np.min(top)>0
    pts=c+direction[None]*(top/bot)[...,None]
    check=pts[...,2]-slope*(a*(pts[...,0]-x)+b*(pts[...,1]-y))
    assert np.max(abs(check-depths[:,None]))<1.e-9
    assert np.max(abs(pts[10,s]-p[s]))<1.e-9
    return pts,p,part,depths-z
def project(c,r,k,p):
    h=(p-c)@(k@r).T
    assert np.min(h[...,2])>1.
    uv=h[...,:2]/h[...,2:]
    vis=(uv[...,0]>=0)&(uv[...,0]<255)&(uv[...,1]>=0)&(uv[...,1]<191)
    x,y=uv[...,0].clip(0,254.99),uv[...,1].clip(0,190.99)
    # Coordinates inside the last pixel interval must retain full precision.
    x=np.where(vis,uv[...,0],x);y=np.where(vis,uv[...,1],y)
    i,j=x.astype(int),y.astype(int)
    u,v=(x-i)[...,None],(y-j)[...,None]
    def pull(data):
        return (1-v)*((1-u)*data[j,i]+u*data[j,i+1])+v*((1-u)*data[j+1,i]+u*data[j+1,i+1])
    return uv,vis,pull
def curve(inputs,cfg,origin):
    cam=inputs[0]
    C,R,K=cam[:3]
    p,t,part,dz=bundle(cfg,C[origin])
    a=C[origin];b=C[1-origin]
    u,valid,pull=project(a,R[origin],K,t)
    uv,yes,_=project(a,R[origin],K,p)
    assert np.max(np.abs(uv-u))<1.e-9 and np.all(yes==valid[None,:])
    _,other,draw=project(b,R[1-origin],K,p)
    valid=other&valid[None,:]
    err=[]
    for w in inputs:
        rgb=w[-1]*255.
        e=(pull(rgb[origin])[None]-draw(rgb[1-origin]))**2
        err.append(e.mean(-1))
    err=np.stack(err)
    for label,sel in part.items():
        use=valid[:,sel].all(0)
        # Demand a constant set of source pixels for all 33 depths.
        pixels=int(use.sum());num=len(use);complete=pixels==num
        for k,photo in enumerate(PHOTO):
            v=err[k,:,sel][:,use]
            if pixels:
                cost=np.sqrt(v.mean(1));assert np.isfinite(cost).all()
                near=cost[abs(dz)<=5].min();far=cost[abs(dz)>=12].min()
                margin=far-near
                winners=np.abs(cost-cost.min())<=EPS
                hit=bool(np.all(abs(dz[winners])<=5))
                r=dict(near=near,far=far,margin=margin,win=int(margin>EPS),tie=int(abs(margin)<=EPS),
                     lose=int(margin < -EPS),peak=int(hit),first_min=float(dz[cost.argmin()]),
                     curve=cost)
            else:r=dict(near=None,far=None,margin=None,win=0,tie=0,lose=0,peak=0,first_min=None,curve=np.full(len(dz),np.nan))
            yield dict(support=label,photo=photo,origin=origin,pixels=pixels,total=num,complete=int(complete),**r)
def verify_file(path,h):
    assert M.sha(M.ensure(path))==h
    return path
def load_pair(root,row,book):
    configs=[];out=[]
    for name in ('present','empty'):
        key=row[name];manifest=book['cases'][key]
        assert manifest['present']==(name=='present') and manifest['pair']==int(row['pair'])
        def file(label):
            return verify_file(root/label/(key+'.npz'),manifest['files'][label])
        with np.load(file('truth'),allow_pickle=False) as f:configs.append(f['cfg'])
        d=M.source(file('donor'));c=M.source(file('check'))
        photos=[]
        anchor=F.stats(d)[1][:1]
        for x in (d,c):
            photos.append([F.selected(x,None,k,anchor) for k in PHOTO])
        out.append((name,photos))
    assert np.array_equal(*configs)
    return configs[0],out
def packed(path,rows):
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def collapse(rows):
    g={}
    for x in rows:
        k=tuple(x[i] for i in ('light','pair','world','photo','support'))
        g.setdefault(k,[]).append(x)
    out=[]
    for (light,pair,world,photo,support),lines in g.items():
        assert len(lines)==4 and len({(x['role'],x['origin']) for x in lines})==4
        q=lines[0]
        r={k:q[k] for k in ('light','pair','world','g','t','level','seed','photo','support')}
        for role in ('donor','check','both'):
            obs=[z for z in lines if role=='both' or z['role']==role]
            valid=[z for z in obs if z['pixels']]
            r[role+'_n']=len(valid)
            r[role+'_support']=sum(e['complete'] for e in obs)
            for k in ('win','lose','tie','peak'):
                r[role+'_'+k]=sum(a[k] for a in obs)
            for k in ('win','peak'):
                r[role+'_all_'+k]=int(r[role+'_'+k]==len(obs))
            r[role+'_mean']=float(np.mean([i['margin'] for i in valid])) if valid else None
        out.append(r)
    return out

def run(path,d):
    assert M.ensure(path) and M.ensure(d,False)
    d.mkdir()
    rows=[];curves=[];table=[]
    for light,h in PINS.items():
        root=path/light
        book=json.loads(verify_file(root/'sealed.json',h).read_bytes())
        with verify_file(root/'pairs.csv',book['pairs']).open(encoding='utf8') as f:cases=list(csv.DictReader(f))
        assert len(cases)==48 and {int(i['pair']) for i in cases}==set(range(48))
        for j,row in enumerate(cases):
            assert int(row['source_equal'])==1 and int(row['source'])==0 and int(row['overlap'])>=10
            cfg,source=load_pair(root,row,book)
            key=hashlib.sha256(cfg.tobytes()).hexdigest()
            for world,sets in source:
                for role,images in zip(('donor','check'),sets):
                    for side in range(2):
                        for x in curve(images,cfg,side):
                            curves.append(x.pop('curve'))
                            rows.append(dict(index=len(rows),light=light,world=world,role=role,
                                 pair=int(row['pair']),g=row['g'],t=row['t'],level=row['level'],
                                 seed=row['seed'],config=key,center=float(cfg[2]),**x))
            if j%12==11:print('SWEEP44G',light,j+1,len(rows),flush=True)
    assert len(rows)==48*2*2*2*2*len(KEYS)*len(PHOTO)
    worlds=collapse(rows);assert len(worlds)==len(rows)//4
    for light in PINS:
        for region in ('all','thin','weak','thin_weak','other'):
            for photo in PHOTO:
                for support in KEYS:
                    def relevant(x):
                        if x['light']!=light or x['photo']!=photo or x['support']!=support:return False
                        a=x['g']=='thin';b=x['t']=='weak'
                        return {'all':True,'thin':a,'weak':b,'thin_weak':a and b,'other':not(a or b)}[region]
                    lines=list(filter(relevant,worlds))
                    for world in ('present','empty'):
                        take=[i for i in lines if i['world']==world]
                        assert len(take)==dict(all=48,thin=12,weak=16,thin_weak=4,other=24)[region]
                        res=dict(light=light,group=region,world=world,photo=photo,support=support,n=len(take))
                        for k in take[0]:
                            if k.startswith(('donor_','check_','both_')):
                                if k.endswith('_mean'):
                                    vals=[t[k] for t in take if t[k] is not None]
                                    res[k]=np.mean(vals) if vals else None
                                else:res[k]=sum(t[k] for t in take)
                        table.append(res)
    paths=[]
    for name,items in [('scores',rows),('worlds',worlds),('summary',table)]:
        p=d/(name+'.csv');packed(p,items);paths.append(p)
    f=d/'energy.npz';np.savez_compressed(f,rmse=np.stack(curves),relative=NEAR,absolute=FAR)
    paths.append(f)
    M.put(d/'sealed.json',dict(files={p.name:M.sha(p) for p in paths},code={Path(x).name:M.sha(Path(x)) for x in (__file__,M.__file__,F.__file__)},
        worlds=len(worlds),curves=len(curves),groups=len(table),pins=PINS,eps=EPS,geometry_oracle=True))
    print('DIAG44G',len(curves),len(worlds),len(table),M.sha(d/'sealed.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('world',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    run(args.world.resolve(),args.output.resolve())
