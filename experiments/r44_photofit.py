"""D2f calibrated matching run. No target or pairing inputs. Check cameras can veto only."""
from pathlib import Path
from unittest.mock import patch
import json, argparse, time
import numpy as np
from . import r44_stereo as M, r44_window as W, r44_deeper as C
TAGS=('Legacy','000','001','110','111')
ARMS=('Base','Known','Center','Tolerant','Both','KnownT','Blur','Wide')
SIZES=W.SIZES
BROAD=SIZES[:3]+((15,15),(15,1),(1,15))
PINS=('550aeba891592619cd0cdabea4779dac61e4613975c44a8e3be334db9b225c35',
'e5a50520e21b62d7c4fa2178feaec8c12e66cd8042c6796a58c48ce8898bec14',
'6c0a49f6d29fe94bc284f74579f57db8f2bd0dbfdfcc03d1f64afd18b87ff5a5')
def options(arm):
    alt=arm in ('Blur','Wide')
    limits=(.6,.65) if alt else (1.35,1.40) if arm in ('Tolerant','Both','KnownT') else (.32,.36)
    return BROAD if arm=='Wide' else SIZES,limits[0],limits[1]
def path(root,pair):
    name,h=pair
    assert '..' not in Path(name).parts and not Path(name).is_absolute()
    p=M.ensure(root/name);assert M.sha(p)==h
    return p
def stats(cam):
    img=cam[-1]*255
    lo,hi=np.percentile(img,[10,90],axis=(1,2),keepdims=True)
    return float(np.max(hi-lo)),np.clip(img,lo,hi).mean((1,2),keepdims=True)
def selected(cam,known,arm,anchor):
    if arm in ('Known','KnownT'):return known
    if arm in ('Base','Tolerant'):return cam
    x=cam[-1]-(stats(cam)[1]-anchor)/255.
    if arm in ('Blur','Wide'):
        for ax in [1,2]:
            x=np.moveaxis(x,ax,0)
            y=np.pad(x,[(1,1),(0,0),(0,0),(0,0)],mode='edge')
            x=np.moveaxis((y[:-2]+2*y[1:-1]+y[2:])*.25,0,ax)
    return (*cam[:3],x)
def inspect(images,key):
    obs,known=images
    for a,b in zip(obs[:3],known[:3]):assert np.array_equal(a,b)
    assert all(q[-1].shape==(2,192,256,3) for q in images)

def fit_energy(cam,sizes):
    s=max(max(t) for t in sizes)-1
    y,x=np.mgrid[-32-s:33+s:2,-22-s:23+s:2]
    p=np.stack(np.broadcast_arrays(x,y,M.Z[:,None,None]),-1)
    a,b=M.pull(cam,p);rows=[]
    for j,(h,w) in enumerate(sizes):
        dy,dx=(s+1-h)//2,(s+1-w)//2
        sl=np.s_[:,dy:len(y)-dy,dx:y.shape[1]-dx]
        score=W.weak if j>=3 else W.rich
        e,extra,tex=score(a[sl],b[sl],W.reducer(h,w))
        ij,val,grid,z=M.refine(e)
        gap=np.min(np.where(abs(M.Z[:,None,None]-grid)>=12,e,np.inf),0)-val
        pick=lambda t:np.take_along_axis(t,ij[None],0)[0]
        rows.append(dict(box=(z>=680)&(z<=820),grid=grid,z=z,cost=val,margin=gap,texture=pick(tex),extra=pick(extra)))
    return {k:np.stack([q[k] for q in rows]) for k in rows[0]}

def propose(energy,limit):
    e=energy;weak=np.arange(6)[:,None,None]>=3
    m=e['box']&np.where(weak,(e['cost']<=limit)&(e['margin']>=.035)&(e['extra']<5)&(e['texture']>=.15),
                (e['cost']<=.08)&(e['margin']>=.01)&(e['texture']>=.02))
    return dict(e,m=m,assignment=W.slate(m,e['cost']))

def combine(cam,check,f,bg,fit_limit,check_limit):
    pick=f['assignment'][-1];sel=pick[None]
    chosen=lambda a:W.select(a,sel)[0]
    z=chosen(f['z']);grid=chosen(f['grid'])
    # Eval only supports actually selected. No alternate proposal may be enabled by validation.
    score=np.zeros(z.shape);res=np.zeros_like(bg['cost'])
    for j in range(6):
        m=pick==j
        if not np.any(m):continue
        p=C.points(j,m,z);a,b=M.pull(cam,p)
        vals=[.5*(C.measure(j,a,h)+C.measure(j,b,h)) for h in M.pull(check,p)]
        score[m]=np.minimum(*vals)
        for i in (0,1):
            res[i,m]=C.confirm_one(cam,check,i,j,p,z[m],bg['depth'][i,m],bg['cost'][i,m])
    weak=pick>=3;fc=np.where(weak,fit_limit,.08);cc=np.where(weak,check_limit,.08)
    before=pick>=0;ok=before&(score<=cc)
    cost=.5*(chosen(f['cost'])+score)
    challenge=(bg['cost']<=fc)&(res<=cc)&(.5*(bg['cost']+res)<=cost+np.where(weak,.035,.01))&before
    prior=W.neighbors(ok,z)
    safe=prior&~challenge.any(0)
    joint,count=C.component(safe,z)
    assert np.all(~joint|safe) and np.all(~safe|ok)
    return dict(z=z,grid=grid,pick=pick,veto=score,alternative=res,fit=before,check=ok,neighbors=prior,far=safe,joint=joint,size=count)

def signature():
    assert tuple(M.sha(Path(x.__file__)) for x in (M,W,C))==PINS
    return dict(code=M.sha(Path(__file__)),parents=list(PINS),arms=list(ARMS),tags=list(TAGS))
def stages(root,files,phase):
    role='observed','known','b-'+phase,'c-'+phase
    assert set(files)==set(role)
    signed=[path(root,files[k]) for k in role]
    pair=tuple(map(M.source,signed[:2]));inspect(pair,phase)
    return pair,C.read(signed[2]),C.read(signed[3])
def filepack(dst,results):
    with dst.open('xb') as f:np.savez_compressed(f,**{name+'_'+k:v for name,arm in results.items() for k,v in arm.items()})
    return M.sha(dst)
def unpack(flat,arm):return {k[len(arm)+1:]:v for k,v in flat.items() if k.startswith(arm+'_')}
def make_fit(src,f0,c0):
    width,mu=stats(src[0]);enabled=width<=12
    saved={};cache={}
    for arm in ARMS if enabled else ['Base']:
        sizes,limit,_=options(arm);cam=selected(*src,arm,mu[:1])
        if arm=='Base':
            f,h=f0,c0
            if enabled:
                raw=fit_energy(cam,sizes);cache['Base']=raw
                r=propose(raw,limit)
                for k in ('z','grid','m','assignment'):assert np.array_equal(f[k],r[k])
        else:
            key={'Tolerant':'Base','Both':'Center','KnownT':'Known'}.get(arm,arm)
            if key not in cache:cache[key]=fit_energy(cam,sizes)
            f=propose(cache[key],limit)
            with patch.object(W,'SIZES',sizes):h=C.propose(cam,f)
        saved[arm]=dict(z=f['z'],grid=f['grid'],assignment=f['assignment'],cost=f['cost'],
                       bg_depth=h['depth'],bg_cost=h['cost'])
    return saved,dict(active=enabled,range=width,center=mu[:,0,0].tolist())

def make_check(src,extra,frozen,meta,b0,c0):
    r,mu=stats(src[0])
    assert (r<=12)==meta['active'] and mu[:,0,0].tolist()==meta['center']
    saved={}
    for arm in ARMS if meta['active'] else ['Base']:
        sizes,fitlim,checklim=options(arm)
        cam=selected(*src,arm,mu[:1]);check=selected(*extra,arm,mu[:1])
        f=unpack(frozen,arm);bg=dict(depth=f['bg_depth'],cost=f['bg_cost'])
        with patch.object(W,'SIZES',sizes):out=combine(cam,check,f,bg,fitlim,checklim)
        if arm=='Base':
            for a,b in [(b0['accept'][-2],out['check']),(b0['accept'][-1],out['neighbors']),
                       (c0['accept'][2],out['far']),(c0['accept'][3],out['joint'])]:
                assert np.array_equal(a,b)
        saved[arm]=out
    return saved

def sealed(root,digest,phase):
    p=root/'lock.json';assert M.sha(p)==digest
    q=json.loads(p.read_bytes());assert q['signature']==signature() and q['phase']==phase
    for k in TAGS:
        assert len(q['cases'][k])==96
        for name,v in q['cases'][k].items():assert M.sha(root/k/(name+'.npz'))==v['sha']
    return q

def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['fit','check']);p.add_argument('--data',required=True,type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--fit',type=Path);p.add_argument('--digest')
    p.add_argument('--inputs',required=True);p.add_argument('--checks')
    a=p.parse_args();data=M.ensure(a.data.resolve());root=data.parent
    out=M.ensure(a.out.resolve(),False)
    assert out.parent==root and data!=out
    def get(stage,h):
        f=data/(stage+'.json');assert M.sha(f)==h
        q=json.loads(f.read_bytes());assert q['phase']==stage and tuple(sorted(q['inputs']))==tuple(sorted(TAGS))
        return q['inputs']
    src=get('fit',a.inputs);verified=a.phase=='check'
    if verified:
        first=M.ensure(a.fit.resolve());proof=sealed(first,a.digest,'fit')
        assert proof['inputs']==a.inputs;validation=get('check',a.checks)
    else:assert not any([a.fit,a.digest,a.checks])
    log=dict(signature=signature(),phase=a.phase,inputs=a.inputs,validation=a.checks,fitted=a.digest,cases={})
    out.mkdir()
    for k in TAGS:
        folder=out/k;folder.mkdir();group={}
        assert len(src[k])==96
        for i,(key,files) in enumerate(sorted(src[k].items()),1):
            clock=time.monotonic();assert len(key)==32 and key.isalnum()
            loc=folder/(key+'.npz');cam,old,h=stages(root,files,'fit')
            if verified:
                extra,b,c=stages(root,validation[k][key],'check')
                meta=proof['cases'][k][key]['light']
                records=make_check(cam,extra,C.read(first/k/loc.name),meta,b,c)
            else:records,meta=make_fit(cam,old,h)
            group[key]=dict(sha=filepack(loc,records),seconds=time.monotonic()-clock,light=meta)
            if i%16==0:print('LIGHT_F',a.phase,k,i,sum(v['light']['active'] for v in group.values()),flush=True)
        log['cases'][k]=group
    f=out/'lock.json';M.put(f,log);h=M.sha(f);sealed(out,h,a.phase)
    print('FREEZE44F',a.phase,5,h,flush=True)
if __name__=='__main__':main()
