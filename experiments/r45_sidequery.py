"""C9b/F4. Candidate building and independent same-side votes in disjoint processes.
Does not access any depth evidence other than the three training images or fitted priors.
"""
from . import r45_sidecal as C,r44_discover as D,r44_shortcheck as Short
from .r45_sidecal import S,rec,rk,L,Path,np,cv2,argparse,time,CAM,gc,full,cKDTree
from .r44_discover import task,surf,R,sh,B,P,W,torch
from .r45_sidedepth import PHOTO
import csv
def book(t,step):return S.base(t,step)/'frozen'
def previous(t,phase):
    d=book(t,phase);val=rec.verify(d)['request']
    assert val['balls']==S.Z.REACH and val['tag']==t
    assert set(val['pins'])==set(map(str,rec.DEV))
    assert val['models']==list(C.MODES if phase=='depth' else PHOTO)
    for n in rec.DEV:rec.match(S.site(n,t,phase)/'verified.json',val['pins'][str(n)])
    return val,rec.sha(d/'verified.json')
def keep(n,t,phase,v,key):
    assert key in PHOTO
    r=S.link(n,t,phase,v['pins'][str(n)]);d=S.site(n,t,phase)
    x=rk.arr(rec.match(d/(key+'.npz'),r['files'][key+'.npz']))
    assert L.digest(x)==r['digest'][key]
    return r,x
def counts(n,key,ids,flags):
    tasks=[];row=dict(scan=n,arm=key)
    assert ((ids>=0)&(ids<24)).all()
    for j in range(24):
        tasks.append(dict(scan=n,arm=key,task=j,**{k:int((a&(ids==j)).sum()) for k,a in flags.items()}))
    for k,a in flags.items():
        assert a.dtype==bool and len(a)==len(ids)
        row[k]=int(a.sum());row[k+'Tasks']=sum(r[k]>0 for r in tasks)
        assert row[k]==sum(r[k] for r in tasks)
    return row,tasks
def save(n,t,step,req,start,maps,summary,rows,extra):
    d=S.site(n,t,step);files=[d/'request.json'];hashes={}
    assert set(maps)==set(PHOTO) and len(rows)==24*len(PHOTO)
    for key,a in maps.items():
        p=d/(key+'.npz');rk.pack(p,**a)
        assert L.digest(a)==L.digest(rk.arr(p));hashes[key]=L.digest(a)
        files.append(p)
    for name,items in [('summary',summary),('tasks',rows),*extra]:
        if items:
            f=d/(name+'.csv');rec.table(f,items);files.append(f)
    rec.seal(d,req,files,digest=hashes,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    S.link(n,t,step);print('C9_STAGE',step,n,rec.sha(d/'verified.json'),flush=True)
def build(n,X,part,dev,views,c,h0):
    a,raw=D.collapse(views);a['centres']=c
    rot=a.pop('rot');N=len(rot)
    q=sh.numpy(surf.quat(B.move(rot))) if N else np.empty((0,4),'f4')
    a.update(quat=q,scale=np.full((N,2),D.SCALE,'f4'),alpha=np.full((N,1),.86,'f4'),kind=np.full(N,3,'i1'))
    allowed=h0['legal']&(h0['task']>=0)&(h0['kind']!=2)&h0['visible'].any(0)
    assert allowed.any()
    a['near']=cKDTree(h0['x'][allowed].astype('f8')).query(a['x'].astype('f8'))[0]*1000.
    assert (a['color']>=0.).all() and (a['color']<=1.).all() and len(np.unique(a['id']))==N
    assert (np.linalg.norm(a['x'].astype('f8')-c[a['task']],axis=1)+D.RADIUS<=D.f.RADIUS).all()
    if N:
        z=D.layer(a);a.update(task.evidence(X,z,part))
        screens=task.footprint(dev,X,z,part['stable2'],a)
        task.glimpses(X,z,a)
    else:
        a.update(strict=np.zeros(0,bool),legal=np.zeros(0,bool),visible=np.zeros((72,0),bool));screens=[]
    a['chosen']=D.pick(a)
    assert (a['id']//(1600*1200)==a['donor']).all()
    mask=a['chosen']
    assert np.all(~mask|(a['strict']&a['legal']&a['visible'].any(0)))
    flags=dict(proposals=np.ones(N,bool),strict=a['strict'],legal=a['legal'],visible=a['legal']&a['visible'].any(0),
        chosen=mask,left=mask&(a['donor']==0),right=mask&(a['donor']==1))
    return a,raw,flags,screens
@torch.no_grad()
def query(n,t):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    _,pin=previous(t,'depth');a=C.read(n,t,pin)
    X,part,h,source=S.Routes.source(n)
    K,E,rgb,pics=S.images(n);c=S.Z.volume(n)['xyz'].astype('f8')
    # Commit source identities without reading the two veto images.
    state=rec.verify(task.folder(n,'tasks1'));assert state['hash']==source
    assert state['request']['source']==X.req
    req=S.request(n,t,'query',__file__,D.__file__,C.__file__,task.__file__,surf.__file__,
        parent=state['request']['parent'],source=X.req,origin=source,previous=pin,pictures=pics,arms=list(PHOTO))
    d,done=S.start(n,t,'query',req)
    if done:return
    dev=task.O.Device(d/'driver')
    maps={};summary=[];rows=[];screen=[]
    for key in PHOTO:
        views=[]
        for j,cam in enumerate(CAM):
            z=full(a[cam][key])*1000. if cam in a else np.zeros((1200,1600),'f4')
            assert np.isfinite(z).all()
            im=rgb[j].astype('f4')/255.
            pts=D.proposal(z,K[j].astype('f4'),E[j].astype('f4'),im,c,j)
            views.append(pts)
        arr,raw,flags,sc=build(n,X,part,dev,views,c,h)
        row,cases=counts(n,key,arr['task'],flags)
        row.update(raw=int(raw),deduplicated=raw-len(arr['id']))
        assert raw>=len(arr['id'])
        summary.append(row);rows+=cases;maps[key]=arr;screen+=[dict(arm=key,**s) for s in sc]
        print('C9_QUERY',n,key,*[row[k] for k in ('raw','proposals','strict','legal','chosen','chosenTasks')],flush=True)
    save(n,t,'query',req,start,maps,summary,rows,[('screens',screen)])
@torch.no_grad()
def veto(n,t):
    start=R.now();torch.cuda.reset_peak_memory_stats();v,pin=previous(t,'query')
    q=S.link(n,t,'query',v['pins'][str(n)])
    a,b,i,pa,_=P.actual(n,'fit','D2a');c,e,j,pb,_=P.actual(n,'check','D2a')
    assert pa==q['request']['pictures'] and set(pa).isdisjoint(pb)
    req=S.request(n,t,'veto',__file__,Short.__file__,D.__file__,P.side.__file__,previous=pin,images=[pa,pb],arms=list(PHOTO))
    d,done=S.start(n,t,'veto',req)
    if done:return
    maps={};rows=[];summary=[]
    for key in PHOTO:
        _,x=keep(n,t,'query',v,key)
        idx=np.flatnonzero(x['chosen'])
        if len(idx):
            raw=Short.inspect(n,D.layer(x),idx,torch.cat([a,c]),torch.cat([b,e]),torch.cat([i,j]))
        else:
            raw={name+'_'+k:np.zeros(0,bool) for name in Short.CONFIG for k in ['inside','inspect','signal','match','yes']}
        left=x['donor'][idx]==0
        def pick(k):return np.where(left,raw['left_'+k],raw['right_'+k])
        flags=dict(chosen=np.ones(len(idx),bool),inside=pick('inside'),sampled=pick('inspect'),texture=pick('signal'),
            match=pick('match'),accepted=pick('yes'),exchange=np.where(left,raw['crossL_yes'],raw['crossR_yes']))
        check=flags['accepted']
        assert ((~check)|flags['match']).all()
        row,z=counts(n,key,x['task'][idx],flags)
        raw.update(eligible=idx,accepted=idx[check],exchange=idx[flags['exchange']])
        maps[key]=raw;rows+=z;summary.append(row)
        print('C9_VETO',n,key,*[row[k] for k in ('chosen','texture','match','accepted','acceptedTasks','exchange')],flush=True)
    save(n,t,'veto',req,start,maps,summary,rows,[])
def seal(t,step):
    pins={};rows=[]
    _,pin=previous(t,'depth' if step=='query' else 'query')
    for n in rec.DEV:
        f=S.site(n,t,step);q=S.link(n,t,step);pins[str(n)]=rec.sha(f/'verified.json')
        assert q['request']['previous']==pin and q['request']['arms']==list(PHOTO)
        with (f/'summary.csv').open() as z:rows+=list(csv.DictReader(z))
    assert len(rows)==len(rec.DEV)*len(PHOTO)
    dst=book(t,step)
    req=dict(tag=t,stage=step,balls=S.Z.REACH,previous=pin,pins=pins,models=list(PHOTO),**S.meta(__file__,S.__file__,C.__file__))
    rec.put(dst/'request.json',req);rec.table(dst/'summary.csv',rows);rec.seal(dst,req,[dst/'request.json',dst/'summary.csv'])
    rec.verify(dst,req);print('C9_SEAL',step,rec.sha(dst/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['query','veto'])
    p.add_argument('--scan',nargs='+',choices=rec.DEV,type=int);p.add_argument('--tag',required=True);p.add_argument('--seal',action='store_true')
    a=p.parse_args()
    if a.seal:assert not a.scan;seal(a.tag,a.stage)
    else:
        assert a.scan;R.setup();cv2.setNumThreads(1)
        for n in a.scan:
            (query if a.stage=='query' else veto)(n,a.tag)
            gc.collect();torch.cuda.empty_cache()
