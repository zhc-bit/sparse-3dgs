"""45D4b. CPU only. One depth test on frozen 45D1 proposals. No GT.
Cross-scene controls act on the check photo branch only.
"""
from . import r45_crossprior as X,r45_mjudge as M,r45_sidequery as U
from .r45_crossprior import CAM,MODES,S,P,rec,rk,L,np,time,argparse,csv,cv2,Path
ARMS=('NativeCheck','MatchedCheck','NoPoseCheck','SwappedCheck','ErasedCheck','RGBJoint','Specific')
PAST='mv1'
OLD='84341a8bf2ebaa86c7b4771a11898b48d1a92ee1f4f5dfbc2a572c976782dca2'
def proposal(arm):
    return 'MatchedLayer' if arm=='MatchedCheck' else 'NativeLayer'
def method(arm):
    return arm[:-5]+'Layer' if arm.endswith('Check') else 'NativeLayer'
def previous():
    with M.variant():
        v,h=U.previous(PAST,'veto');q,z=U.previous(PAST,'query')
    assert h==OLD and v['previous']==z
    return q,v,z
def original(n,q,v,k):
    with M.variant():
        c,a=U.keep(n,PAST,'query',q,k);b,y=U.keep(n,PAST,'veto',v,k)
    ids=np.flatnonzero(a['chosen']);assert np.array_equal(y['eligible'],ids)
    assert c['request']['pictures']==b['request']['images'][0]
    left=a['donor'][ids]==0;assert set(a['donor'][ids])<={0,1}
    rgb=np.where(left,y['left_yes'],y['right_yes'])
    assert np.array_equal(y['accepted'],ids[rgb])
    return a,ids,left,rgb,b['request']['images']
def prior(t):
    d=U.book(t,'depth');q=rec.verify(d)['request']
    assert q['balls']==S.Z.REACH and q['tag']==t and tuple(q['models'])==MODES and tuple(q['cameras'])==CAM
    assert set(q['pins'])==set(map(str,rec.DEV))
    return q,rec.sha(d/'verified.json')
def load(n,t,book):
    d=S.site(n,t,'depth');z=S.link(n,t,'depth',book['pins'][str(n)])
    with X.second():_,fields,h=X.verify(n,t)
    assert z['request']['fields']==h;qq=S.link(n,t,'fields',h)['request']
    bank={}
    for c in CAM:
        name=f'cam{c}.npz';a=rk.arr(rec.match(d/name,z['files'][name]))
        assert np.array_equal(a['query'],fields[c]['query'])
        bank[c]=(fields[c],a)
    return bank,qq['rgb']
def footprint(u,z,img,ok):
    assert u.shape==(len(z),2) and np.isfinite(u).all() and np.all(z>.1)
    x,y=np.floor(u).astype('i8').T;a,b=u[:,0]-x,u[:,1]-y
    dx=np.array([0,1,0,1]);dy=np.array([0,0,1,1])
    h,w=img.shape;inside=(x>=0)&(x+1<w)&(y>=0)&(y+1<h)
    i=np.clip(x[:,None]+dx,0,w-1);j=np.clip(y[:,None]+dy,0,h-1)
    m=img[j,i].astype('f8')
    valid=inside&ok[j,i].all(1)&(m.min(1)>0.)&np.isfinite(m).all(1)
    value=m[:,0]*(1.-a)*(1.-b)+m[:,1]*a*(1.-b)+m[:,2]*(1.-a)*b+m[:,3]*a*b
    dist=np.max(abs(m-z[:,None]),1)
    strict=valid&(dist<=.005)
    return dict(inside=inside,valid=valid,yes=strict,center=valid&(abs(value-z)<=.005),
        residual=np.where(valid,(value-z)*1000.,9999.),worst=np.where(valid,dist*1000.,9999.),
        span=np.where(valid,np.ptp(m,axis=1)*1000.,9999.))
def raw(bank,a,ids):
    points=a['x'][ids].astype('f8');data={}
    for cam in CAM:
        p,r=bank[cam];u,z=P.project(points,p['k'],p['e'])
        assert np.array_equal(p['centres'],a['centres'])
        for k in X.ARM:data[cam,k]=footprint(u,z,r[k],r['query'])
    return data
def select(arm,ids,left,rgb,cache):
    k=method(arm);d={};checks=[]
    for cam,label in zip(CAM,('left','right')):
        r=cache[cam,k];hit=r['yes'].copy()
        if arm=='RGBJoint':hit&=rgb
        if arm=='Specific':hit&=~cache[cam,'ErasedLayer']['yes']
        d[label+'_yes']=hit;checks.append(hit)
    mine=lambda field:np.where(left,cache[CAM[0],k][field],cache[CAM[1],k][field])
    for name in ('inside','valid','center','residual','span','worst','yes'):d[name]=mine(name)
    vote=np.where(left,*checks);cross=np.where(left,*checks[::-1])
    assert not (d['yes']&~d['center']).any() and not (vote&~d['yes']).any()
    d.update(eligible=ids,accepted=ids[vote],exchange=ids[cross],rgb=rgb)
    flags=dict(chosen=np.ones(len(ids),bool),inside=d['inside'],valid=d['valid'],center=d['center'],
         four=d['yes'],rgb=rgb,accepted=vote,exchange=cross,overlap=vote&rgb,new=vote&~rgb,lost=~vote&rgb)
    return d,flags
def run(n,t):
    old,oldv,pin=previous();depth,h=prior(t);bank,pics=load(n,t,depth)
    origin={};prepared={}
    for k in ('NativeLayer','MatchedLayer'):
        a,ids,left,rgb,proof=original(n,old,oldv,k)
        assert proof[1]==pics and set(proof[0]).isdisjoint(proof[1])
        origin[k]=(a,ids,left,rgb);prepared[k]=raw(bank,a,ids)
    req=S.request(n,t,'veto',__file__,X.__file__,M.__file__,U.__file__,previous=pin,old=OLD,depth=h,images=proof,
        arms=list(ARMS),sources={k:proposal(k) for k in ARMS},models={k:method(k) for k in ARMS},tolerance=.005,
        location=depth['pins'][str(n)],origin=old['pins'][str(n)])
    d,done=S.start(n,t,'veto',req)
    if done:return
    rows=[];tasks=[];digest={};files=[d/'request.json'];check={}
    for arm in ARMS:
        k=proposal(arm);a,ids,left,rgb=origin[k]
        val,flags=select(arm,ids,left,rgb,prepared[k])
        row,table=U.counts(n,arm,a['task'][ids],flags);rows.append(row);tasks+=table
        check[arm]=flags['accepted']
        path=d/(arm+'.npz');rk.pack(path,**val);files.append(path)
        digest[arm]=L.digest(val);assert digest[arm]==L.digest(rk.arr(path))
        print('D4_GATE',n,arm,row['chosen'],row['valid'],row['center'],row['accepted'],row['acceptedTasks'],flush=True)
    assert np.array_equal(check['RGBJoint'],check['NativeCheck']&origin['NativeLayer'][3])
    assert np.array_equal(check['Specific'],check['NativeCheck']&~check['ErasedCheck'])
    for k,z in [('summary',rows),('tasks',tasks)]:
        path=d/(k+'.csv');rec.table(path,z);files.append(path)
    rec.seal(d,req,files,digest=digest);S.link(n,t,'veto')
def seal(t):
    old,oldv,pin=previous();dep,h=prior(t);rows=[];pins={};tasks=[]
    for n in rec.DEV:
        v=S.link(n,t,'veto');q=v['request'];p=S.site(n,t,'veto');pins[str(n)]=rec.sha(p/'verified.json')
        assert q['old']==OLD and q['depth']==h and q['previous']==pin and tuple(q['arms'])==ARMS
        assert q['origin']==old['pins'][str(n)] and q['location']==dep['pins'][str(n)]
        with (p/'summary.csv').open() as f:rows+=list(csv.DictReader(f))
        with (p/'tasks.csv').open() as f:tasks+=list(csv.DictReader(f))
    assert len(rows)==len(rec.DEV)*len(ARMS) and len(tasks)==24*len(rows)
    q=dict(tag=t,stage='veto',balls=S.Z.REACH,previous=pin,old=OLD,depth=h,models=list(ARMS),
         pins=pins,**S.meta(__file__,S.__file__,X.__file__,M.__file__,U.__file__))
    p=U.book(t,'veto');rec.put(p/'request.json',q)
    rec.table(p/'summary.csv',rows);rec.table(p/'tasks.csv',tasks)
    rec.seal(p,q,[p/k for k in ('request.json','summary.csv','tasks.csv')]);rec.verify(p,q)
    print('D4_VETO_LOCK',rec.sha(p/'verified.json'),flush=True)
def unit():
    img=np.full((3,4),1.,'f8');ok=img>0;img[1,2]=1.006
    uv=np.array([[.4,.5],[1.,0.],[1.25,.5],[3.,0.],[-.005,1.],[0.,0.]])
    z=np.array([1.,1.,1.,1.,1.,1.008]);r=footprint(uv,z,img,ok)
    assert list(r['yes'])==[1,0,0,0,0,0] and list(r['center'])==[1,1,1,0,0,0]
    ok[1,1]=False;assert not footprint(uv,z,img,ok)['yes'].any()
    assert len(footprint(uv[:0],z[:0],img,ok)['valid'])==0
    q,v,pin=previous()
    for n in rec.DEV:
        for k in ('NativeLayer','MatchedLayer'):
            a,i,left,rgb,pics=original(n,q,v,k);print('D4_IDS',n,k,len(i),int(rgb.sum()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['unit','vote','seal']);p.add_argument('--tag',default='mv2')
    a=p.parse_args();assert __debug__ and a.tag.startswith('mv2');cv2.setNumThreads(1)
    if a.mode=='unit':unit()
    elif a.mode=='seal':seal(a.tag)
    else:
        for n in rec.DEV:run(n,a.tag)
