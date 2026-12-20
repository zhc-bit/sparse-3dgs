"""45D4a. One same-side check photo at a time, excluded from every proposal.
No candidate, scanner observation, target camera, or GT-dependent score in this module.
"""
from . import r45_mviews as D
from .r45_mviews import KINDS,ARM,SEED,S,C,gauge,eq,R,torch,cv2,M,np,rec,rk,L,P,patch,contexts,pack,infer,time,gc,Path,contextlib,csv,argparse
CAM=(47,43)
MODES=ARM+tuple(k+'Global' for k in KINDS)
def pictures(n):
    assert CAM==S.Pair.PAIRS['check'] and tuple(S.Pair.PAIRS['fit'])==(46,42)
    k,e=S.Pair.cams(n,CAM);rgb,proof=S.Pair.pictures(n,S.Pair.target(rec.DEV),CAM)
    assert rgb.shape==(2,1200,1600,3) and set(proof)=={'47','43'}
    return k,e,rgb,proof
@contextlib.contextmanager
def second():
    make=S.meta
    def version(*files):return make(__file__,D.__file__,*files)
    with patch.object(S,'CAM',CAM),patch.object(S,'images',pictures),patch.object(S,'meta',version):
        yield
def verify(n,t):
    fields,pin=S.loadfields(n,t);q=S.link(n,t,'fields')['request']
    assert tuple(q['cameras'])==CAM and set(q['rgb'])==set(map(str,CAM))
    assert set(fields)==set(CAM)
    for cam,p in fields.items():
        assert np.isfinite(p['az']).all() and p['rgb'].shape==(504,672,3)
        assert M.sha(p['centres'])==M.sha(S.Z.volume(n)['xyz'].astype('f8'))
        assert p['active'][0] and len(p['az'])>1024
    return tuple(c for c in CAM if fields[c]['active'][0]),fields,pin
@torch.no_grad()
def run(n,t,model):
    stamp=R.now();torch.cuda.reset_peak_memory_stats();net,source=model
    original,fields,pin=verify(n,t);src,labels=contexts(n)
    X,_,_,history=S.Routes.source(n)
    req=S.request(n,t,'prior',__file__,D.__file__,C.__file__,gauge.__file__,eq.__file__,
        sources=labels,history=history,field=pin,cameras=list(CAM),seed=SEED,model=source,
        controls=list(KINDS),separation=list(S.Pair.PAIRS['fit']),pivot='side')
    d,done=S.start(n,t,'prior',req)
    if done:return
    rows=[];files=[]
    for cam,p in fields.items():
        if cam not in original:continue
        v=P.View('extra',p['k'],p['e'],504,672,'explore',cam)
        z=R.cpu(R.render(X.obj,v))
        assert np.array_equal(z['z'],p['original'])
        replace=np.clip(np.rint(z['rgb']*255.),0.,255.).astype('u1')
        data={};codes={};states={}
        for mode in KINDS:
            a,e,y,m=pack(src,p,mode,replace)
            start=R.now()
            val,token=infer(net,a,e,y,mode!='NoPose')
            elapsed=R.now()-start
            data[mode]=val;codes[mode]=token;states[mode]=M.sha(y)
            rows.append(dict(scan=n,cam=cam,mode=mode,replaced=m,inputs=M.sha(y),cams=L.digest(dict(K=a,E=e)),
                 token=token,depth=M.sha(val),low=float(val.min()),high=float(val.max()),seconds=elapsed))
        assert states['Native']==states['NoPose']==states['Swapped']!=states['Erased']
        assert codes['Native']==codes['Erased'] and codes['Native']!=codes['Swapped']
        assert len({M.sha(v) for v in data.values()})==len(KINDS)
        path=d/f'cam{cam}.npz';rk.pack(path,**data);files.append(path)
        print('D4_RUN',n,cam,len(data),flush=True)
    assert rows and set(original)==set(CAM)
    S.finish(n,t,'prior',req,stamp,files,rows,True)
def calibrate(n,t):
    st=time.monotonic()
    original,fields,lock=verify(n,t);a=S.link(n,t,'prior');h=rec.sha(S.site(n,t,'prior')/'verified.json')
    assert a['request']['field']==lock and a['request']['separation']==list(S.Pair.PAIRS['fit'])
    q=S.request(n,t,'depth',__file__,C.__file__,D.__file__,prior=h,fields=lock,cameras=list(CAM),models=list(MODES))
    d,done=S.start(n,t,'depth',q)
    if done:return
    stats=[];files=[]
    for cam,p in fields.items():
        if cam not in original:continue
        f=f'cam{cam}.npz';raw=rk.arr(rec.match(S.site(n,t,'prior')/f,a['files'][f]))
        xy,ds,idx,w=C.weights(p);z=p['az']
        data={k:p[k] for k in ('query','mask')}
        assert p['active'][0] and len(xy)>0
        x,y=xy.T
        for method in KINDS:
            g,anchors,row=C.fit_one(p,raw[method],method,0,n,cam)
            local=[];mass=[]
            for j in range(0,len(xy),8192):
                sl=slice(j,j+8192);near=anchors[idx[sl]]
                part,weight=C.correct(w[sl],g[y[sl],x[sl]],near,z[idx[sl]]-near)
                local.append(part[2]);mass.append(weight)
            layer=np.concatenate(local);u=xy[:,0];v=xy[:,1]
            row.update(support=float(np.median(np.concatenate(mass))),pixels=len(xy),
                       correction_mm=float(np.median(abs(layer-g[v,u]))*1e3))
            stats.append(row)
            for suffix,val in (('Layer',layer),('Global',g[v,u])):
                img=np.zeros_like(p['original'],dtype='f4');img[v,u]=val
                assert np.isfinite(img).all();data[method+suffix]=img
        assert set(data)==set(MODES)|{'mask','query'}
        path=d/f;rk.pack(path,**data);files.append(path)
    S.finish(n,t,'depth',q,st,files,stats)
def seal(t):
    pins={};rows=[]
    for n in rec.DEV:
        a=S.link(n,t,'depth');p=S.site(n,t,'depth');q=a['request']
        pins[str(n)]=rec.sha(p/'verified.json')
        assert tuple(q['cameras'])==CAM and tuple(q['models'])==MODES
        y=S.link(n,t,'prior',q['prior'])['request'];assert y['field']==q['fields']
        assert tuple(y['cameras'])==CAM and tuple(y['controls'])==KINDS and tuple(y['separation'])==(46,42)
        _,fields,z=verify(n,t);assert z==q['fields']
        for cam in CAM:
            f=f'cam{cam}.npz'
            data=rk.arr(rec.match(p/f,a['files'][f]));assert set(data)==set(MODES)|{'mask','query'}
            assert np.array_equal(data['query'],fields[cam]['query'])
            for k in MODES:
                assert np.isfinite(data[k]).all() and not data[k][~data['query']].any()
        with (p/'summary.csv').open() as f:rows+=list(csv.DictReader(f))
    assert len(rows)==len(CAM)*len(KINDS)*len(rec.DEV)
    dst=S.base(t,'depth')/'frozen'
    q=dict(tag=t,stage='depth',balls=S.Z.REACH,pins=pins,models=list(MODES),cameras=list(CAM),
        **S.meta(S.__file__,C.__file__))
    rec.put(dst/'request.json',q);rec.table(dst/'summary.csv',rows)
    rec.seal(dst,q,[dst/'request.json',dst/'summary.csv']);rec.verify(dst,q)
    print('D4_DEPTH_LOCK',rec.sha(dst/'verified.json'),flush=True)
def one(t,n,mode,model):
    if mode=='prior':
        S.fields(n,t);run(n,t,model)
    else:calibrate(n,t)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['unit','prior','calibrate','seal'])
    p.add_argument('--tag',default='mv2');a=p.parse_args();assert __debug__ and a.tag.startswith('mv2')
    cv2.setNumThreads(1);assert rec.INPUTS==(22,25,28)
    with second():
        if a.action=='unit':
            for n in rec.DEV:
                k,e,rgb,proof=pictures(n)
                for i in range(2):
                    mask=S.taskmask(S.Z.volume(n)['xyz'].astype('f8'),P.resize(k[i].astype('f8'),.42),e[i])
                    assert mask.any()
                    print('SECOND_IMAGE',n,CAM[i],int(mask.sum()),flush=True)
        elif a.action=='seal':seal(a.tag)
        else:
            model=S.load('prior') if a.action=='prior' else None
            for n in rec.DEV:
                one(a.tag,n,a.action,model);gc.collect()
                if model is not None:torch.cuda.empty_cache()
