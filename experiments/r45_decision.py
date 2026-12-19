"""C5 source-only decision. Freeze all withdrawals, forecasts and controls before scoring."""
from . import r45_withdraw as W
from .r45_withdraw import T,F,H,G,A,J,B,rec,P,R,meta,np,argparse,time,SOURCES,Path,cKDTree
def directory(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results'/'45C-decisions'/t)
def reconstruct(n,k,t,src):
    d=W.where(n,t,k)
    rec.match(d/'verified.json',src['sets'][f'{n}-{k}'])
    v=rec.verify(d);q=v['request'];r,pin=W.get(n,k)
    assert q['locations']==pin and q['data']==B.M.sha(r['x'])
    for key,digest in q['code'].items():rec.match(Path(__file__).parent/key,digest)
    with np.load(d/'anchors.npz',allow_pickle=False) as f:a={x:f[x] for x in f.files}
    assert q['original']==B.M.sha(a['pts']) and q['metric']==B.M.sha(a['az'])
    assert np.array_equal(r['label'],a['label'])
    drops,stats=T.partition(a['uv'],a['pts'],a['az'],q['seed'])
    assert np.array_equal(drops,a.pop('drops'))
    a['ds'],a['I']=cKDTree(a['pts']).query(a['uv'],k=32)
    a.update(b=1,pre=len(a['pts']))
    masks={'Base':a,**{key:T.remove(a,g) for key,g in zip(T.MODES,drops)}}
    log=H.records(d,v,'summary.csv');reports=[]
    assert len(log)==5 and len({x['noise'] for x in log})==1
    ys={}
    for mode,mask in masks.items():
        with np.load(d/(mode+'.npz'),allow_pickle=False) as f:ys[mode]=f['y']
        row,=[x for x in log if x['mode']==mode];reports.append(row)
        assert row['relative']==B.M.sha(ys[mode]) and row['mask']==B.M.sha(mask['pts']) and row['metric']==B.M.sha(mask['az'])
    K,E=R.src.camera(n,SOURCES)
    uv,dep=P.project(r['x'],K[1],E[1])
    np.testing.assert_allclose(a['z'],dep,rtol=0.,atol=.000003)
    ray=r['ray']@E[1][:3,:3][2];assert ray.min()>.35 and ray.max()<=1.0001
    return a,masks,ys,ray,reports
def effects(n,a,masks,ys,ray):
    z=a['z'];L=a['label']
    base,_,sd=A.estimates(n,a,ys['Base'],'Base')
    def shrink(v):return np.clip(.25*(v-z),-.006,.006)
    movement=shrink(base['MarLocal']);sigma=sd/ray
    allpred={};scores={};extra=dict(K=z,sigma=sigma,axis=ray,factual=base['MarLocal'])
    for key in T.MODES:
        directed,_,_=A.estimates(n,a,ys[key],key)
        adjust,_,_=A.estimates(n,masks[key],ys['Base'],key)
        both,_,_=A.estimates(n,masks[key],ys[key],key)
        allpred[key]=dict(Guide=directed['MarLocal'],Cal=adjust['MarLocal'],Both=both['MarLocal'],Plane=adjust['Plane'],Local=adjust['Local'])
        for label,x in allpred[key].items():extra[key+label]=x
    for name,(left,right) in zip(('Side','Mix'),[T.MODES[:2],T.MODES[2:]]):
        for col in allpred[left]:
            signed=allpred[left][col]-allpred[right][col]
            scores[name+col]=abs(signed)/ray
            extra[name+col]=signed/ray
    out,low,at=T.select(L,movement,sigma,scores)
    out['PlaneAll']=shrink(base['Plane']);out['LocalAll']=shrink(base['Local'])
    out['PlaneSame']=np.where(out['SideGuide']!=0,out['PlaneAll'],0.)
    out['LocalSame']=np.where(out['SideGuide']!=0,out['LocalAll'],0.)
    for label,(left,right) in zip(('Bound','MixBound'),[T.MODES[:2],T.MODES[2:]]):
        y=T.conservative(movement,shrink(allpred[left]['Guide']),shrink(allpred[right]['Guide']))
        out[label]=y;out[label+'Noise']=at(sigma,y!=0.)
        out[label+'Random']=at(np.random.default_rng(450700+n).random(len(z)),y!=0.)
    assert all(np.isfinite(v).all() and abs(v).max()<=.006 for v in out.values())
    return out,extra
def compute(t,h):
    st=time.monotonic();src=W.book(t);rec.match(src/'verified.json',h);lock=rec.verify(src)['request']
    assert lock['fresh']==W.NEW and lock['original']==G.LOCK and lock['n']==3981
    d=directory(t);req=dict(tag=t,source=h,**meta(__file__,W.__file__,T.__file__,A.__file__,H.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);print('DECISIONS',rec.sha(d/'verified.json'));return
    rec.put(d/'request.json',req);rows=[];debug=[];summary=[]
    for n in rec.DEV:
        for k in W.SAMPLES:
            a,masks,ys,ray,logs=reconstruct(n,k,t,lock)
            out,info=effects(n,a,masks,ys,ray);summary+=logs
            for i,l in enumerate(a['label']):
                f=dict(scan=n,model=k,task=i,cls=int(l))
                rows.append(dict(**f,**{key:float(x[i]) for key,x in out.items()}))
                debug.append(dict(**f,**{key:float(x[i]) for key,x in info.items()}))
            print('C5_ACTIONS',n,k,len(a['label']),np.count_nonzero(out['Noise']),np.count_nonzero(out['Bound']),flush=True)
    assert len(rows)==len(debug)==3981
    files=[d/'request.json']
    for key,table in [('proposals',rows),('details',debug),('summary',summary)]:
        p=d/(key+'.csv');rec.table(p,table);files.append(p)
    rec.seal(d,req,files,n=len(rows),columns=list(out),seconds=time.monotonic()-st);rec.verify(d,req)
    print('DECISIONS',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--lock',required=True)
    a=p.parse_args();compute(a.tag,a.lock)
