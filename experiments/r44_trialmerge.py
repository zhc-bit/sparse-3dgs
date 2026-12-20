"""44F17b. Common baseline held re-reading of the frozen cross-baseline merge."""
from . import r44_comparecap as C, r44_liveprobe as V
from .r44_comparecap import Y,X,D,M,T,A,N,G,B,R,sh,rec,rk,L,DEV,np,torch,Path,cKDTree,gc,argparse,mean
from .r44_comparecap import BASES, PINS, COVER, simulate, decode, judge, union
PINS11={"Resolve":{"rel":"a25f73cd8b9f5764496739406654d6a09dca8d9c2322f831a271580e9da1cc67","add":"b5c05036c14e50803be0cbe5cec4a7ae793d773475abfe3150613ab411274824","score":"045e916132d9da3dd011eb8e3eb29a1b89ba5568189d8619c7e337c3455d1dbc"},"Local":{"rel":"b63763f9dec0329c2c8d4b6e0b822b42b34c19dad51368e6ab421339604c4ba0","add":"3286d4edab4e189365b7c3b12d2ba56641dd7a5e04c56464446839845a011405","score":"507c8d63d7063e9fed4efac3010c86e5a20741ac6469482ebe83d4cd3e9e5bf5"}}
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-capTrial'/t)
def source(n):
    _,cert,sign,stat=C.source(n)
    d=Y.root('f17read1')/METHOD
    rec.match(d/'all/verified.json',SCORE);z=rec.verify(d/'all')['request']
    assert z['cover']==COVER and z['tag']=='f17a'+METHOD+'Low' and z['arms']['Long']==ADD
    p=d/f'scan{n}';h=z['pins'][str(n)]
    rec.match(p/'verified.json',h);q=rec.verify(p)['request'];assert q['coverage']==COVER and q['cap']==X.PIN and q['scan']==n
    cert[KEY]=h
    for v in X.rows(p/'protection.csv'):
        if v['arm'] not in ('Low','Long'):continue
        k='Low' if v['arm']=='Low' else KEY
        w=(k,int(v['camera']));sig=tuple(v[x] for x in ('z','identity','alpha','rgb'))
        if k=='Low':assert sign[w]==sig
        sign[w]=sig
    for v in X.rows(p/'metrics.csv'):
        if v['part']!='fg' or v['arm'] not in ('Full','Low','Long'):continue
        k=v['arm'] if v['arm'] in BASES else KEY;w=(k,int(v['view'] if 'view' in v else v['camera']))
        item=tuple(float(v[x]) for x in ('L5','L200','miss','within5','n'))
        if k in BASES:assert stat[w]==item
        stat[w]=item
    assert sum(k==KEY for k,i in stat)==sum(k==KEY for k,i in sign)==21
    return {KEY:(p/'Long','Low','Long')},cert,sign,stat
def task_table(n,points,entries,task,w,xyz,origin):
    grid=A.H.weights(xyz,w)
    tasks=[a for a in X.rows(origin/'tasks.csv') if a['arm']=='Long' and a['exclude']=='Union']
    lookup={(a['rule'],int(a['task'])):a for a in tasks}
    assert len(lookup)==len(tasks)==144
    rows=[]
    for name in ('fixTask','strongTask','riskInside'):
        ix=points['Union'+name];assert np.all(task[ix]<24)
    for peer in BASES:
        seen=entries[peer][0]
        for j in range(24):
            def take(k):
                x=points['Union'+k];return x[task[x]==j]
            ids=take('fixTask');strong=take('strongTask');risk=take('riskInside')
            pos=ids[~seen[ids]];rob=strong[~seen[strong]]
            assert np.isin(rob,pos).all()
            for k,g in grid.items():
                ref=lookup[k,j];f=g[pos].sum();v=g[risk].sum()
                assert abs(g[ids].sum()-v-float(ref['net']))<1.e-6
                rows.append(dict(scan=n,peer=peer,task=j,rule=k,old=len(ids),dup=len(ids)-len(pos),unique=len(pos),
                            strong=len(rob),incorrect=len(risk),prior=float(ref['net']),fix=f,risk=v,net=f-v,robust=g[rob].sum()))
    return rows
@torch.no_grad()
def run(n,t):
    m,cert,signature,old=source(n);q=root(t)/f'scan{n}'
    source_path,base=rec.parent(n,'Native');mesh=base['mesh'];rec.match(source_path/'surface.ply',mesh['sha'])
    req=dict(scan=n,tag=t,records=cert,pins=PINS,cap=X.PIN,cover=COVER,mesh=mesh['sha'],direct=SCORE,added=ADD,balls=V.BALLS,**R.meta(__file__,C.__file__,V.__file__,Y.__file__,X.__file__,T.__file__))
    if (q/'verified.json').exists():rec.verify(q,req);return
    st=R.now();torch.cuda.reset_peak_memory_stats();rec.put(q/'request.json',req)
    ctx=D.context(n,'cross'+t);reg=D.book('fullcap1',X.PIN)
    parents={k:D.load(n,k,reg,ctx) for k in BASES[1:]}
    auth=T.references(n)
    gt,k0,w,eligible,past,_,inside,task=Y.scanner(n,COVER,'Low')
    c=V.centres(n,'Long')[0]*1000.
    rad,task=cKDTree(c).query(gt,workers=2,distance_upper_bound=15.00000001)
    inside=np.isfinite(rad)
    points=T.project(gt,w);world=B.move(gt.astype('f8'))
    target=N.target(DEV);assert N.ready(DEV)==rec.read(target/'eligibility.json')
    bank,_,_,sig=N.bank34(n,DEV,target);cams=G.camera(n,'dev')
    groups=(*BASES,*m.keys());hit={k:torch.zeros((2,len(gt)),device='cuda',dtype=torch.bool) for k in groups}
    zones=N.geo.Zones(n);audit=[];count=0
    for i,k,e,im,y,sets in bank:
        if i not in N.COMMON:continue
        v=cams[i];assert np.array_equal(k,v.k) and np.array_equal(e,v.e)
        fg=sets['fg'][0];valid=fg&(y>0)
        zone=torch.full_like(valid,-1,dtype=torch.int8);zone[valid]=(zones.camera(k,e,y.double(),valid)%8).to(torch.int8)
        z=dict(Full=R.render(ctx.X.obj,v))
        assert all(R.digest(u)==auth[i][name] for name,u in z['Full'].items())
        for key,b in parents.items():
            z[key]=simulate(ctx,b,v)
            assert tuple(R.digest(z[key][name]) for name in ('z','id','alpha','rgb'))==signature[key,i]
        for key,(folder,prefix,arm) in m.items():
            events=rk.arr(folder/f'v{i:02d}'/'events.npz')
            assert int(events['camera'][0])==i
            z[key]=decode(events,z[prefix])
            assert tuple(R.digest(z[key][name]) for name in ('z','id'))==signature[key,i][:2]
        audit+=judge(n,i,fg,z,valid.flatten(),y,old)
        union(k,e,points(i,k,e),y,zone,z,world,hit)
        count+=1
        if count%7==0:print('CROSS_MEDIANS',n,count,flush=True)
    assert count==21 and len(audit)==len(groups)*21
    entries={k:sh.numpy(x) for k,x in hit.items()}
    areas=[];weights=w['area'];strict=k0['zone']==2
    assert np.all(weights>=0.)
    mass=lambda x:float(weights[x].sum())
    for key in groups:
        if key in m:
            table=rk.arr(m[key][0]/'points.npz')
            cases=task_table(n,table,entries,task,w,gt,m[key][0].parent)
            rec.table(q/'cases.csv',cases)
            fix=np.zeros(len(gt),bool);fix[table['Unionfix']]=True
            assert np.all(entries[key][1,fix]) and np.all(strict[fix])
            risk=float(weights[table['Unionrisk']].sum())
        else:
            fix=np.zeros(len(gt),bool);risk=0.
        for peer in BASES:
            for domain,a,b in [('projected',entries[key][0],entries[peer][0]),
                                ('hidden',entries[key][1]&strict,entries[peer][1]&strict),
                                ('task',entries[key][1]&strict&inside,entries[peer][1]&strict&inside)]:
                pos=a&~b;neg=b&~a;net=mass(pos)-mass(neg)
                assert abs(net-(mass(a)-mass(b)))<1.e-5
                extra=mass(fix&~entries[peer][0])
                areas.append(dict(scan=n,arm=key,peer=peer,domain=domain,covered=mass(a),compare=mass(b),
                    positive=mass(pos),negative=mass(neg),net=net,matches=int(pos.sum()),lost=int(neg.sum()),
                    paired=extra,risk=risk,strictnet=extra-risk))
    rec.table(q/'coverage.csv',areas);rec.table(q/'views.csv',audit)
    masks={k:np.packbits(v,axis=1) for k,v in entries.items()}
    for k,v in masks.items():assert np.array_equal(np.unpackbits(v,axis=1,count=len(gt)).astype(bool),entries[k])
    rk.pack(q/'masks.npz',**masks)
    rec.seal(q,req,[q/f for f in ('coverage.csv','views.csv','masks.npz','request.json','cases.csv')],
        maskDigest=L.digest(masks),size=len(gt),elapsed=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(q,req);print('CROSS_VALID',n,flush=True)
def lock(t):
    pins={};allrows=[];grouped=[];tasks=[]
    for n in DEV:
        d=root(t)/f'scan{n}';v=rec.verify(d);assert v['request']['pins']==PINS
        pins[str(n)]=rec.sha(d/'verified.json');allrows+=X.rows(d/'coverage.csv')
        tasks+=X.rows(d/'cases.csv');raw=X.rows(d/'views.csv')
        for k in sorted({r['arm'] for r in raw}):
            rows=[x for x in raw if x['arm']==k];assert len(rows)==21
            score={key:mean(float(z[key]) for z in rows) for key in ('L5','L200','FullH5','LowH5','MidH5','FullH20','LowH20','MidH20')}
            for key in ['miss','within5','over20']:score[key]=mean(float(z[key])/int(z['n']) for z in rows)
            grouped.append(dict(scan=n,arm=k,**score))
    assert len(grouped)==16 and len(allrows)==144 and len(tasks)==1728
    q=root(t)/'all';req=dict(tag=t,pins=pins,**R.meta(__file__))
    rec.table(q/'coverage.csv',allrows);rec.table(q/'views.csv',grouped)
    rec.table(q/'cases.csv',tasks);rec.seal(q,req,[q/'coverage.csv',q/'views.csv',q/'cases.csv']);rec.verify(q,req)
    print('F17_RECHECK',rec.sha(q/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=PINS11,required=True)
    a=p.parse_args();METHOD=a.method;a.tag='gateF17'+METHOD;KEY='Low'+METHOD+'Long'
    ADD=PINS11[METHOD]['add'];SCORE=PINS11[METHOD]['score'];assert __debug__;R.setup();R.renderer.check_id()
    for n in DEV:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
    lock(a.tag)
