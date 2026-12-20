"""R44F9 common evaluation at all 21 cameras. Model outputs stay frozen.
Use exact changed-ray decompression and first-hit union on scanner samples.
"""
from . import r44_capread as Y
from .r44_capread import X,D,M,T,A,N,G,B,R,sh,rec,rk,L,DEV,np,torch,Path,cKDTree,gc,argparse,mean
PINS=["79c73b1a3286b793f08ef866c27f0d54860d18df073fcd99885b83d5ac0508cc","7220c684df12cbd87cdbcd1351657d7935dfaf873be04d815408b95518b8af93","80d6f989cf8b17e4ed6bbfaccd8b751fcdaae670c196a2dd70c874465c247f06","6b67f3470bf9b1a09b3c15916eacae6391d3edb5c5510ab92156848db985e768","9001fc7d52121b719098acab6a29db5a22978453ae6f925fa7fe3eb3912d00a2","1fbca278842f9103d351dda141f75b7899e5e4aeda4f7ab64982d583b8d06e50"]
COVER='56f0a8a176287c6bd26a8ece9f07c3cfa67676f6097043ac0cfa9d107b9eb058'
BASES=('Full','Low','Mid')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-capPair'/t)
def source(n):
    models={};cert={};sign={};stat={}
    for i,h in enumerate(PINS):
        b='H'+str(i);label='Low' if i%2==0 else 'Mid';d=Y.root('bothC2')/b
        rec.match(d/'all/verified.json',h);z=rec.verify(d/'all')['request']
        assert z['cover']==COVER and z['tag']=='frontC1'+label
        p=d/f'scan{n}';r=z['pins'][str(n)];rec.match(p/'verified.json',r)
        q=rec.verify(p)['request'];assert q['coverage']==COVER and q['cap']==X.PIN and q['scan']==n
        cert[b]=r
        for v in X.rows(p/'protection.csv'):
            a=v['arm'];key=label if a==label else label+a
            w=(key,int(v['camera']));sig=tuple(v[x] for x in ('z','identity','alpha','rgb'))
            if w in sign:assert sign[w]==sig
            sign[w]=sig
        for v in X.rows(p/'metrics.csv'):
            if v['part']!='fg':continue
            a=v['arm'];key=a if a in BASES else label+a;w=(key,int(v['view'] if 'view' in v else v['camera']))
            item=tuple(float(v[x]) for x in ('L5','L200','miss','within5','n'))
            if w in stat:assert item==stat[w]
            stat[w]=item
        for k in z['arms']:
            branch=label+k;assert branch not in models
            models[branch]=(p/k,label,k)
    assert len(models)==10 and len(stat)==273 and len(sign)==252
    return models,cert,sign,stat
def simulate(ctx,b,v):
    cam,g=R.forward(ctx.X.obj,v);u=B.weights(b,v,('Local',))['Local']
    return B.render(v,cam,B.combine(g,b,u))
def decode(q,base):
    z=base['z'].clone().contiguous();who=base['id'].clone().contiguous()
    px=B.move(q['pixel'].astype('i8'))
    assert torch.equal(z.view(-1)[px],B.move(q['z_ref'])) and torch.equal(who.view(-1)[px],B.move(q['previous']))
    assert bool((who.view(-1)[px]<0).all())
    z.view(-1)[px]=B.move(q['z_trial']).to(z.dtype)
    who.view(-1)[px]=B.move(q['now']).to(who.dtype)
    return dict(z=z,id=who)
def judge(n,i,f,depths,msk,y,stat):
    z={k:x['z'].double().flatten()[msk]*1000. for k,x in depths.items()}
    gt=y.flatten()[msk].double()
    e={k:torch.where(v>.01,(v-gt).abs(),torch.full_like(v,1.e9)) for k,v in z.items()}
    rows=[]
    for key,err in e.items():
        value=dict(L5=err.clamp_max(5.).mean().item(),L200=err.clamp_max(200.).mean().item(),
          miss=int((z[key]<=.01).sum()),within5=int((err<=5.).sum()),n=len(gt))
        assert max(abs(a-b) for a,b in zip(value.values(),stat[key,i]))<1.e-5,(n,i,key,value,stat[key,i])
        row=dict(scan=n,camera=i,arm=key,**value,over20=int(((z[key]>.01)&(err>20.)).sum()))
        for parent in BASES:
            for th in (5,20):
                row[parent+'H'+str(th)]=int(((e[parent]<=th)&(err>th)).sum())/len(gt)
        rows.append(row)
    return rows
def union(k,e,idx,y,zone,depths,gt,hit):
    i,px,_=idx
    F=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float64)
    K,E=F(k),F(e);pix=torch.stack((px%1600,px//1600,torch.ones_like(px)),1).double()
    uv=pix@torch.linalg.inv(K).T
    target=gt[i];measured=y.flatten()[px].double()
    zhide=(zone.flatten()[px]==2)
    for key,m in depths.items():
        z=m['z'].flatten()[px].double()*1000.
        ok=(z>10.)&((z-measured).abs()<=5.)
        cand=(uv*z[:,None]-E[None,:3,3]*1000.)@E[:3,:3]
        good=ok&(((cand-target)**2).sum(1)<=25.)
        hit[key][0,i[good]]=True;hit[key][1,i[good&zhide]]=True
@torch.no_grad()
def run(n,t):
    m,cert,signature,old=source(n);q=root(t)/f'scan{n}'
    source_path,base=rec.parent(n,'Native');mesh=base['mesh'];rec.match(source_path/'surface.ply',mesh['sha'])
    req=dict(scan=n,tag=t,records=cert,pins=PINS,cap=X.PIN,cover=COVER,mesh=mesh['sha'],**R.meta(__file__,Y.__file__,X.__file__,T.__file__))
    if (q/'verified.json').exists():rec.verify(q,req);return
    st=R.now();torch.cuda.reset_peak_memory_stats();rec.put(q/'request.json',req)
    ctx=D.context(n,'cross'+t);reg=D.book('fullcap1',X.PIN)
    parents={k:D.load(n,k,reg,ctx) for k in BASES[1:]}
    auth=T.references(n)
    gt,k0,w,eligible,past,_,inside,task=Y.scanner(n,COVER,'Low')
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
    assert count==21 and len(audit)==273
    entries={k:sh.numpy(x) for k,x in hit.items()}
    areas=[];weights=w['area'];strict=k0['zone']==2
    assert np.all(weights>=0.)
    mass=lambda x:float(weights[x].sum())
    for key in groups:
        if key in m:
            table=rk.arr(m[key][0]/'points.npz')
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
    rec.seal(q,req,[q/f for f in ('coverage.csv','views.csv','masks.npz','request.json')],
        maskDigest=L.digest(masks),size=len(gt),elapsed=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(q,req);print('CROSS_VALID',n,flush=True)
def lock(t):
    pins={};allrows=[];grouped=[]
    for n in DEV:
        d=root(t)/f'scan{n}';v=rec.verify(d);assert v['request']['pins']==PINS
        pins[str(n)]=rec.sha(d/'verified.json');allrows+=X.rows(d/'coverage.csv')
        raw=X.rows(d/'views.csv')
        for k in sorted({r['arm'] for r in raw}):
            rows=[x for x in raw if x['arm']==k];assert len(rows)==21
            score={key:mean(float(z[key]) for z in rows) for key in ('L5','L200','FullH5','LowH5','MidH5','FullH20','LowH20','MidH20')}
            for key in ['miss','within5','over20']:score[key]=mean(float(z[key])/int(z['n']) for z in rows)
            grouped.append(dict(scan=n,arm=k,**score))
    assert len(grouped)==52 and len(allrows)==468
    q=root(t)/'all';req=dict(tag=t,pins=pins,**R.meta(__file__))
    rec.table(q/'coverage.csv',allrows);rec.table(q/'views.csv',grouped)
    rec.seal(q,req,[q/'coverage.csv',q/'views.csv']);rec.verify(q,req)
    print('CAP_PAIR',rec.sha(q/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='pairA')
    a=p.parse_args();assert __debug__;R.setup();R.renderer.check_id()
    for n in DEV:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
    lock(a.tag)
