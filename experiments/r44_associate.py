"""Ray-level falsification: a scanner point must project into a changed native pixel.
Extra claims of novel geometry require real median intersections, never Gaussian centers.
"""
import argparse,time,gc
import numpy as np, torch
from scipy.spatial import cKDTree
from . import r44_quadrature as Q
from .r44_quadrature import F,N,R,rec,rk,geo,L
LOCKS={"24":"6cec54f2c3456df2a4839cdba07c61295183394208e330ba35240cb1d8151025","37":"755cd560b63e67b9043aa5fa501bb18fb67d0e27af277b3341e6d348f7709505","40":"723093ddf8ace11f0374bb7f30d8d2000a4d2ae24d8bd55a620ef99319b21d9a","106":"4142a75e60a3fe9d220c1aaae2722721b9d26d431730775c1e513f6667cf0422"}

def place(n,tag='match1'):return R.location(n,tag,'44C-associations')
def inputs(n):
    stl,gt,raw,meas=Q.scanned(n);d=Q.folder(n)
    rec.match(d/'verified.json',LOCKS[str(n)])
    q=rec.verify(d);w=rk.arr(d/'density.npz');assert L.digest(w)==q['digest']
    assert q['request']['reference']==Q.PINS[str(n)]
    return gt,raw,w

def stock(n,books):
    names=F.names(books);pins={};paths={};meta={};stats={}
    for i,(folder,book) in enumerate(books):
        tag='nativeD'+str(i+1);v=rk.arr(folder/'lookup.npz')
        for a in book['request']['order']:
            d=N.scorepath(tag,n,a);doc=rec.verify(d);r=doc['request']
            assert r['scan']==n and r['tag']==tag and r['arm']==a and r['cameras']==list(N.COMMON)
            assert r['candidate']==book['request']['sets'][a] and r['base']=='K'
            pins[a]=rec.sha(d/'verified.json');paths[a]=d
            meta[a]=(v[a+'_task'],v[a+'_action'])
            stats[a]={x['arm']:x for x in book['summary']}[a]
    pieces={k:[] for k in names}
    for j in range(12,84):
        f=F.load_view(books,j)
        for k in names:
            idx=f[k+'_i']-1016064
            live=idx>=0
            ix=idx[live];t,a=meta[k]
            px=f[k+'_p'][live]
            pieces[k].append(dict(x=F.points(f,px,f[k+'_z'][live]),task=t[ix],act=a[ix],
                view=np.full(len(ix),j-12,'i2'),pixel=px))
    clouds={k:{field:np.concatenate([p[field] for p in p0]) for field in p0[0]} for k,p0 in pieces.items()}
    for k in names:assert len(clouds[k]['act'])==stats[k]['appended']
    return paths,clouds,pins
def against(table,xyz,task,act):
    # Query task-aware 5 mm neighbourhoods and a stricter same-physical-action test.
    n=len(xyz);found=np.zeros(n,bool);exact=found.copy();two=found.copy()
    for t in np.unique(task):
        sel=np.flatnonzero(task==t);use=np.flatnonzero(table['task']==t)
        if not len(use):continue
        dist,idx=cKDTree(table['x'][use]).query(xyz[sel],k=1,eps=0.,workers=2)
        found[sel]=dist<=5.
        where=use[np.argsort(table['act'][use],kind='stable')]
        code=table['act'][where];first=np.searchsorted(code,act[sel]);end=np.searchsorted(code,act[sel],side='right')
        positive=np.flatnonzero(found[sel]&(end>first));hits=np.zeros(len(sel),'i4')
        if not len(positive):continue
        width=int((end-first).max())
        seen=np.full(len(sel),-1,'i2')
        for offset in range(width):
            p=positive[(end-first)[positive]>offset]
            if not len(p):break
            ix=where[first[p]+offset]
            v=table['x'][ix]-xyz[sel[p]]
            ok=(v*v).sum(1)<=25.
            b=p[ok];cam=table['view'][ix[ok]]
            hits[b]+=((seen[b]<0)|(seen[b]!=cam))
            seen[b]=cam
        exact[sel]=hits>0;two[sel]=hits>=2
    assert not (two&~exact).any() and not (exact&~found).any()
    return found,exact,two
def join_frame(n,v,a,path,x,tag,wire,pix,ref,strict):
    # Every reassigned scanner point is tracked, including non-scored samples.
    d=path/f'v{v:02d}'
    p=rec.read(d/'verified.json')
    assert p['view']==v
    px=x['pixel'];ok=x['zone']>=0
    orig=x['previous']>=0;trial=x['now']>=0;new=x['task']>=0
    assert np.array_equal(new,x['now']>=1016064)
    assert np.array_equal(new,x['action']>=0)
    assert len(px)==len(np.unique(px))
    true=x['measured'].astype('f8');z0=x['z_ref'].astype('f8')*1000.;z1=x['z_trial'].astype('f8')*1000.
    c0=orig&(abs(z0-true)<=5);c1=trial&(abs(z1-true)<=5)
    flags=dict(repair5=~c0&c1,repair5_added=~c0&c1&new,repair5_old=~c0&c1&~new,H5=c0&~c1,
               gain_bad=~orig&trial&~c1,gained=~orig&trial,lost=orig&~trial,new_layer=new)
    assert [z['zone'] for z in p['effects']]==list(geo.ZONES)
    for j,u in enumerate(p['effects']):
        select=x['zone']==j
        for k,g in flags.items():assert int((g&select).sum())==u[k],(n,v,a,k)
    if not len(px):return None
    wire.fill_(-1)
    wire[torch.as_tensor(px,dtype=torch.long,device='cuda')]=torch.arange(len(px),device='cuda',dtype=torch.int32)
    matched=wire[pix];sel=torch.where(matched>=0)[0]
    ix=R.sh.numpy(matched[sel]);refs=R.sh.numpy(ref[sel])
    assert (ix>=0).all() and ok[ix].all()
    row=dict(i=refs.astype('i4'),v=np.full(len(ix),v,'i2'),px=px[ix],task=x['task'][ix],act=x['action'][ix],z=x['zone'][ix],
         strict=strict[refs],before=z0[ix].astype('f4'),after=z1[ix].astype('f4'),measured=true[ix].astype('f4'),
         **{k:b[ix] for k,b in flags.items()})
    uv=np.column_stack([row['px']%1600,row['px']//1600])
    row['hit']=R.P.unproject(uv,z1[ix]*.001,x['K'],x['E'])*1000.
    return row
@torch.no_grad()
def audit(n,tag):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats();d=place(n,tag)
    gt,m,w=inputs(n);books=F.banks(n);names=F.names(books)
    paths,clouds,pins=stock(n,books)
    req=dict(scan=n,tag=tag,observations=pins,scanner=LOCKS[str(n)],bank=F.PINS[str(n)],**R.meta(__file__,Q.__file__,F.__file__,N.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);rows=[];logs={a:[] for a in names}
    T=lambda a:torch.as_tensor(a,device='cuda',dtype=torch.float64)
    G=T(gt);mask=torch.as_tensor(w['valid'],device='cuda')
    buf=torch.empty(1600*1200,dtype=torch.int32,device='cuda')
    for j,v in enumerate(N.COMMON):
        data={a:rk.arr(paths[a]/f'v{v:02d}'/'events.npz') for a in names}
        f=data['Null'];assert not len(f['pixel'])
        K,E=T(f['K']),T(f['E'])
        ref=torch.where((mask&(1<<j))!=0)[0]
        xyz=G[ref]@E[:3,:3].T+E[:3,3]*1000
        u,h=((xyz@K.T)[:,:2]/xyz[:,2:3]).round().long().T
        assert ((u>=0)&(u<1600)&(h>=0)&(h<1200)).all()
        pix=h*1600+u;strict=(w['strict']&(1<<j))!=0
        for a,q in data.items():
            assert int(q['camera'][0])==v and np.array_equal(q['K'],f['K']) and np.array_equal(q['E'],f['E'])
            r=join_frame(n,v,a,paths[a],q,tag,buf,pix,ref,strict)
            if r is not None:logs[a].append(r)
        if (j+1)%7==0:print('ASSOC44C',n,j+1,round(time.monotonic()-start,1),flush=True)
    files=[]
    for a in names:
        t=logs[a];cloud=clouds[a]
        if t:
            raw={k:np.concatenate([p[k] for p in t]) for k in t[0]}
            ix=raw['i']
            hit=(np.linalg.norm(gt[ix]-raw.pop('hit'),axis=1)<=5.)
            sel=np.where(raw['repair5_added']&hit)[0]
            raw['euclid']=hit
            for k,x in zip(('sameTask','sameAction','twoVirtual'),against(cloud,gt[ix[sel]],raw['task'][sel],raw['act'][sel])):
                u=np.zeros(len(ix),bool);u[sel]=x;raw[k]=u
            assert m[a+'_5'][ix[raw['sameTask']]].all()
            b=raw['sameTask']&raw['strict']&(raw['z']==2)&(m['zone'][ix]==2)&(m['source_K'][ix]>5)&(m['virtual_K'][ix]>5)
            s=dict(events=len(ix),valid=int(b.sum()),points=len(np.unique(ix[b])),actions=len(np.unique(raw['act'][b])),tasks=len(np.unique(raw['task'][b])))
        else:
            raw=dict(i=np.empty(0,'i4'))
            s=dict(events=0,valid=0,points=0,actions=0,tasks=0)
        f=d/(a+'.npz');rk.pack(f,**raw);assert L.digest(raw)==L.digest(rk.arr(f));files.append(f)
        f=d/(a+'-virtual.npz');rk.pack(f,**cloud);files.append(f)
        rows.append(dict(scan=n,arm=a,virtual=len(cloud['act']),**s))
        print('JOIN44C',n,a,*s.values(),flush=True)
    rec.table(d/'summary.csv',rows)
    rec.seal(d,req,files+[d/'summary.csv',d/'request.json'],seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('SEALJOIN44C',n,rec.sha(d/'verified.json'),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='match1')
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,required=True)
    a=p.parse_args();R.setup()
    for n in a.scan:audit(n,a.tag);gc.collect();torch.cuda.empty_cache()
