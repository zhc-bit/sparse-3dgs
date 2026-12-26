"""R50C. Stage paths on sealed fields; no change to scoring meshes.
Trace source IDs in [view,row,col] order and distinguish visibility changes
from depth changes. Every table also reports losses, misses and tail damage.
"""
import sys,gc,time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np,torch
import r50_half as H,r49_rays as Y,r48_stage as S,r48_reduce as U,r48_mesh as Mesh
import r51_layers as L,r51_read as A,r48_depth as D
from r48_depth import eng,E,V,R,J,sha,read,load,M,k,Q,B,sets
VERSION=sha(Path(__file__).resolve())
SRC=J/'results/50C'
OUT=J/'results/50Paths-v2'
tags=['F0','F2','F4']
def paths():
    chains={a:['start','pivot',*([a+'post'] if a!='F0' else []),a+'end',a+'solve',a+'first',a+'median',a+'mesh'] for a in tags}
    ordered=list(dict.fromkeys(t for path in chains.values() for t in path))
    pairs=list(dict.fromkeys(p for path in chains.values() for p in zip(path,path[1:])))
    for a in tags:pairs.extend([(a+'solve',a+'median'),('start',a+'median'),(a+'end',a+'median')])
    pairs.extend([(p+s,'F4'+s) for s in ['end','solve','first','median','mesh'] for p in ['F0','F2']])
    pairs.extend([('F2post','F4post'),('F0median','F2median')])
    return ordered,pairs
def states(n,w,src,d,req):
    p=H.loc(n)
    R.match(p/'verified.json',req['lock']['request']['prefix']);R.verify(p)
    z={'start':w['center'],'pivot':load(p/'motion.npz')['z']}
    for a in tags:
        h=req['lock']['traces'][a]
        move=src/('move-'+h['path']);snap=src/('snapshot-'+h['path'])
        R.match(move/'verified.json',h['movement']);R.match(snap/'verified.json',h['measurement']);R.verify(move);R.verify(snap)
        if a!='F0':z[a+'post']=load(move/'action.npz')['z']
        z[a+'end']=load(move/'motion.npz')['z']
        z[a+'solve']=load(snap/'update.npz')['z']
    assert all(x.size==1016064 and np.isfinite(x).all() for x in z.values())
    groups=D.source(w,n).cpu().numpy();code=groups[0]
    stats=[];ref=z['start'].reshape(-1)
    for a in z:
        x=z[a].reshape(-1)
        for name,m in [('all',code>0),('no',code==1),('one',code==2),('two',code==3),('edge',groups[2]==2),('slope1',groups[1]==1)]:
            q=(x-ref)[m]*1000.
            stats.append(dict(scan=n,stage=a,part=name,n=len(q),raw=k.rawsha(z[a]),mean_abs=float(abs(q).mean()) if len(q) else None,
                signed=float(q.mean()) if len(q) else None,changed=int((abs(q)>.001).sum())))
    sample=np.arange(0,1016064,251)
    with R.produce(d/'source-sample.npz') as f:
        np.savez_compressed(f,sourceID=sample,labels=groups[:,sample],**{key:x.reshape(-1)[sample] for key,x in z.items()})
    R.table(d/'source.csv',stats)
    return {a:S.fixed(w,x) for a,x in z.items()}
def subset(label):
    parts=Y.custom(label)
    return {a:parts[a] for a in 'whole fg common gt_single gt_multi gt_outside gt_hidden gt_unknown support1 support2 edge repeat low_text jac1 jac4 stable_multi'.split()}
def unpack_ids(r,idx):return r['id'].flatten()[idx].int()
def audit_one(n,v,kv,ex,y,scene,e,fields,pre,color,labdir,extra,ordered,comparisons,d,pool):
    idx=(y>0).flatten().nonzero().flatten();truth=y.flatten()[idx].double()
    view=A.view_of(kv,ex)
    c,q=D.rays(kv,ex,idx)
    ray=Mesh.o.core.Tensor.from_numpy(torch.cat([c.expand_as(q),q],1).float().contiguous().cpu().numpy())
    cast={a:pool.submit(Mesh.cast,scene[a],ray) for a in tags}
    depth={};ids={};audit=[];cause=[];sample={};sl=slice(None,None,1024)
    fixed=load(labdir/f'labels{v}.npz')
    assert np.array_equal(fixed['valid'],np.packbits(k.arr(y>0)))
    labs=k.T(fixed['label'],torch.uint8)
    for tag,g in pre.items():
        with M.strict():r=eng.render(Q.uniform(g,color),view)
        depth[tag]=D.states(r,idx);ids[tag]=unpack_ids(r,idx)
    for a in tags:
        r,buf=L.recorded(fields[a],view)
        b=L.stream(e,idx,r,buf)
        nearest,best=L.nearest(e,b,truth)
        z=D.states(r,idx);first=b['trace'][:,3].double();first=first.masked_fill(first<=0,torch.inf)
        depth[a+'first']=first;depth[a+'median']=z
        ids[a+'median']=b['exact'].int()
        if a=='F0':
            ii=ids[a+'median'].long();lab=torch.cat([labs,extra[:,ii.clamp_min(0)]*(ii>=0).byte()[None]])
        hit,tri,uv=cast[a].result()
        zm=torch.as_tensor(hit.numpy(),device='cuda').double()*1000.
        depth[a+'mesh']=zm
        sample['triangle_'+a]=tri.numpy()[sl]
        sample['bary_'+a]=uv.numpy()[sl]
        # First active id, ignoring zero-alpha potential candidates.
        sel=torch.arange(0,len(idx),1024,device='cuda')
        ptr=b['ptr'];counts=ptr.diff()[sel]
        start=torch.nn.functional.pad(counts.cumsum(0),(1,0));rr=torch.arange(len(sel),device='cuda').repeat_interleave(counts.long())
        ix=ptr[sel[rr]].long()+torch.arange(len(rr),device='cuda')-start[rr]
        ix=ix[b['table'][ix,2]>0]
        pos=torch.searchsorted(ix,ptr[sel].long())
        firstid=torch.full_like(sel,-1)
        if len(ix):
            match=torch.cat([ix,ix.new_tensor([len(b['uid'])])])[pos]
            valid=match<ptr[sel+1]
            firstid[valid]=b['uid'][match[valid]].long()
        sample['firstID_'+a]=k.arr(firstid)
        sample['ordinal_'+a]=k.arr(b['median'][sl,1]);sample['truthNearest_'+a]=k.arr(best[sl])
        kind=A.classify(b,nearest,truth,z,zm,5)
        codes=torch.tensor([0,0,2,1,1,3,4,5],device='cuda')[kind.long()]
        names=['geometry','layer','miss','extraction','right','unknown']
        bins=(torch.arange(6,device='cuda')[:,None]==codes[None,:])
        masks=subset(lab);m=torch.stack(list(masks.values())).double()
        ct=(m@bins.double().T).round().long().cpu().tolist()
        cost=(m@(bins*(z-truth).abs().clamp_max(200)).T).cpu().tolist()
        for part,nums,loss in zip(masks,ct,cost):
            cause.append(dict(scan=n,camera=v,tag=a,part=part,n=sum(nums),**dict(zip(names,nums)),**{'cost_'+t:f for t,f in zip(names,loss)}))
        audit.append(dict(scan=n,camera=v,tag=a,n=len(idx),layers=len(b['uid']),order_mismatch=int(b['disagree'].sum()),mass=float(b['err'].max()),
                         **{t:V.msha(r[t]) for t in ('z','id','rgb','alpha')}))
        del b,r,buf
    with patch.object(D,'groups',subset):
        rows,tr=D.reduce(n,v,truth,lab,depth,'stage',ordered,comparisons)
    sample.update({'id_'+a:k.arr(x[sl]) for a,x in ids.items()})
    sample.update({'z_'+a:k.arr(x[sl]) for a,x in depth.items()})
    with R.produce(d/f'rays{v}.npz') as f:
        np.savez_compressed(f,idx=k.arr(idx[sl]),truth=k.arr(truth[sl]),label=k.arr(lab[:,sl]),**sample)
    changes=[]
    for p,t in comparisons:
        if p not in ids or t not in ids:continue
        x,z=ids[p],ids[t];ok=(x>=0)&(z>=0);same=(x==z)&ok;lost=(x>=0)&(z<0)
        changes.append(dict(scan=n,camera=v,parent=p,tag=t,n=len(idx),same=int(same.sum()),switched=int((ok&~same).sum()),lost=int(lost.sum()),hashA=V.msha(x),hashB=V.msha(z)))
    return rows,tr,cause,audit,changes
def scan(n,group,pack,pin,e):
    src=SRC/f'scan{n}';labdir=D.OUT/f'field/scan{n}'
    lock=read(src/'sealed.json',read(SRC/(group+'-sealed.json'))[str(n)])
    d=OUT/f'scan{n}'
    req=dict(scan=n,group=group,program=VERSION,pin=pin,lock=lock,fixed=sha(labdir/'verified.json'),decoder=A.SELF,layers=L.VERSION,
             reference='F0 source ID, full packed labels from 000 for edges and GT',stages='nominal extinction before fitted first contribution, fitted median and exact fixed mesh',
             source_id='i*504*672+v*672+u, unchanged order; all source depths live in the pinned snapshots, store one per 251, every 1024th held ray with IDs')
    if (d/'verified.json').exists():R.verify(d,req);return
    start=time.monotonic();R.put(d/'request.json',req)
    _,w,_=B.inputs(n);extra=Y.features(n,group);R.verify(labdir)
    pre=states(n,w,src,d,req);color=k.T(w['rgb']).reshape(-1,3)/255.
    fields={a:M.fetched(pack[a][n][1],pack[a][n][0]['model']) for a in tags}
    scene={a:Mesh.build(src/a,w) for a in tags}
    for a in tags:
        for t in ['xyz','quat','scale','reference']:
            assert torch.equal(pre[a+'solve'][t],fields[a].geo[t]),(a,t)
    bank,_=E.A.E.bank(n);assert len(bank)==25
    ordered,pairs=paths()
    tables=['depth','transition','cause','hash','identity'];result=[[] for t in tables]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for it,(v,kv,ex,im,y,s) in enumerate(bank):
            z=audit_one(n,v,kv,ex,y,scene,e,fields,pre,color,labdir,extra,ordered,pairs,d,pool)
            for t,rows in zip(result,z):t.extend(rows)
            if not it or (it+1)%5==0:print('PATH',n,v,it+1,round(time.monotonic()-start,1),flush=True)
    for name,x in zip(tables,result):R.table(d/(name+'.csv'),x)
    R.seal(d,req,B.allfiles(d),elapsed=time.monotonic()-start);R.verify(d)
def reduce(group):
    rows=defaultdict(list);pins={}
    for n in sets[group]:
        d=OUT/f'scan{n}';R.verify(d);pins[str(n)]=sha(d/'verified.json')
        for key in ['depth','transition','cause','identity']:rows[key].extend(D.table(d/(key+'.csv')))
        prior=J/f'reports/50C-rays/{group}/scan{n}'
        if (prior/'verified.json').is_file():
            ref={(a['camera'],a['tag']):a for a in D.table(prior/'hash.csv')}
            for a in D.table(d/'hash.csv'):
                assert all(a[t]==ref[a['camera'],a['tag']][t] for t in ('z','id','rgb','alpha'))
    root=J/f'reports/50Paths-{group}'
    for key,x in rows.items():
        if key=='depth':cols=['tag','part'];s='cover hit1 hit5 early late miss bad20'.split();y=U.score(x,['scan',*cols],s,['L5','L20','L200'],s)
        else:
            cols=['parent','tag'] if key=='identity' else ['tag','part']+(['parent'] if key=='transition' else [])
            s=[t for t in x[0] if t not in cols+['scan','camera','n','kind','hashA','hashB']]
            y=U.score(x,['scan',*cols],s,(),[t for t in s if not t.startswith('cost_')],scale=1 if key=='cause' else 100)
        a=U.across(y,cols);R.table(root/(key+'.csv'),y);R.table(root/(key+'-mean.csv'),a)
        for b in a:
            if b.get('part')!='whole':continue
            if key=='cause':print('SPLIT',group,b['tag'],*[round(b[t],7) for t in s],flush=True)
            if key=='depth':print('LEVEL',group,b['tag'],*[round(b[t],6) for t in ('hit5','miss','L200')],flush=True)
            if key=='transition' and b['parent'].startswith('F0') and b['tag'].startswith('F4'):
                print('PATHDELTA',group,b['parent'],b['tag'],*[round(b[t],7) for t in ('fix','loss','net')],b['count_net'],flush=True)
    R.seal(root,dict(program=VERSION,scans=pins),sorted(root.glob('*.csv')));R.verify(root);print('COMPLETE',group,sha(root/'verified.json'),flush=True)
@torch.no_grad()
def main(group):
    torch.set_num_threads(2);eng.setup();e=L.engine()
    pin,pack=E.records(SRC,group,tags)
    for n in sets[group]:scan(n,group,pack,pin,e);gc.collect();torch.cuda.empty_cache()
    reduce(group)
if __name__=='__main__':main(sys.argv[1])
