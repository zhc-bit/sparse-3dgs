"""46J. Fixed-camera audit of H->compact and J->dense controls.
Never mix aggregate timing across branches, trials or geometry locks.
"""
from . import r46_packpairfix as F,r46_onceviews as V0,r46_directread as Q
from .r46_packpairfix import J,P,H,sh,rec,torch,np,Path,gc,argparse,mean,csv
from .r46_onceviews import G,V,R,Zones,io,SIX,table
ARMS=('H','Repacked','J','Redense')
def inputs(n,t,g,a,s):
    C=H if a=='H' else P
    d=P.root(t,'refit')/a/('card'+g);rec.match(d/'verified.json',s)
    q=rec.verify(d)['request'];assert q['device']==g and q['arm']==a and q['tag']==t
    for k,h in q['code'].items():rec.match(Path(__file__).parent/k,h)
    src=q['source'];obj=C.locked(F.ORIGINAL if a=='H' else t,src)[str(n)]['Native']
    ready=F.place(n,t,a);pin=q['pins'][str(n)];rec.match(ready/'verified.json',pin)
    b=rec.verify(ready);p=b['request']
    assert p['base']==obj and p['source']==src and p['arm']==a
    if a=='H':
        old=sh.tensors(sh.read(C.artifact(n,'Native',obj,'field.npz')))
        compact=J.fetched(ready,b['files']['field.json'])
    else:
        file=C.artifact(n,'Native',obj,'field.json')
        compact=J.fetched(file.parent,obj['files']['field.json']['sha'])
        old=sh.tensors(sh.read(ready/'SH3.npz',compact.geo))
    assert compact.manifest['geometry']==obj['geometry'] and sh.degree(old)==3
    assert all(torch.equal(old[k],compact.geo[k]) for k in sh.GEOMETRY)
    return old,compact,obj,src,pin
@torch.no_grad()
def score(n,t,g,h,j):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    hd,hc,base,hs,ph=inputs(n,t,g,'H',h)
    jd,jc,trial,js,pj=inputs(n,t,g,'J',j)
    assert trial['source']==base['source'] and trial['gpu']==base['gpu']==g
    assert trial['hw']==base['hw']
    prev=H.root(F.ORIGINAL,'read')/f'scan{n}'
    prior=rec.verify(prev)['request'];assert prior['source']==hs and prior['model']==base
    evidence={int(x['camera']):x for x in table(prev/'hash.csv') if x['arm']=='Once'}
    book=V.target(SIX);assert V.ready(SIX)==io.read(book/'eligibility.json')
    bank,_,_,sig=V.bank34(n,SIX,book);assert sig==prior['truth'] and len(evidence)==len(bank)==25
    zones=Zones(n);assert zones.hashes==prior['proof']
    dest=P.root(t,'read')/f'scan{n}'
    req=dict(scan=n,tag=t,device=g,reference=base,model=trial,raw=hs,direct=js,paired=[h,j],fit=[ph,pj],
             masks=zones.hashes,truth=sig,earlier=rec.sha(prev/'verified.json'),
             **G.protocol(__file__,F.__file__,P.__file__,H.__file__,J.__file__,Q.__file__,V.__file__))
    if (dest/'verified.json').exists():rec.verify(dest,req);return
    rec.put(dest/'request.json',req);pairs=[];image=[];proof=[];sc=[]
    for v,k,e,im,y,sets in bank:
        selected=sets['fg'][0]&(y>0);labels=zones.camera(k,e,y.double(),selected)
        parts=V.add_domain(sets,labels,selected)
        view=R.P.View('score',k,e,1200,1600,'readout',-1)
        c=Q.center(view)
        renders=dict(H=R.render(hd,view),Redense=R.render(jd,view))
        with J.strict():
            renders['Repacked']=R.render(Q.uniform(hc.geo,hc.run(c)),view)
            renders['J']=R.render(Q.uniform(jc.geo,jc.run(c)),view)
        these={}
        for arm in ARMS:
            r=renders[arm];digest={k:V.msha(r[k]) for k in ('id','z','rgb','alpha')}
            if arm=='H':assert all(evidence[v][k]==z for k,z in digest.items())
            proof.append(dict(scan=n,camera=v,arm=arm,**digest))
            rows=V.measure(n,arm,v,0.,r['rgb'],r['z'],r['alpha'],im,y,parts);assert len(rows)==3
            for row in rows:row['hit5']=row['within5']/row['n'];row['miss_rate']=row['miss']/row['n']
            these[arm]={r['part']:r for r in rows};image+=rows
        for name,base0,new in [('FixedH','H','Repacked'),('FixedJ','Redense','J'),('Rebuild','H','J')]:
            lhs,rhs=renders[base0],renders[new]
            if name!='Rebuild':assert all(torch.equal(lhs[k],rhs[k]) for k in ('z','id','alpha'))
            u=lambda x:(x.clamp(0.,1.)*255.).round().byte()
            a,b=lhs['rgb'],rhs['rgb'];y0=(a-b).abs()
            z=dict(scan=n,camera=v,pair=name,rgb=float(y0.max()),mean=float(y0.double().mean()),
                   byte_change=int((u(a)!=u(b)).sum()),samples=a.numel(),z=int((lhs['z']!=rhs['z']).sum()),
                   ids=int((lhs['id']!=rhs['id']).sum()),alpha=int((lhs['alpha']!=rhs['alpha']).sum()))
            for part in ('fg','whole','common'):
                x0,x1=these[base0][part],these[new][part]
                assert all(x0[k]==x1[k] for k in ('n','pixels','windows'))
                if name!='Rebuild':assert all(x0[k]==x1[k] for k in ('L5','L200','within5','miss'))
                for key in ('psnr','ssim','L200'):z[part+'_'+key]=x1[key]-x0[key]
            pairs.append(z)
        del renders,these
    assert len(image)==300 and len(proof)==100 and len(pairs)==75
    for arm in ARMS:
        q=dict(scan=n,arm=arm)
        for side in ('fg','whole','common'):
            sel=[r for r in image if r['arm']==arm and r['part']==side]
            assert len(sel)==25
            for key in ('L5','L200','hit5','miss_rate','psnr','ssim'):q[side+'_'+key]=mean(r[key] for r in sel)
        sc.append(q)
    dc=[]
    for state in ('FixedH','FixedJ','Rebuild'):
        rows=[x for x in pairs if x['pair']==state];assert len(rows)==25
        q=dict(scan=n,pair=state)
        for k in rows[0]:
            if k in ('scan','camera','pair'):continue
            q[k]=(sum if k in ('z','ids','byte_change','alpha','samples') else max)(abs(x[k]) for x in rows)
        dc.append(q)
    files=[dest/'request.json']
    for k,data in [('metrics',image),('hash',proof),('pairs',pairs),('summary',sc),('errors',dc)]:
        f=dest/(k+'.csv');rec.table(f,data);files.append(f)
    rec.seal(dest,req,files,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated());rec.verify(dest,req)
    print('DIRECT_SCORE',n,dc[0]['rgb'],dc[1]['rgb'],sc[2]['whole_psnr'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--card',choices=P.W.PART,required=True)
    for name in ('tag','h','j'):p.add_argument('--'+name,required=True)
    a=p.parse_args();assert __debug__;R.setup()
    for n in P.W.PART[a.card]:score(n,a.tag,a.card,a.h,a.j);gc.collect();torch.cuda.empty_cache()
