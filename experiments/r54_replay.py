"""Secondary visibility check, after all predictions were sealed.
No labels depend on a candidate's own hit or the median ID of C. A missed
ray can have a valid source class. This does not replace preregistered tests.
"""
import sys,torch,gc
from pathlib import Path
import r52_ms_rays as Y
from r52_ms_rays import S,R,J,k,eng,E,M,V,sha,read,X,B,D,load
REV=sha(Path(__file__).resolve());ST=sys.argv[1];assert ST.isalnum()
OUT=J/'reports'/ST/('audit-'+REV[:12])
NEW=['Fine'];BASE=['C','U70'];ALL=BASE+NEW;NS=[55,63,65,69,83,97]
assert ST=='R54E' and read(J/'results'/ST/'six.json')['tags']==ALL
PAIRS=[(a,b) for a in NEW for b in BASE]+[(NEW[0],t) for t in NEW[1:]]
def labels(n,w):
    p=J/'results'/ST/f'scan{n}'
    z=load(R.match(p/'regions.npz',read(p/'sealed.json')['tables']['regions.npz']))
    r=k.T(z['reliable']).bool();v=k.T(z['weak']).bool()
    assert not (r&v).any()
    _,_,edge,_=D.source(w,n).reshape(4,3,504,672)
    return dict(reliable=r,weak=v,edge=edge==2)
def audit(n,src):
    hashes={};metrics={}
    for tag,(stage,a) in src.items():
        d=J/f'results/{stage}-score/six/{a}/views/scan{n}';R.verify(d)
        hashes[tag]={int(q['camera']):q for q in D.table(d/'hash.csv')}
        metrics[tag]={(int(q['camera']),q['part']):q for q in D.table(d/'metrics.csv')}
        assert len(hashes[tag])==25 and len(metrics[tag])==50
    return hashes,metrics

def parts(pts,zone,w,lab,chart):
    masks=[];hits=[];edges=[]
    for i,(K,ext,y) in enumerate(zip(zone.K,zone.E,zone.refs)):
        mat=k.T(w['K'][i],torch.float64)
        x=pts@ext[:3,:3].double().T+1000.*ext[:3,3].double()
        z=x[:,2]
        def pix(m,width,height):
            uv=(x@m.T)[:,:2]/z[:,None].clamp_min(.001)
            inside=(z>0)&(uv.amin(1)>=0)&(uv[:,0]<width-1)&(uv[:,1]<height-1)
            u,v=uv.round().long().T
            return inside,v.clamp(0,height-1),u.clamp(0,width-1)
        ok,r,c=pix(K.double(),1600,1200)
        full=y[r,c]
        inside,v,u=pix(mat,672,504)
        small=chart[i,v,u]
        visible=inside & ok & (full>0) & ((z-full).abs()<=5)
        valid=visible & (small>0)&((z-small).abs()<=5)
        hits.append(valid)
        masks.append(torch.stack([t[i,v,u]&valid for t in [lab['reliable'],lab['weak']]]))
        edges.append(lab['edge'][i,v,u]&valid)
    r,w=torch.stack(masks).any(0);a=torch.stack(hits).any(0);edge=torch.stack(edges).any(0)
    q=dict(whole=torch.ones_like(r),reliable=r&~w,weak=w&~r,both=r&w,other=a&~(r|w),no_match=~a)
    assert torch.stack(list(q.values())[1:]).int().sum(0).eq(1).all()
    return dict(**q,weak_edge=q['weak']&edge,weak_smooth=q['weak']&~edge,any_reliable=r,any_weak=w)
@torch.no_grad()
def scan(n,p,req,pack,src):
    if (p/'verified.json').is_file():R.verify(p,req);return
    R.put(p/'request.json',req)
    _,w,_=B.inputs(n);lab=labels(n,w)
    chart=k.T(X.profiles(n,w)[0],torch.float64);zone=X.zone.Zones(n)
    hashes,metrics=audit(n,src)
    models={a:M.fetched(b[n][1],b[n][0]['model']) for a,b in pack.items()}
    bank,_=E.A.E.bank(n);assert len(bank)==25
    counts=[];rows=[];seen=[]
    for v,kv,e,im,y,meta in bank:
        ix=(y>0).reshape(-1).nonzero().flatten()
        truth=y.flatten()[ix].double()
        c,d=D.rays(kv,e,ix)
        groups=parts(1000*c+d*truth[:,None],zone,w,lab,chart)
        counts.append(dict(scan=n,view=v,**{a:int(b.sum()) for a,b in groups.items()}))
        q={};view=eng.P.View('score',kv,e,1200,1600,'readout',-1)
        for t,m in models.items():
            rr=D.render(m,view);h={a:V.msha(rr[a]) for a in ['z','id','alpha','rgb']}
            assert all(h[a]==hashes[t][v][a] for a in h)
            seen.append(dict(scan=n,tag=t,view=v,**h));q[t]=D.states(rr,ix)-truth;del rr
        values=Y.reduce(n,v,'visible',groups,q,PAIRS)
        for a in values:
            if a['part']!='whole':continue
            x,y0=[metrics[t][v,'whole'] for t in [a['x'],a['y']]]
            assert a['n']==int(x['n'])==int(y0['n'])
            assert a['hit']==int(x['within5']) and a['base']==int(y0['within5']) and a['miss']==int(x['miss'])
            assert abs(a['dL200_sum']/a['n']-float(x['L200'])+float(y0['L200']))<1.e-6
        rows+=values
        if len(seen)%45==0:print('VISIBLE',n,len(seen),flush=True)
    assert len(seen)==25*len(ALL)
    R.table(p/'counts.csv',counts);R.table(p/'events.csv',rows);R.table(p/'hash.csv',seen)
    R.seal(p,req,B.allfiles(p));R.verify(p,req)
def summary(proofs):
    a=[];ct=[]
    for n,h in proofs.items():
        d=OUT/f'scan{n}';R.match(d/'verified.json',h);R.verify(d)
        for r in S.A.table(d/'events.csv'):
            z={k:(v if k in ['x','y','part','kind'] else float(v)) for k,v in r.items()}
            if z['n']==0:continue
            z.update(net5=100*(z['gain']-z['loss'])/z['n'],net1=100*(z['gain1']-z['loss1'])/z['n'],
                coverage=100*(z['new_cover']-z['new_miss'])/z['n'],L200=z['dL200_sum']/z['n'])
            a.append(z)
        ct+=S.A.table(d/'counts.csv')
    fields=['net5','net1','coverage','L200']
    by=S.summaries(a,['scan','part','x','y'],fields);mean=S.summaries(by,['part','x','y'],fields)
    for r in mean:
        eq=lambda z:all(r[k]==z[k] for k in ['x','y','part'])
        z=list(filter(eq,a));v=list(filter(eq,by))
        r.update(views=len(z),scenes=len(v),loss_scenes=sum(x['coverage']<0 for x in v),
                 gain1_scenes=sum(x['net1']>0 for x in v),gain5_scenes=sum(x['net5']>0 for x in v))
        for k in ['n','gain','loss','new_miss','new_cover','lost_early','lost_late','lost_miss']:r[k]=int(sum(x[k] for x in z))
        if r['part']=='whole':assert r['n']>0 and len(z)==150
    subset=mean
    dst=OUT/'summary';short=dst/'short'
    for t,names in [('core',['reliable','weak','both']),('border',['no_match','weak_edge','weak_smooth']),('all',['whole','any_reliable','any_weak'])]:
        S.compact(short,t,'x y part net5 net1 coverage L200 loss_scenes views'.split(),[r for r in subset if r['part'] in names])
    S.compact(short,'totals','x y part n gain loss new_cover new_miss'.split(),[r for r in subset if r['x']==NEW[0]])
    S.compact(short,'scenes','scan part net5 net1 coverage L200'.split(),[r for r in by if r['part'] in ('weak','reliable','whole') and r['y']=='U70'])
    S.record(dst,dict(version=REV,proofs=proofs,checks=len(ALL)*150,protocol='Post-hoc diagnostic only. Use the held reference point, verify axial visibility within 5 mm at rounded full resolution AND rounded source workpixel reference. Reliable-only and weak-only exclude mixed. No candidate renders in labels.'),
             dict(means=mean,scene=by,counts=ct))
def main():
    assert sys.argv[1:]==[ST] and __debug__
    eng.setup();torch.set_num_threads(2)
    pin,data,src=Y.Y.extract([(ST,{t:t for t in ALL})],'six')
    assert list(data)==ALL
    proofs={}
    for n in NS:
        req=dict(scan=n,pin=pin,source_checks=[sha(J/f'results/{t}-score/six/both.csv') for t in [ST]],version=REV,hashreader=Y.PROG,profiles=X.VERSION)
        p=OUT/f'scan{n}';scan(n,p,req,data,src);proofs[str(n)]=sha(p/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    summary(proofs)
if __name__=='__main__':main()
