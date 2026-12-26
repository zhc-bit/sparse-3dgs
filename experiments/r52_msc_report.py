"""Four fixed camera sets. A conditional decomposition of the U70
vs C contrast. Re-read all candidate z, ID, alpha and RGB checks.
"""
import torch,gc,sys
from pathlib import Path
from statistics import mean
import r52_ms_visibility as V0
from r52_ms_rays import S,R,J,k,eng,E,M,V,sha,read,X,B,D,load
import r52_ms_rays as Y
H=sha(Path(__file__).resolve());DEST=J/'reports/MSC'/H[:12]
OLD={'C':'C11','U70':'U11'}
MIDDLE=['C00','U00','C01','U01','C10','U10']
BASE={'0'+a:'N'+a for a in ['00','01','10','11']}
ARMS=[*MIDDLE,'C11','U11',*BASE.values()]
TS=['00','01','10','11']
CONTRASTS={
 'G00':{'00':1},'G01':{'01':1},'G10':{'10':1},'G11':{'11':1},
 'S_at_T':{'11':1,'10':-1},'S_no_T':{'01':1,'00':-1},
 'T_at_S':{'11':1,'01':-1},'T_no_S':{'10':1,'00':-1},
 'cross':{'11':1,'10':-1,'01':-1,'00':1},'terminal':{'11':1,'00':-1}}
def stats():
    h={};raw={}
    for stage,tags in [('MSC',{t:t for t in MIDDLE}),('MSA',OLD),('48B',BASE)]:
        a,h[stage]=S.qcheck(stage)
        raw.update({(n,t):a[n,o] for n in S.DEV for o,t in tags.items()})
    assert len(raw)==48
    rows=[dict(scan=n,tag=t,**raw[n,t]) for n in S.DEV for t in ARMS]
    keys=list(rows[0])[2:]
    avg=S.summaries(rows,['tag'],keys)
    item=[];cmp=[]
    for t in TS:
        for a,b in [('U','C'),('C','N'),('U','N')]:
            cmp.append(S.A.comp(S.DEV,raw,b+t,a+t))
    for x in 'CUN':
        for a,b in [('11','10'),('11','01'),('01','00'),('10','00')]:
            cmp.append(S.A.comp(S.DEV,raw,x+b,x+a))
    for key in keys:
        plus=key in ['F1','F5'] or key.endswith(('_psnr','_ssim','_hit5'))
        m=(1 if plus else -1)*(100 if key.endswith(('_hit5','_miss_rate')) else 1)
        for tag,coefs in CONTRASTS.items():
            y=[sum(c*m*(raw[n,'U'+t][key]-raw[n,'C'+t][key]) for t,c in coefs.items()) for n in S.DEV]
            v=dict(key=key,effect=tag,**S.A.stats(y),**{'s'+str(n):z for n,z in zip(S.DEV,y)})
            item.append(v)
            if key=='keep':print('MSC_EFFECT',tag,*[round(a,7) for a in [v['mean'],*y,v['loo_low'],v['sign_p']]],flush=True)
    p=DEST/'score';short=p/'short'
    S.compact(short,'means','tag keep d2s_keep s2d_keep F1 whole_L200 whole_hit5 whole_psnr fg_psnr'.split(),avg)
    S.compact(short,'grid',['scan']+ARMS[:8],[dict(scan=n,**{t:raw[n,t]['keep'] for t in ARMS[:8]}) for n in S.DEV],8)
    S.compact(short,'cd','effect mean wins worst loo_low loo_high ci_low ci_high sign_p'.split(),[r for r in item if r['key']=='keep'],7)
    S.compact(short,'metrics','key effect mean wins worst loo_low loo_high'.split(),[r for r in item if r['effect'].startswith('G') and r['key'] in ('F1','whole_L200','whole_hit5','fg_psnr','whole_psnr')])
    for n in S.DEV:
        q=J/f'results/MSC/scan{n}'
        v=read(q/'sealed.json',read(J/'results/MSC/dev-sealed.json')[str(n)])
        assert len(v['proofs'])==12
        for t,name in OLD.items():R.match(J/f'results/MSA/scan{n}/{t}/verified.json',v['existing'][name])
    S.record(p,dict(version=H,inputs=h,scores='G = C-U for lower is better, U-C otherwise. L200 reported in mm, hit and miss in pp. N is the historical no-motion cell in 48B.'),
        dict(records=rows,average=avg,comparisons=cmp,contrasts=item))
def add(n,v,parts,h):
    panels=['whole','reliable','weak','both','weak_edge','weak_smooth','no_match']
    mat=torch.stack([parts[p].double() for p in panels])
    nn=mat.sum(1).long().tolist();rows=[]
    for cut in (1,5):
        vals={t:y.abs()<=cut for t,y in h.items()}
        rec={}
        for t in TS:
            a,b=vals['C'+t],vals['U'+t]
            rec['pos'+t]=(~a)&b;rec['neg'+t]=a&(~b)
            rec['base'+t]=a;rec['new'+t]=b
        p,q=rec['pos00'],rec['neg00'];g,l=rec['pos11'],rec['neg11']
        rec.update(stay_plus=p&g,stay_minus=q&l,flip_plus=q&g,flip_minus=p&l,late_plus=~(p|q)&g,late_minus=~(p|q)&l,
            cancel_plus=p&~(g|l),cancel_minus=q&~(g|l))
        for t in ['00','11']:
            for a in ['U','C']:
                z=vals['N'+t];u=vals[a+t]
                rec[a+'gain'+t]=~z&u;rec[a+'loss'+t]=z&~u
        counts=(mat@torch.stack([v.double() for v in rec.values()]).T).round().long().tolist()
        for name,K,x in zip(panels,nn,counts):
            r=dict(scan=n,view=v,part=name,cut=cut,n=K,**dict(zip(rec,x)))
            for t in TS:assert r['pos'+t]-r['neg'+t]==r['new'+t]-r['base'+t]
            for sign,d in [('plus','pos'),('minus','neg')]:
                assert sum(r[a+'_'+sign] for a in ['stay','flip','late'])==r[d+'11']
            rows.append(r)
    return rows
@torch.no_grad()
def scan(n,p,req,pack,src):
    if (p/'verified.json').exists():R.verify(p,req);return
    R.put(p/'request.json',req)
    _,w,_=B.inputs(n);lab=Y.labels(n,w)
    chart=k.T(X.profiles(n,w)[0],torch.float64);zone=X.geo.Zones(n)
    hashes,metrics=Y.audit(n,src);models={a:M.fetched(b[n][1],b[n][0]['model']) for a,b in pack.items()}
    bank,_=E.A.E.bank(n);assert len(bank)==25
    rows=[];seen=[]
    for v,kv,e,im,y,meta in bank:
        ix=(y>0).reshape(-1).nonzero().flatten()
        truth=y.flatten()[ix].double()
        c,d=D.rays(kv,e,ix)
        groups=V0.parts(1000*c+d*truth[:,None],zone,w,lab,chart)
        h={};view=eng.P.View('score',kv,e,1200,1600,'readout',-1)
        for t,m in models.items():
            rr=D.render(m,view);s={a:V.msha(rr[a]) for a in ['z','id','alpha','rgb']}
            assert all(s[a]==hashes[t][v][a] for a in s)
            seen.append(dict(scan=n,tag=t,view=v,**s));h[t]=D.states(rr,ix)-truth;del rr
            z=metrics[t][v,'whole'];g=h[t].abs()
            assert int((g<=5.).sum())==int(z['within5']) and abs(float(g.clamp_max(200.).mean())-float(z['L200']))<1.e-6
        rows.extend(add(n,v,groups,h))
        if len(seen)%60==0:print('MSC_RAY',n,len(seen),flush=True)
    assert len(seen)==300 and len(rows)==350
    R.table(p/'events.csv',rows);R.table(p/'hash.csv',seen)
    R.seal(p,req,B.allfiles(p));R.verify(p,req)
def report(proofs):
    rows=[]
    for n,h in proofs.items():
        d=DEST/f'scan{n}';R.match(d/'verified.json',h);R.verify(d)
        for x in S.A.table(d/'events.csv'):
            a={k:v if k=='part' else int(v) for k,v in x.items()}
            if a['n']>0:rows.append(a)
    keys=list(rows[0])[5:]
    for a in rows:
        for k in keys:a[k+'_pp']=100*a[k]/a['n']
        for t in TS:a['G'+t]=a['pos'+t+'_pp']-a['neg'+t+'_pp']
        for v in ['stay','flip','late','cancel']:a[v]=a[v+'_plus_pp']-a[v+'_minus_pp']
        assert abs(a['G11']-a['stay']-a['late']-a['flip'])<1.e-9
        assert abs(a['G00']-a['stay']+a['flip']-a['cancel'])<1.e-9
    fields=list(rows[0])[5+len(keys):];by=S.summaries(rows,['scan','part','cut'],fields)
    avg=S.summaries(by,['part','cut'],fields)
    for r in avg:
        q=[v for v in rows if v['part']==r['part'] and v['cut']==r['cut']]
        r.update(views=len(q),n=sum(v['n'] for v in q),**{f'count_{k}':sum(v[k] for v in q) for k in keys})
        if r['part']=='whole':
            assert r['n']==131061430 and r['views']==100
            if r['cut']==5:
                tests=read(DEST/'score/values.json')['contrasts']
                for t in TS:
                    g,=[a for a in tests if a['key']=='whole_hit5' and a['effect']=='G'+t]
                    assert abs(r['G'+t]-g['mean'])<1.e-8
    target=DEST/'summary';tiny=target/'short'
    S.compact(tiny,'events','part cut G00 G01 G10 G11 stay late flip cancel'.split(),avg)
    S.compact(tiny,'direct','part cut pos00_pp neg00_pp pos11_pp neg11_pp Cgain11_pp Closs11_pp Ugain11_pp Uloss11_pp'.split(),avg)
    S.record(target,dict(version=H,proofs=proofs,analyses=sha(DEST/'score/verified.json'),checks=1200,
      note='Original 48B Nxx is a historical no-motion reference only. stay,late,flip are disjoint signed shares of the terminal contrast. Equal cameras, then equal scenes.'),dict(averages=avg,scenes=by))
def main():
    assert sys.argv[1:]==['all'] and __debug__
    eng.setup();torch.set_num_threads(2)
    stats()
    pin,data,src=Y.Y.extract([('MSC',{t:t for t in MIDDLE}),('MSA',OLD),('48B',BASE)],'dev')
    assert list(data)==ARMS
    proofs={}
    for n in S.DEV:
        req=dict(scan=n,pin=pin,version=H,grouping=V0.REV,reader=Y.PROG)
        p=DEST/f'scan{n}';scan(n,p,req,data,src);proofs[str(n)]=sha(p/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    report(proofs)
if __name__=='__main__':main()
