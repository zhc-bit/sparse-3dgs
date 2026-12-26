"""Verify the frozen primary/factor/sight receipts and recompute per-camera historical contrasts."""
from pathlib import Path
from statistics import mean
import os,hashlib,json,csv,sys,io,zlib,base64,lzma
from collections import Counter
from experiments import r43_record as R
J=R.checked(Path(os.environ['J']));P=R.base(46)/'results/46VEX-six/p1'
S=['meadow','office','terrace','delivery_area','courtyard','kicker']
C=P/'factor22121836/d1';D=P/'sight22121836/a1';A=P/'paired2'
L='363e3ba7c7cc81addca841d924b5ef4fe3f67e0fb6a5114480b1f59854ac7d47'
V='5b16c2a7687079aacd30e5ead0e54a34097a22ef75389042017c133384731ba2'
PACK='8dfaaa16a662efab01d75ffac5996baa00ef4b99b7be3a77669c758b04935864'
dest=J/'reports/47C'
def rows(p):
    with p.open() as h:return list(csv.DictReader(h))
def verified(d,pin=None):
    if pin:R.match(d/'verified.json',pin)
    return R.verify(d)['request']
def main():
    dest.mkdir(parents=True,exist_ok=True)
    old=base64.b64decode((P/'protocol22121836/closing22121836.b64').read_bytes())
    raw=lzma.decompress(old)
    assert hashlib.sha256(raw).hexdigest()==PACK
    print('BUNDLE',len(json.loads(raw)),len(raw),PACK)
    f=verified(C/'lock',L);s=verified(D/'lock',V)
    assert set(f['pins'])==set(s['pins'])==set(S)
    for path,h in f['code'].items():R.match(P/'protocol22121836'/path,h)
    out=[];q=[];tables=[];pins={};extra=[];gains=[]
    for n in S:
        fr=verified(C/n/'frozen',f['pins'][n]);sr=verified(D/n/'frozen',s['pins'][n])
        u=C/n/'measure';v=D/n/'measure'
        h=verified(u);g=verified(v)
        assert h['lock']==L and g['lock']==V and h['scene']==g['scene']==n
        assert h['primary']==g['ref']
        main=verified(A/n/'eval1',h['primary']);assert main['lock']==f['primary']
        pins[n]=dict(factor=R.sha(u/'verified.json'),sight=R.sha(v/'verified.json'),primary=h['primary'])
        t=rows(u/'camera.csv');y=rows(v/'support.csv');dom=rows(u/'domain.csv');ed=rows(u/'edges.csv')
        keys={(r['index'],r['arm']):r for r in t};assert len(keys)==len(t)
        arms=['Priorr','Scale','C0','C1','M0','K5r']
        assert len(t)==8*(len(y)//6+3) and set(r['arm'] for r in t)==set(f['extra'])
        for row in ed:
            x,a,b=row['index'],row['arm'],row['ref']
            if (x,a) in keys and (x,b) in keys:
                assert int(row['gain'])-int(row['loss'])==int(keys[x,a]['hit5'])-int(keys[x,b]['hit5'])
            gains.append(dict(scene=n,**row))
        for (j,arm),r in keys.items():
            if r['kind']=='source':continue
            dz=[z for z in dom if z['index']==j and z['arm']==arm]
            assert len(dz)==7
            for k in ('n','valid','hit5','hit2','hit10'):assert int(r[k])==sum(int(z[k]) for z in dz)
        for scope in ['near','held']:
            sub=[z for z in t if z['kind']=='near' or (scope=='held' and z['kind']=='far')]
            vals={}
            for arm in arms:
                part=[z for z in sub if z['arm']==arm]
                assert len(part)>0
                vals[arm]=100*mean(int(z['hit5'])/int(z['n']) for z in part)
                extra.append(dict(scene=n,scope=scope,arm=arm,cameras=len(part),hit5=vals[arm],
                    hit2=100*mean(int(z['hit2'])/int(z['n']) for z in part),
                    hit10=100*mean(int(z['hit10'])/int(z['n']) for z in part),
                    coverage=100*mean(int(z['valid'])/int(z['n']) for z in part),psnr=mean(float(z['psnr']) for z in part)))
            out.append(dict(scene=n,scope=scope,**vals))
        for z in y:
            assert int(z['picked'])==int(z['leaks'])+int(z['outside'])
            assert int(z['supported'])==sum(int(z[k]) for k in ['multi','solo','singleBlocked','singleUnknown'])
        q+=y;tables+=t
    assert len(q)==954 and len(tables)==1416 and sum(z['kind']=='near' for z in q)==222
    means=[]
    for sc in ('near','held'):
        x=[r for r in out if r['scope']==sc];m=[mean(r[a] for r in x) for a in arms]
        print(sc,' '.join(f'{u:.7f}' for u in m))
        means.append(dict(scope=sc,**dict(zip(arms,m))))
    assert max(abs(means[0][a]-v) for a,v in zip(arms,[18.839961,33.025411,43.981451,44.014526,44.278149,44.287874]))<.000002
    agg=[]
    for sc in ['held','near','nonblack']:
        for method in sorted(set(z['method'] for z in q)):
            sel=[r for r in q if r['method']==method and (sc=='held' or sc=='near' and r['kind']=='near' or sc=='nonblack' and r['black']=='0')]
            t={k:sum(int(z[k]) for z in sel) for k in ['picked','outside','leaks','supported','out']}
            agg.append(dict(scope=sc,method=method,cameras=len(sel),recall=100*t['outside']/t['out'],**t))
            if method in ('Out','AllOut','Finite'):print('MASK',sc,method,len(sel),*t.values())
    def pick(method):return next(r for r in agg if r['scope']=='held' and r['method']==method)
    assert pick('Out')['outside']==13986720 and pick('Out')['leaks']==0 and pick('Out')['out']==23394753 and pick('Finite')['supported']==7931
    files=[]
    for k,tab in [('camera',tables),('support',q),('edges',gains),('scene',out),('mean',means),('full',extra),('recall',agg)]:
        p=dest/(k+'.csv');R.table(p,tab);files.append(p)
    R.seal(dest,dict(factor=L,sight=V,archive=PACK,receipts=pins,source=R.sha(Path(__file__))),files)
    R.verify(dest);print('HISTORY_OK',R.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':main()
