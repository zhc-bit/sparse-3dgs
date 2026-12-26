"""Post-freeze reporting supplement. No models run or rewritten.
Publish precision-controlled CSV extracts and a verifiable private archive
of the tabular evidence, manifests, receipts and log digests under VRLab.
No images, weights, secrets, terminal transcripts or external transfers.
"""
import sys,os,csv,io,zipfile,json
from pathlib import Path
from collections import defaultdict
from statistics import mean
from experiments import r43_record as R
from experiments.r43_record import sha,read
J=R.checked(Path(os.environ['J']))
P=J/'reports/52'
D=J/'results/52'
G='cb41d38c04a0b1e3d4409604792f775a9003a83c40ba07b2d8879da1711c7dc8'
V=sha(Path(__file__).resolve())
DST=J/'reports'/('52-final-'+V[:12])
def put(key,rows):
    p=DST/(key+'.csv');R.table(p,rows)
    print('EXTRACT52',key,len(rows),sha(p),flush=True)
def resolve():
    assert read(D/'build/closed.json')['gate']==G
    for x in ['geometry','views','external','analysis/dtu','analysis/eth','analysis/timing']:
        assert R.verify(P/x)['request']['gate']==G
    geom=read(P/'geometry/all.json');views=read(P/'views/all.json')
    assert len(geom)==247 and len(views)==231
    with (P/'views/camera.csv').open() as f:raw=list(csv.DictReader(f))
    assert len(raw)==11550
    by=defaultdict(list)
    for v in raw:by[v['arm'],int(v['scan']),v['part']].append(v)
    extra=[];source=[];full=[];pairs=[]
    for v in geom:
        n,t=v['scan'],v['tag']
        r=dict(n=n,tag=t)
        for k in ['keep','d2s_keep','s2d_keep','F1','F5','cap20','mean','d2s_bad','s2d_bad']:
            r[k]=v[k]
        r['time_geometry']=v['offline_wall']
        if t in ['D0','D3','D7'] or set(t)<=set('01') and len(t)==3:
            source.append(dict(scan=n,tag=t,provenance=v['provenance'],**{k:f"{v[k]:.7f}" for k in ['keep','F1','cap20']}))
        if (t,n,'whole') in by:
            z,=[q for q in views if q['scan']==n and q['tag']==t]
            r['time_views']=z['wall_s']
            for part in ('whole','fg'):
                a=by[t,n,part];assert len(a)==25 and len({item['camera'] for item in a})==25
                for k in ('psnr','ssim','L5','L20','L200','hit5','miss_rate'):
                    name=part+'_'+k
                    r[name]=mean(float(q[k]) for q in a)
                    if name in z:assert abs(r[name]-z[name])<1.e-10
        if t=='K5':
            extra.append(dict(n=n,**{k:f"{r[k]:.6f}" for k in 'mean d2s_bad s2d_bad whole_L20 whole_L200 whole_hit5 whole_miss_rate fg_L20 fg_hit5'.split()}))
        full.append(r)
    assert len(source)==165 and len(extra)==15 and sum(t['provenance']=='fresh' for t in geom)==143
    put('geom-factor',source);put('tails',extra);put('all-endpoints',full)
    summary=[]
    for t in sorted(set(r['tag'] for r in full)):
        rows=[r for r in full if r['tag']==t]
        assert len(rows) in (2,6,15) and all(set(r)==set(rows[0]) for r in rows)
        summary.append(dict(tag=t,N=len(rows),**{k:mean(r[k] for r in rows) for k in rows[0] if k not in ('tag','n')}))
    put('means',summary)
    for r in summary:
        if r['tag'] in ['K5','K5Center','MAtCha','DPGS','MAtChaDA3','DP46Q']:
            print('TAIL52',r['tag'],*[round(r[k],6) for k in ['mean','d2s_bad','s2d_bad','whole_L20','whole_L200','whole_hit5','whole_miss_rate','fg_L20','fg_hit5','time_geometry','time_views'] if k in r],flush=True)

    def excerpt(name,tags):
        cols='keep d2s_keep s2d_keep F1 F5 cap20'.split()
        x=[q for q in geom if q['tag'] in tags]
        put(name,[dict(tag=q['tag'],scan=q['scan'],**{t:format(q[t],'.8f') for t in cols}) for q in x])
    excerpt('geom-native',['K5','K5Center'])
    excerpt('geom-match',['MAtCha','MAtChaDA3','DPGS','DP46Q','K5sil','DPsil','DPgrid','M0grid','M1grid'])
    excerpt('geom-repeat',['K5-r2','K5-r3'])
    refs=[]
    for f in sorted((J/'logs').glob('52*.log')):
        if f.stem.startswith('52Final'):continue
        rc=f.with_suffix('.rc')
        refs.append(dict(label=f.stem,bytes=f.stat().st_size,sha=sha(f),status=rc.read_text().strip() if rc.is_file() else 'unsealed'))
    put('run-index',refs)
    print('STATUS52',len(refs),[(q['label'],q['status']) for q in refs if q['status']!='0'])
def archive():
    d=D/'score/visual/review'
    v=R.verify(d)
    assert sha(d/'portable.html')=='ea3317e15c27d00c88aaf3c0465b5db854e1c2a7b8abcdfb4aefa8ff0cac0d66'
    p=D/'cost/reuse-aabcef3c315d';R.verify(p)
    assert len(read(p/'values.json')['detail'])==48
    files=[d/'manifest.json',d/'verified.json',D/'build/closed.json',D/'score/reference24/comparison.json']
    for x in (P,D/'selection',D/'score/reference24',p,D/'cost/resident',J/'reports/52-scale',DST):
        files.extend(f for f in x.rglob('*') if f.is_file() and f.suffix in ('.csv','.json') and not f.name.startswith('.') and f.parent!=J)
    files.extend(f for f in (J/'src').glob('*/r*.py') if f.name.startswith(('r48_','r49_','r50_','r51_','r52_')))
    files.extend(f for f in (J/'logs').glob('52*.rc') if f.is_file() and not f.stem.startswith('52Final'))
    meta={str(q.relative_to(J)):dict(bytes=q.stat().st_size,sha=sha(q)) for q in sorted(set(files)) if q.name not in ('catalog.json','archived.json')}
    assert len(meta)>=150
    cat=DST/'catalog.json';R.put(cat,dict(program=V,gate=G,manifest=meta))
    z=DST/'evidence.zip'
    if not z.exists():
        with R.produce(z) as f:
            with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as zz:
                for key in sorted(meta):zz.write(J/key,key)
                zz.write(cat,'catalog.json')
    import hashlib
    with zipfile.ZipFile(z) as zz:
        assert len(zz.namelist())==len(meta)+1 and zz.testzip() is None
        for key in meta:
            assert hashlib.sha256(zz.read(key)).hexdigest()==meta[key]['sha']
        assert zz.read('catalog.json')==cat.read_bytes()
    R.put(DST/'archived.json',dict(zip=sha(z),catalog=sha(cat),entries=len(meta),bytes=z.stat().st_size))
    print('ARCHIVE52',len(meta),z.stat().st_size,sha(z),sha(cat),flush=True)
if __name__=='__main__':
    assert sys.argv[1:]==['tables']
    resolve();archive()
