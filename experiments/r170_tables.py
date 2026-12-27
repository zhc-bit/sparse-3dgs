"""R170. Audit and report exact frozen, first-run, centered and common-readout DTU pairs.
The old six and old MAtCha pair are context only, never substituted. Raw DP mask/field invalidity is retained.
"""
from pathlib import Path
import os,sys,gc,hashlib,csv,math,json
from statistics import fmean
J=Path(os.environ['J'])
assert __debug__ and J==Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round48/job-26122025') and J.resolve()==J
sys.path[:0]=[str(J/'src'/v) for v in ['2b624ec5ff06b86fbbaf9540d3767aa270936bb0','8721660f8b2c738122b6b60ed3fd5009e09f32b1']]
import r170_finite as F,r168_compare as A
from r170_finite import G,C,R,SCANS,sha,match,read,BASE,np
from r170_geo import FIELDS
assert F.P=='908f4dc656c42d46c15ee363cb095235e25b47c5b72e54ff1eb9189e98c21c2e' and A.P=='4ec6d7ab62468bddf136713fdcdede4b5098dbce764433f64950858627f60f90'
assert tuple(A.K)==FIELDS and set(SCANS)==set(A.SCANS) and C.SPEC['equivalence']==[-.02,.02]
P=sha(Path(__file__).resolve())
DEST=J/'reports/replications/dtu3/170'/P[:12]
H0=J/'reports/52'
VHASH='f8562110257bf5ea3d6c23ffcf441947fe9721feb00bba2e2c3260d18d721867'

from functools import lru_cache
from math import isclose
@lru_cache(None)
def samples(n):
    assert 2<=n<=15
    b=np.random.default_rng(520023).integers(0,n,(10000,n))
    states=np.arange(1<<n,dtype=np.int64)[:,None]
    signs=((states>>np.arange(n))&1)*2-1
    assert b.shape==(10000,n) and signs.shape==(1<<n,n)
    return b,signs
def interval(x):
    a,b,c,d=np.percentile(np.asarray(x),[2.5,5.,95.,97.5])
    return dict(lo95=float(a),hi95=float(d),lo90=float(b),hi90=float(c))
def dist(labels,x,y,direction,ratio=False):
    n=len(labels);assert len(set(labels))==n and n>=2 and direction in (-1,1)
    x=np.asarray(x,'f8');y=np.asarray(y,'f8')
    assert (n,)==x.shape==y.shape and np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    b,signs=samples(n)
    diff=x-y;benefit=direction*diff
    null=np.abs((signs*diff[None,:]).sum(1));obs=abs(diff.sum())
    # Inclusive two-sided test: the unchanged signs and their reversal are counted.
    p=float((null>=obs).mean());assert 2/(1<<n)<=p<=1
    jack=(diff.sum()-diff)/(n-1)
    i=int(np.argmin(benefit))
    out=dict(n=n,mean_x=float(x.mean()),mean_y=float(y.mean()),diff=float(diff.mean()),median=float(np.median(diff)),
             wins=int((benefit>0).sum()),losses=int((benefit<0).sum()),ties=int((benefit==0).sum()),worst_scene=labels[i],
             worst_diff=float(diff[i]),worst_loss=max(0.,-float(benefit[i])),jack_low=float(jack.min()),jack_high=float(jack.max()),
             p_exact=p,**interval(diff[b].mean(1)))
    if ratio:
        assert (x>0).all() and (y>0).all()
        out['ratio']=float(x.mean()/y.mean())
        out.update({'ratio_'+k:v for k,v in interval(x[b].mean(1)/y[b].mean(1)).items()})
    return out
def selftest():
    a=dist(list(range(6)),[2]*6,[1]*6,1,True)
    assert a['wins']==6 and a['p_exact']==.03125 and a['ratio_lo95']==a['ratio_hi95']==2
    x=dist([1,2,3],[1,2,3],[1,2,3],-1)
    assert x['p_exact']==1 and x['ties']==3 and x['worst_loss']==0
    b=dist(list(range(15)),np.arange(15),np.arange(15)[::-1],-1)
    assert b['wins']==b['losses']==7 and b['p_exact']==1 and b['ties']==1
    assert b['jack_low']==-1 and b['jack_high']==1
    c=dist([1,2],[1,4],[2,4],-1)
    assert c['wins']==c['ties']==1 and c['p_exact']==1 and isclose(c['diff'],-.5)
    print('PAIRED_SELFTEST_OK')

def rows(f):
    with f.open() as fd:return list(csv.DictReader(fd))
def index(table):
    z={(a['tag'],int(a['scan'])):a for a in table}
    assert len(z)==len(table)
    return z
def nums(x,cols):
    out={k:float(x[k]) for k in cols}
    assert all(math.isfinite(v) for v in out.values())
    if 'keep' in out:
        assert abs(out['keep']-(out['d2s_keep']+out['s2d_keep'])/2)<1.e-9 and 0<=out['F1']<=out['F5']<=100.
    return out
def historical():
    raw,pins=A.readall()
    g=index(rows(match(H0/'geometry/all.csv',G.HIST)))
    v=index(rows(match(H0/'views/scene.csv',VHASH)))
    for t in ('K5Center','DP46Q','MAtCha','MAtChaDA3','M0grid','M1grid'):
        block=SCANS if t=='K5Center' else C.SIX if t=='DP46Q' else C.OLD
        raw[t]={}
        for n in block:
            assert g[t,n]['mesh']==C.PRED[str(n)]['meshes'][t]['sha']
            cell=nums(g[t,n],A.K)
            if (t,n) in v:
                assert v[t,n]['model']==C.PRED[str(n)]['fields'][t]['sha']
                cell.update(nums(v[t,n],A.V))
            raw[t][n]=cell
    return raw,pins
def center(raw):
    data={};runs={}
    for n in SCANS:
        p,s,req=G.pc(n)
        assert s['request']['source']=='33a0fbec9938164ea2da94268a57fe8a706fffc7c6c7af038b47c8e7b95ca008'
        assert s['request']['fraction']==.7 and s['request']['widths']==[7,5]
        assert hashlib.sha256(C.Z.decode_ply((p/'surface.kply').read_bytes())).hexdigest()==s['record']['mesh']
        d=p/'score'
        vw=d/f'views/scan{n}';match(vw/'verified.json',req['views'])
        assert set(R.verify(vw)['request']['test'])==set(C.HELD)
        q=d/f'fixed23/scan{n}/K5'
        t=read(q/'proof.json',req['geo'])
        m=read(q/'verified.json',t['verified'])['row']
        r,=rows(p/'joint.csv')
        assert r['mesh']==m['mesh']
        a=nums(r,A.T)
        assert nums(m,A.K)==nums(r,A.K)
        data[n]=a;runs[n]=s['timing']['shared_total']
    raw['PileCenter']=data
    return runs
def score(n,tag):
    p=G.G/tag
    if tag.endswith('F'):
        q=read(p/'subset.json')
    else:
        ix=0 if tag in ['DPGS','DPgrid'] else 1 if tag in ['K5sil','PileSil'] else SCANS.index(n)%2
        q=read(p/f'side{ix}.json')
    d=p/f'summary/scan{n}'
    match(d/'verified.json',q[str(n)])
    v=R.verify(d);r=read(d/'row.json')
    expect=F.P if tag.endswith('F') else G.P
    assert v['request']['program']==expect and v['request']['tag']==tag and v['request']['scan']==n
    assert r['mesh']==v['request']['cell']['sha'] and r['pred']==sha(d/'prediction.json') and r['tag']==tag and r['scan']==n
    f=J/r['proof'];proof=read(f/'proof.json',r['proof_sha'])
    assert read(f/'verified.json',proof['verified'])['row']['mesh']==r['mesh'] and read(f/'request.json',proof['request'])['seed']==23
    for name in ['metrics.json','dtueval-trace.json']:match(f/'output'/name,proof['out'][name])
    return nums(r,A.K),v.get('history',{})
def graphics(n,root,proof):
    d=root/f'views/scan{n}';match(d/'verified.json',proof)
    v=R.verify(d)
    if not v['valid']:return {},{}
    y,allrows=C.parse(d,n)
    assert y==read(d/'summary.json') and len(allrows)==50
    return nums(y,A.V),v.get('recheck',{})
def collect(primary):
    raw,pins=historical();pc= center(raw)
    timed=[];issues=[];valid=[];invalid=[];replay=[];location=[]
    for t in ['DPGS','DPgrid','DPsil','K5sil','PileSil','DPgridFinite','DPsilFinite','DPviewFinite']:raw[t]={}
    if not primary:
        sensitivity=read(F.ROOT/'ready.json')
        assert sensitivity['program']==F.P and sensitivity['parent']==sha(BASE/'all.json')
    for n in SCANS:
        h,cloud,mesh,s=C.dp(n)
        d,pr,b=G.view(n)
        assert pr['request']['seal']==h and pr['invalid']==s['nonfinite']
        location.append(dict(scan=n,cloud=str(cloud.relative_to(R.ROOT)),cloud_sha=s['model'],mesh=str(mesh.relative_to(R.ROOT)),
           mesh_sha=s['post']['sha'],record=h,world=str((d/'world.kply').relative_to(R.ROOT)),pred=b['pred'],views=b['view']))
        timed.append(dict(n=n,total=s['count'],bad=s['nonfinite'],faults=s['log_faults'],faces=s['post']['faces'],
            train=s['train']['wall'],mesh=s['mesh']['wall'],through_mesh=s['started_to_mesh'],MiB=s['peak'],
            train_single=s['train']['exclusive'],mesh_single=s['mesh']['exclusive'],errors=s['train']['gpu_errors']+s['mesh']['gpu_errors'],shared_pc=pc[n]))
        good=s['nonfinite']==0
        (valid if good else invalid).append(n)
        assert b['valid']==good
        if not good:issues.append(dict(n=n,**s['bad_fields']))
        check={}
        for t in (['DPGS'] if primary else ['DPGS','K5sil','PileSil']+(['DPgrid','DPsil'] if good else [])):
            a,err=score(n,t);raw[t][n]=a
            if err:check[t]=max(map(abs,err.values()))
        a,err=graphics(n,BASE,b['view'])
        assert bool(a)==good
        if a:raw['DPGS'][n].update(a)
        if n in C.OLD:
            replay.append(dict(n=n,**check,**err['same'],max_view=max(map(abs,err['errors'].values()))))
        if primary:continue
        if good:
            for t in ('DPgrid','DPsil'):raw[t+'Finite'][n]=dict(raw[t][n])
            raw['DPviewFinite'][n]=dict(a)
        else:
            row=sensitivity['rows'][str(n)]
            if not row['valid']:continue
            u=F.ROOT/f'pred/scan{n}'
            match(u/'verified.json',row['pred'])
            b0=R.verify(u)['request'];assert b0['source']==s['model'] and b0['keep']==s['count']-s['nonfinite'] and b0['pre']==b['pred']
            for t in ('DPgrid','DPsil'):raw[t+'Finite'][n]=score(n,t+'F')[0]
            raw['DPviewFinite'][n]=graphics(n,F.ROOT,row['view'])[0]
    return raw,dict(parent=pins,center=sha(C.PC/'all.json'),author_seal=sha(C.D/'sealed.json'),products=sha(BASE/'all.json'),
        valid=valid,invalid=invalid,primary=primary),dict(clock=timed,fields=issues,recheck=replay,paths=location)
def tables(raw,note,tables):
    scenes=[];summary=[];tests=[]
    groups=dict(all=SCANS,valid=note['valid'],bad=note['invalid'],other11=SCANS[4:],dev4=SCANS[:4],six=SCANS[4:10],last5=SCANS[10:],old=[55,63])
    for t,z in raw.items():
        for n,d in z.items():scenes.append(dict(tag=t,n=n,**d))
        for g,ns in groups.items():
            if not ns:continue
            for kind,cols in [('mesh',A.K),('field',A.V)]:
                ids=[n for n in ns if n in z and cols[0] in z[n]]
                if not ids:continue
                item=dict(tag=t,group=g,kind=kind,count=len(ids),scans=' '.join(map(str,ids)),
                    **{v:fmean(z[n][v] for n in ids) for v in cols})
                summary.append(item)
                if g=='all':
                    print('MEAN170',kind,t,len(ids),*['%.6f'%item[k] for k in cols],flush=True)
    pairs=[('PileCenter','DPGS'),('K5Center','DPGS'),('Pile','DPGS'),('K5','DPGS'),('PileCenter','K5Center'),('Pile','PileCenter'),('K5','K5Center'),
        ('PileCenter','DPgrid'),('K5Center','DPgrid'),('PileSil','DPsil'),('K5sil','DPsil'),
        ('PileCenter','DPgridFinite'),('K5Center','DPgridFinite'),('PileSil','DPsilFinite'),('K5sil','DPsilFinite'),
        ('PileCenter','DPviewFinite'),('K5Center','DPviewFinite'),('DPsil','DPgrid'),('PileSil','PileCenter'),('K5sil','K5Center'),
        ('DPsilFinite','DPgridFinite'),('DPGS','DP46Q'),('DPGS','MAtCha'),('PileCenter','MAtCha'),('Pile','MAtChaDA3')]
    official={('PileCenter','DPGS'),('K5Center','DPGS'),('PileCenter','DPgrid'),('K5Center','DPgrid'),('PileSil','DPsil'),('K5sil','DPsil')}
    for x,y in pairs:
        for g,ns in groups.items():
            for k in A.T:
                ids=[n for n in ns if k in raw[x].get(n,{}) and k in raw[y].get(n,{})]
                if len(ids)<2:continue
                xx=[raw[x][n][k] for n in ids];yy=[raw[y][n][k] for n in ids]
                t=dist(ids,xx,yy,A.gain(k))
                eligible=k=='keep' and g=='all' and len(ids)==15 and (x,y) in official
                r=dict(group=g,x=x,y=y,metric=k,**t,scans=' '.join(map(str,ids)),eligible=eligible,
                    eq=(t['lo90']>=-.02 and t['hi90']<=.02) if eligible else None,
                    noninfer=t['hi90']<.02 if eligible else None)
                tests.append(r)
                if k=='keep' and (g=='all' or (g in ('valid','bad','other11') and (x,y)==('PileCenter','DPGS'))):
                    print('TEST170',g,x,y,len(ids),t['wins'],t['worst_scene'],*['%.7f'%t[a] for a in
                        ['diff','lo90','hi90','lo95','hi95','p_exact','jack_high','worst_diff']],r['eq'],r['noninfer'],flush=True)
    tables.update(scenes=scenes,means=summary,tests=tests)
    return tables
def condensed(raw,tables):
    alias=dict(PileCenter='Center',K5Center='KCenter',DPGS='Author',DPsil='DPmask',K5sil='Kmask',PileSil='Pmask',
        DPgrid='DPgrid',DPsilFinite='MaskF',DPgridFinite='GridF',DPviewFinite='ViewF')
    cols='CD A C F1 F5 cap FG W sf sw Lf Lw mf mw hf hw qf qw'.split()
    keys=A.K+['fg_psnr','whole_psnr','fg_ssim','whole_ssim','fg_L200','whole_L200','fg_miss_rate','whole_miss_rate','fg_hit5','whole_hit5','fg_L5','whole_L5']
    assert len(keys)==len(cols) and set(keys)==set(A.T)
    for t,lab in alias.items():
        z=raw[t]
        if not z:continue
        for i,j,suf in [(0,6,'G'),(6,12,'V'),(12,18,'D')]:
            block=[]
            for n in SCANS:
                if n not in z or keys[i] not in z[n]:continue
                block.append(dict(n=n,**{l:format(z[n][k],'.8f') for l,k in zip(cols[i:j],keys[i:j])}))
            if block:tables[lab+suf]=block
    tables['timing']=[dict(n=u['n'],total=u['total'],bad=u['bad'],faults=u['faults'],faces=u['faces'],train=round(u['train'],4),mesh=round(u['mesh'],4),
        end=round(u['through_mesh'],4),MiB=u['MiB'],queue=round(u['shared_pc'],4)) for u in tables['clock']]
    return tables
def main(mode):
    selftest()
    if mode=='history':
        old,_=historical()
        print('HISTORY_OK',SCANS,{t:len(z) for t,z in old.items()},flush=True)
        return
    assert mode in ('primary','full')
    if mode=='primary':
        import time
        for file,label in [(G.G/'DPGS/side0.json','170Geo0A'),(C.PC/'all.json','170CenterA')]:
            while not file.exists():
                if (J/f'logs/{label}.rc').exists():raise RuntimeError((file,label))
                time.sleep(5)
    raw,parent,t=collect(mode=='primary')
    table=condensed(raw,tables(raw,parent,t))
    out=DEST/mode
    files=[]
    for label,z in table.items():
        if z:
            file=out/(label+'.csv')
            R.table(file,z)
            files.append(file)
            if label=='recheck':print('RECHECK170',z,flush=True)
    R.seal(out,dict(program=P,author=C.DPPLAN,seed=520023,draws=10000,mode=mode,**parent),files)
    R.verify(out)
    print('FINAL170',mode,out,sha(out/'verified.json'),parent['valid'],parent['invalid'],flush=True)
if __name__=='__main__':main(sys.argv[1])
