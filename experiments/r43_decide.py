"""R43D statistics on paired *scenes*. This module uses no photometric inputs.
It can be run from a CSV archive with only NumPy installed.
"""
import csv,math,itertools,re
from collections import defaultdict
import numpy as np
DEV=(24,37,40,106)
PRIMARY=('Legacy','SH0','SH1','SH2','SH3')
STEPS=(24,96,384)
HIGH=tuple(f'SH{l}-{s}' for l in (2,3) for s in STEPS)
COLOR=('psnr','ssim','whole','whole_ssim','common','common_ssim','source','std','gap','over',
       'sat','introduced','repaired','flicker','path_share','dark')
GEOM=('cd','cd_fov','cd_common','uncapped','d2s','s2d','F1','F5','L5','L200','miss_rate','early','late','H5','H20','recover20')
SPEED=('fit','prep','params','effective','peak','operator','bytes')
EPS=1.e-10
def load(p):
    def convert(x):
        if x is None or x=='':return None
        try:return float(x)
        except ValueError:return x
    with open(p,encoding='utf8',newline='') as f:
        return [{k:convert(x) for k,x in r.items()} for r in csv.DictReader(f)]
def mean(values):
    x=list(values);assert x and all(math.isfinite(v) for v in x)
    return math.fsum(x)/len(x)
def optional(values):
    x=list(values)
    return mean(x) if all(v is not None for v in x) else None
def distribution(x):
    a=np.array(x,dtype='f8')
    assert a.shape==(4,) and np.isfinite(a).all()
    mu=mean(a)
    samples=a[np.array(list(itertools.product(range(4),repeat=4)))].mean(1)
    signs=np.array(list(itertools.product((-1,1),repeat=4)))
    perm=(a[None,:]*signs).mean(1)
    lo,hi=np.percentile(samples,[2.5,97.5])
    t=max(1.e-14,abs(mu)*1.e-12)
    return dict(diff=mu,positive=int((a>0).sum()),negative=int((a<0).sum()),
        equal=int((a==0).sum()),low=float(lo),high=float(hi),
        p_two=float((np.abs(perm)>=abs(mu)-t).mean()),
        **{'delta'+str(k):float(a[i]) for i,k in enumerate(DEV)},
        **{'omit'+str(k):mean(np.delete(a,i)) for i,k in enumerate(DEV)})
def index(rows):
    z=defaultdict(dict)
    for r in rows:
        n=int(r['scan']);k=r['arm']
        assert n in DEV and n not in z[k],(n,k)
        z[k][n]=r
    for k,x in z.items():
        assert set(x)==set(DEV),('incomplete sample',k)
    return dict(z)
def value(M,k,c,scenes):
    return optional(M[k][n].get(c) for n in scenes)
def differences(M,x,y,c,scenes):
    return [M[x][n][c]-M[y][n][c] for n in scenes]
def compare(M,x,y,fields,contrast):
    rows=[]
    for c in fields:
        a=value(M,x,c,DEV);b=value(M,y,c,DEV)
        if a is None or b is None:continue
        rows.append(dict(contrast=contrast,method=x,reference=y,metric=c,a=a,b=b,
            **distribution(differences(M,x,y,c,DEV))))
    return rows

def quality(M,arm,scenes,parent='Parent',geometry=False):
    ps=differences(M,arm,parent,'psnr',scenes)
    fg=mean(ps)
    full=mean(differences(M,arm,parent,'whole',scenes))
    s=mean(differences(M,arm,parent,'ssim',scenes))
    cd=differences(M,arm,parent,'cd',scenes)
    L=mean(differences(M,arm,parent,'L200',scenes))
    H=max(M[arm][n]['H20'] for n in scenes)
    invariant=all(M[arm][n]['static']==1 for n in scenes)
    if not geometry:
        assert invariant and max(map(abs,cd))<=EPS and abs(L)<=EPS and H==0
    geom=(mean(cd)<=.02+EPS and max(cd)<=.05+EPS and L<=EPS and H<=.005+EPS)
    wins=sum(x>0 for x in ps)
    ok=bool(geom and s>=-.002-EPS and full>=-EPS)
    reached=bool(ok and fg>=.10-EPS and wins>=math.ceil(len(scenes)*.75))
    return dict(arm=arm,delta=fg,wins=wins,ssim=s,whole=full,cd=mean(cd),worst=max(cd),L200=L,
            H20=H,geom=bool(geom),ok=ok,passed=reached)
def cost(M,key,scenes):
    # Parent has the original 24-step budget; reuse Legacy-24 compute as its proxy.
    arm=key
    if key=='Parent':
        arm='Legacy-24' if 'Legacy-24' in M else 'P180O48' if 'P180O48' in M else key
    return (value(M,arm,'fit',scenes),value(M,key,'params',scenes),int(key!='Parent'),key)
def select(M,keys,scenes,geometry=False,forced=False):
    scores=[quality(M,k,scenes,geometry=geometry) for k in keys]
    valid=[r for r in scores if r['ok']]
    if not valid and forced:valid=scores
    if not valid:return 'Parent'
    top=max(r['delta'] for r in valid)
    choices=[r['arm'] for r in valid if top-r['delta']<=.01+EPS]
    return min(choices,key=lambda k:cost(M,k,scenes))
def nested(M,keys,geometry=False):
    cv=[];audit=[]
    for n in DEV:
        train=[s for s in DEV if s!=n]
        key=select(M,keys,train,geometry)
        cv.append(dict(M[key][n],arm='LeaveOneOut'))
        audit.append(dict(scan=n,train=' '.join(map(str,train)),choice=key,**quality(M,key,train,geometry=geometry)))
    fixed=select(M,keys,list(DEV),geometry)
    B={**M,**index(cv)}
    q=quality(B,'LeaveOneOut',DEV,geometry=geometry)
    f=quality(B,fixed,DEV,geometry=geometry)
    decision=dict(folds=audit,fixed=f,cv=q,
        promote=fixed if q['passed'] and f['passed'] else 'Parent')
    return B,decision
def pick_high(M):
    key=select(M,HIGH,DEV,forced=True)
    return dict(fixed=key,quality=quality(M,key,DEV),folds={str(n):select(M,HIGH,
        [s for s in DEV if s!=n],forced=True) for n in DEV})

def cost_pairs(M):
    # Same scene averaging and no interpolation of quality.
    pairs=[]
    for high in HIGH:
        rhs=[k for k in M if re.fullmatch('SH1-[0-9]+',k)]
        t=value(M,high,'fit',DEV)
        times={k:value(M,k,'fit',DEV) for k in rhs}
        assert min(t,*times.values())>0
        best=min(rhs,key=lambda k:(abs(math.log(times[k]/t)),k))
        ratio=max(t/times[best],times[best]/t)
        pairs.append(dict(high=high,SH1=best,higher_sec=t,one_sec=times[best],ratio=ratio,
            match=ratio<=1.15+EPS,**{'ratio'+str(n):M[high][n]['fit']/M[best][n]['fit'] for n in DEV}))
    return pairs

def interactions(M):
    rows=[]
    for t in (24,384):
        table={('one','one'):f'SH1-{t}',('one','three'):f'SH1to3-{t}',
               ('three','one'):f'SH3to1-{t}',('three','three'):f'SH3-{t}'}
        for metric in ('psnr','ssim','whole','common','over','sat','flicker','introduced','repaired'):
            if not all(value(M,k,metric,DEV) is not None for k in table.values()):continue
            p,q,r,s=[np.array([M[k][n][metric] for n in DEV]) for k in table.values()]
            for name,a in [('extension_low_fit',q-p),('extension_high_fit',s-r),('fit_low_extension',r-p),
                        ('fit_high_extension',s-q),('interaction',s-q-r+p),('mean_extension',(q-p+s-r)*.5),
                        ('mean_fit',(r-p+s-q)*.5)]:
                rows.append(dict(steps=t,metric=metric,effect=name,**distribution(a)))
            assert np.allclose((q-p+s-r)*.5+(r-p+s-q)*.5,s-p,rtol=1.e-10,atol=1.e-10)
    return rows

def factorial(M):
    rows=[];positions=('P180O48','P180O96','P360O48','P360O96')
    for metric in COLOR+GEOM:
        if any(value(M,k,metric,DEV) is None for k in positions):continue
        a,b,c,d=[np.array([M[k][n][metric] for n in DEV]) for k in positions]
        for name,x in [('position48',c-a),('position96',d-b),('opacity180',b-a),
            ('opacity360',d-c),('interaction',d-c-b+a),('position_mean',(c-a+d-b)*.5),
            ('opacity_mean',(b-a+d-c)*.5)]:
            rows.append(dict(metric=metric,effect=name,**distribution(x)))
    return rows
def planned_step(M,arm):
    # Completely determined by source-side times. Same integer for every scene.
    t=int(arm.split('-')[-1]);one=f'SH1-{t}';raw=[]
    for n in DEV:
        f=M[one][n];s=(f['fit']-f['prep'])/t
        assert s>0
        raw.append((M[arm][n]['fit']-f['prep'])/s)
    rounded=max(1,min(1536,int(np.floor(np.median(raw)+.5))))
    return dict(higher=arm,SH1_steps=rounded,unrounded=list(map(float,raw)))
def analyze(rows):
    M=index(rows);P='Parent'
    assert P in M and len(M)>1
    keys=list(M)
    paired=[];groups=[];co=[];fx=[];matches=[];prespec={}
    for k in keys:
        if k!=P:paired+=compare(M,k,P,COLOR+GEOM,'vs_parent')
    if all(f'{a}-{t}' in M for a in PRIMARY for t in STEPS):
        primary=[P]+[f'{a}-{t}' for a in PRIMARY for t in STEPS]
        cv,decision=nested(M,primary)
        paired+=compare(cv,'LeaveOneOut',P,COLOR+GEOM,'cross_validation')
        prespec['appearance']=decision
        high=pick_high(M);prespec['high']=high
        candidates=[quality(M,k,DEV) for k in primary]
        prespec['fixed']=candidates
        for s in STEPS:
            for a in ('Legacy','SH0','SH2','SH3','Ridge2','Ridge3'):
                k=f'{a}-{s}'
                if k in M:paired+=compare(M,k,f'SH1-{s}',COLOR+SPEED,'fixed_steps')
            for l in (2,3):
                ref=f'Ridge{l}-{s}'
                if ref in M:paired+=compare(M,f'SH{l}-{s}',ref,COLOR+SPEED,'ridge_control')
        for a in (*PRIMARY,'Ridge2','Ridge3','Historical'):
            for s1,s2 in [(96,24),(384,96),(384,24)]:
                x=f'{a}-{s1}';y=f'{a}-{s2}'
                if x in M and y in M:paired+=compare(M,x,y,COLOR,'budget')
        for s in STEPS:
            k=f'Historical-{s}'
            if k in M:paired+=compare(M,k,f'Legacy-{s}',COLOR,'selection_rule')
        matches=cost_pairs(M)
        for v in matches:
            if v['match']:paired+=compare(M,v['high'],v['SH1'],COLOR+SPEED,'matched_seconds')
            elif v['high']==high['fixed']:prespec['proposed']=planned_step(M,v['high'])
    if set(['P180O48','P180O96','P360O48','P360O96']).issubset(M):
        pos=[P,'P180O48','P180O96','P360O48','P360O96']
        cv,decision=nested({a:M[a] for a in pos},pos,geometry=True)
        paired+=compare(cv,'LeaveOneOut',P,COLOR+GEOM,'position_validation')
        prespec['positions']=decision
        prespec['position_checks']=[quality(M,k,DEV,geometry=True) for k in pos]
        fx=factorial(M)
    if 'SH1to3-24' in M:co=interactions(M)
    if any(k.startswith('PieceHigh') for k in M):
        high,=[k for k in M if k.startswith('PieceHigh')]
        low,=[k for k in M if k.startswith('PieceLow')]
        l,t=high.split('-');plain='SH'+l[-1]+'-'+t
        assert all(M[high][n]['params']==M[low][n]['params'] for n in DEV)
        paired+=compare(M,high,low,COLOR+SPEED,'paired_residual')
        if plain in M:
            paired+=compare(M,high,plain,COLOR+SPEED,'constrain_high')
            paired+=compare(M,low,'SH1-'+t,COLOR+SPEED,'constrain_low')
        prespec['piece_checks']=[quality(M,k,DEV) for k in (high,low)]
    for k in keys:
        row=dict(arm=k,n=4)
        for c in (*COLOR,*GEOM,*SPEED):
            row[c]=value(M,k,c,DEV)
        row.update(wins=sum(x>0 for x in differences(M,k,'Parent','psnr',DEV)))
        groups.append(row)
    return dict(mean=groups,paired=paired,cross=co,geometry=fx,matches=matches,selection=prespec)
