"""Final R168 paired estimates, with the archived first (not center) K5 reference.
Data enter here only after sealing all predictions and both score receipts.
"""
import csv,sys,os,math,statistics,hashlib,json
from pathlib import Path
import numpy as np
from experiments import r43_record as R
J=Path(os.environ['J'])
assert __debug__ and J==R.ROOT/'sparse-round48/job-26122025' and J.resolve()==J
P=R.sha(Path(__file__))
SP='c955a419a7c7bcf43312035c5156fb1e22e324c5f200e89d13bd9476267a02be'
PIN='552d9dbe63667d2cfe0739ff37195beae27ee27a05df82671258eea62d5f76e9'
R.match(J/'results/R168A/all-sealed.json',PIN)
SCANS=[24,37,40,106,55,63,65,69,83,97,105,110,114,118,122]
SPLITS=dict(all=SCANS,other11=SCANS[4:],dev4=SCANS[:4],six=SCANS[4:10],five=SCANS[10:])
SOURCE=J/'reports/168'/SP[:12]
D=J/'reports/168'/P[:12]
REF=J/'reports/52'
K=['keep','d2s_keep','s2d_keep','F1','F5','cap20']
V=[p+'_'+k for p in ('fg','whole') for k in ('psnr','ssim','L200','L5','miss_rate','hit5')]
T=K+V
def index(f,h,tag):
    R.match(f,h)
    a=[x for x in csv.DictReader(f.open()) if x['tag']==tag]
    assert len(a)==15 and set(int(x['scan']) for x in a)==set(SCANS)
    return {int(x['scan']):x for x in a}
def readall():
    g=index(REF/'geometry/all.csv','a0670206418cdc87592bac1ab2e0aacb2bae4a7c44f79cdd03501653c37068db','K5')
    v=index(REF/'views/scene.csv','f8562110257bf5ea3d6c23ffcf441947fe9721feb00bba2e2c3260d18d721867','K5')
    raw={'K5':{n:dict(g[n],**v[n]) for n in SCANS}}
    pins={}
    for tag in ['MeanPile','Pile']:
        root=SOURCE/tag
        doc=R.read(root/'scores.json')
        pins[tag]=R.sha(root/'scores.json')
        h=doc['request']
        assert h['pin']==PIN and h['program']==SP and h['arm']==tag and h['order']==SCANS and h['seed']==23 and len(set(h['cameras']))==25
        raw[tag]=index(root/'joint.csv',doc['table'],tag)
        for n in SCANS:
            f=root/f'joint-{n}.csv'
            R.match(f,doc['items'][str(n)])
            x,=csv.DictReader(f.open())
            assert x==raw[tag][n]
            R.match(root/f'views/scan{n}/verified.json',x['retained'])
            assert R.read(root/f'fixed23/scan{n}/K5/verified.json')['row']['mesh']==x['mesh']
    data={tag:{n:{k:float(x[k]) for k in T} for n,x in a.items()} for tag,a in raw.items()}
    for a in data.values():
        for x in a.values():
            assert all(math.isfinite(v) for v in x.values())
            assert abs(x['keep']-(x['s2d_keep']+x['d2s_keep'])/2)<1e-9
    return data,pins
def mean(x):return statistics.fmean(x)
def gain(t):return 1 if t in ('F1','F5') or t.endswith(('psnr','ssim','hit5')) else -1
def prob(a):
    x=sum(v>0 for v in a);y=sum(v<0 for v in a)
    return min(1.,2*sum(math.comb(x+y,i) for i in range(min(x,y)+1))/(2**(x+y)))
def analyze(data):
    summary=[];stats=[];checks=[];rows=[]
    for part,nums in SPLITS.items():
        L=len(nums)
        ix=np.random.default_rng(16823).integers(0,L,(100000,L),dtype=np.int16)
        means={a:{t:mean(data[a][n][t] for n in nums) for t in T} for a in data}
        summary.extend(dict(part=part,tag=a,n=L,**m) for a,m in means.items())
        for x,y in [('Pile','K5'),('MeanPile','K5'),('Pile','MeanPile')]:
            info=dict(part=part,x=x,y=y)
            d={t:np.array([gain(t)*(data[x][n][t]-data[y][n][t]) for n in nums]) for t in T}
            if part=='all':rows.extend(dict(x=x,y=y,scan=n,**{t:v[j] for t,v in d.items()}) for j,n in enumerate(nums))
            for t,val in d.items():
                a=val[ix].mean(axis=1);lo,hi=np.quantile(a,[.025,.975])
                stats.append(dict(**info,metric=t,gain=mean(val),median=float(np.median(val)),wins=int(sum(val>0)),ties=int(sum(val==0)),
                  minloo=(sum(val)-max(val))/(L-1),worst=min(val),worstscan=nums[int(np.argmin(val))],best=max(val),bestscan=nums[int(np.argmax(val))],
                  lo=lo,hi=hi,sign=prob(val),relative=mean(val)/max(means[y][t],1e-12)))
            r=stats[-len(T)]
            if part=='all':
                flags=dict(min005=r['gain']>=.005,w10=r['wins']>=10,w7=int(sum(d['keep'][4:]>0))>=7,
                   loo=r['minloo']>0,tail=r['worst']>=-.02,acc=mean(d['d2s_keep'])>=-.005,comp=mean(d['s2d_keep'])>=-.005,
                   f1=mean(d['F1'])>=-.2,fg=mean(d['fg_psnr'])>=-.05,whole=mean(d['whole_psnr'])>=-.05,
                   fg200=means[x]['fg_L200']<=1.01*means[y]['fg_L200'],whole200=means[x]['whole_L200']<=1.01*means[y]['whole_L200'])
                checks.append(dict(**info,**flags,passes=all(flags.values())))
    return dict(means=summary,stats=stats,checks=checks,gains=rows)
def main():
    a,pins=readall();tables=analyze(a)
    tables['long']=[dict(scan=n,tag=tag,**r) for tag,z in a.items() for n,r in z.items()]
    for tag,z in a.items():
        tables[tag]=[dict(n=n,**{k:format(r[t],'.6f') for k,t in zip('CD A C F1 FG W Lf Lw'.split(),K[:4]+['fg_psnr','whole_psnr','fg_L200','whole_L200'])}) for n,r in z.items()]
        tables[tag+'V']=[dict(n=n,**{k:format(r[t],'.6f') for k,t in zip('F5 cap20 sf sw hf hw mf mw'.split(),K[4:]+['fg_ssim','whole_ssim','fg_hit5','whole_hit5','fg_miss_rate','whole_miss_rate'])}) for n,r in z.items()]
    files={}
    for k,rows in tables.items():
        f=D/(k+'.csv');R.table(f,rows);files[k]=R.sha(f)
    R.put(D/'verified.json',dict(src=PIN,score=pins,tables=files,code=P,seed=16823,samples=100000))
    for r in tables['means']:
        if r['part'] in ('all','other11','dev4'):
            print(r['part'],r['tag'],*['%.6f'%r[t] for t in K[:4]+['fg_psnr','whole_psnr','fg_L200','whole_L200']])
    for r in tables['stats']:
        if r['metric']=='keep':
            print(r['part'],r['x'],r['y'],r['wins'],r['worstscan'],r['bestscan'],*['%.6f'%r[t] for t in ('gain','minloo','worst','best','lo','hi','sign')])
    for z in tables['checks']:print('MISSED',z['x'],z['y'],*[t for t in z if not z[t]])
    print('VERIFIED',R.sha(D/'verified.json'))
if __name__=='__main__':main()
