"""Scene-level paired analysis for R42. No statistics over individual rays or
cameras as independent trials. Recomputes all equally likely scene resamplings.
Usage: python -B -m experiments.r42_summary /path/to/round42/data
"""
from pathlib import Path
from statistics import mean
from itertools import product
import csv,math,argparse,os,hashlib,json
SCENES=(24,37,40,106)

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:items=list(csv.DictReader(f))
    for r in items:r['scan']=int(r['scan'])
    assert sorted({r['scan'] for r in items})==list(SCENES)
    return items

def write(p,rows):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for r in rows:
            w.writerow({k:format(x,'.10g') if isinstance(x,float) else x for k,x in r.items()})
    tmp.replace(p)

def quantile(x,p):
    v=(len(x)-1)*p;l=math.floor(v)
    return x[l]+(v-l)*(x[math.ceil(v)]-x[l])

def summarize(values):
    assert len(values)==4 and all(math.isfinite(x) for x in values)
    theta=mean(values)
    exact=sorted(mean(s) for s in product(values,repeat=4))
    loo=[mean(values[:j]+values[j+1:]) for j in range(4)]
    flips=[mean([a*b for a,b in zip(values,sign)]) for sign in product([-1,1],repeat=4)]
    p=sum(abs(x)>=abs(theta)-1e-12 for x in flips)/len(flips)
    return dict(diff=theta,**{'d'+str(n):x for n,x in zip(SCENES,values)},
        **{'omit'+str(n):x for n,x in zip(SCENES,loo)},loo_min=min(loo),loo_max=max(loo),
        boot_low=quantile(exact,.025),boot_high=quantile(exact,.975),flip_2s=p)

def rows_for(data,domain,pairs,cols):
    lookup={(r['scan'],r['arm']):r for r in data}
    assert len(lookup)==len(data)
    for a,b in pairs:
        for key in cols:
            av=[float(lookup[n,a][key]) for n in SCENES]
            bv=[float(lookup[n,b][key]) for n in SCENES]
            v=[y-x for x,y in zip(av,bv)]
            up=key in ('psnr','ssim','F1','F5')
            yield dict(domain=domain,base=a,test=b,metric=key,base_avg=mean(av),test_avg=mean(bv),
                    wins=sum(x>0 if up else x<0 for x in v),**summarize(v))

def main(root):
    geo=read(root/'geometry.csv');images=read(root/'heldout.csv')
    assert len(geo)==64 and len(images)==120
    for item in geo:
        for c,x,y in [('cd','d2s','s2d'),('mean','dAll','sAll')]:
            assert abs(float(item[c])-(float(item[x])+float(item[y]))*.5)<2e-6
    base=[('K','Native'),('Masked','Native'),('K','Masked'),('K','Corrected'),('Corrected','Native'),
           ('Native','Fit696'),('Fit696','Both696'),('Both696','HighMirror'),('Both696','HighNone'),
           ('Native','HighNone'),('HighMirror','HighNone'),('K','HighNone'),('Fit696','HighNone')]
    pairs=[('M0-'+s,'M1-'+s) for s in ('prior','chart','grid','official')]+[('M0-grid','K'),('M1-grid','K')]
    rows=list(rows_for(geo,'surface',base+pairs,['cd','mean','common','fov','F1','F5','d2s','s2d','dAll','sAll','d20P','s20P']))
    for domain in ('fg','whole','common'):
        items=[r for r in images if r['domain']==domain]
        metrics=['L5','L200','psnr','ssim','missP']+(['H20P'] if domain=='fg' else [])
        rows+=list(rows_for(items,domain,base+[('M0','M1'),('M0','K'),('M1','K')],metrics))
    rim=read(root/'rim.csv')
    for n in SCENES:
        sample=[r for r in rim if r['scan']==n and r['arm'].startswith('Rand')]
        assert len(sample)==3
        rim.append(dict(scan=n,arm='Random',**{k:mean(float(r[k]) for r in sample) for k in sample[0] if k not in ('scan','arm')}))
    rows+=list(rows_for(rim,'remove',[('Native','Inner'),('Native','Random'),('Random','Inner'),('Inner','Masked')],
                        ['L200','miss','H20','fixed','viaRim','mse']))
    probe=read(root/'sensor.csv')
    rows+=list(rows_for(probe,'sensor',[('base-none','high-none'),('base-copy','base-mirror'),('high-copy','high-mirror'),
                ('high-copy','high-none')],['order','sat','abs','z200','center','center200']))
    write(root/'contrasts.csv',rows)
    asserts=[summarize([1,1,1,1]),summarize([0,0,0,0]),summarize([-1,1,1,-1])]
    assert [r['flip_2s'] for r in asserts]==[.125,1.,1.]
    manifest=dict(scenes=SCENES,counts=dict(surface=len(geo),views=len(images),contrasts=len(rows)),
        order='test minus base',resampling='all 4**4 with replacement, equal scenes, interpolated 2.5/97.5 percentiles',
        flip='two-sided mean difference, all 16 signs, ties retained',source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.csv'))})
    (root/'statistics.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(manifest['counts'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path)
    main(p.parse_args().directory)
