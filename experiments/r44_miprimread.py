"""44G9-M. Read-only comparisons at committed sets of empty pixels, including two simple controls."""
from . import r44_miprim as X,r44_mipholeread as U
from .r44_miprim import P,H,B,T,N,rec,G,np,Path,SCENES,argparse,gc,time
from statistics import mean,median
import math
def evidence(sc,t,h):
    p=P.root(sc,t);rec.match(p/'verified.json',h);doc=rec.verify(p)
    r=doc['request'];assert r['levels']==list(X.LEVELS) and r['inputs']==N and r['tag']==t and r['scene']==sc
    for f,g in r['code'].items():rec.match(Path(__file__).parent/f,g)
    a=H.U.table(p/'coverage.csv');assert len(a)==10
    return p,r,a,doc
def examine(q,x,z,im,j,claims,cam,p,out,mu):
    r=P.load(p/f'layer{j}.npz');pix=r['pixel']
    assert int(claims['index'])==j and int(claims['idx'])==cam['idx']
    assert claims['digest']==G.R.L.digest(r) and np.array_equal(np.flatnonzero(z),pix)
    hw=z.shape;n=z.size;truth=im[z].astype('f8')/255.
    assert x.shape==q.shape==im.shape and (q[z]==0.).all() and (x[z]==0.).all()
    assert len(truth)==int(claims['total'])
    goal=im[z].max(1)>10
    orig=U.err(x,im);base=U.err(q,im)
    before=orig[z];lo=orig.sum();plain=base.sum()
    assert np.allclose(before,np.square(truth).mean(1),atol=1.e-14,rtol=0.)
    rows=[];files=[]
    empty=np.zeros(len(pix),bool)
    arms={'None':(empty,x[z])};arms.update(X.controls(r,x,mu))
    for key,(sel,a) in arms.items():
        if key!='None':
            assert B.sha(pix[sel])==claims['mask'+key] and B.sha(a[sel])==claims['color'+key]
        which=pix[sel];b=a[sel]
        assert np.isfinite(b).all() and b.min(initial=0.)>=0. and b.max(initial=0.)<=1.
        diff=np.square(b.astype('f8')-truth[sel]).mean(1)-before[sel]
        gain=diff< -1.e-14;bad=diff>1.e-14
        target=goal[sel];bright=b.max(1)>1./255.
        changed=b.max(1)>0.
        improvement=float(-diff.sum());delta=float(-diff[target].sum())
        score=U.stat((lo-improvement)/n);stand=U.stat((plain-improvement)/n)
        z0=float(before.sum());z1=z0-improvement
        if key in ('First','Nearest','Seen','NearAll','Large','AvgAll'):
            y=x.copy();y.reshape(-1,3)[which]=b
            assert abs(H.psnr(y,im)-score)<1.e-9 and np.array_equal(y[~z],x[~z])
            if key in ('First','Nearest','Seen','NearAll'):
                path=out/'frames'/f'v{j:02d}-{key}.png';U.write(path,y);files.append(path)
            y=q.copy();y.reshape(-1,3)[which]=b
            assert abs(H.psnr(y,im)-stand)<1.e-9 and np.array_equal(y[~z],q[~z])
        row=dict(index=j,idx=cam['idx'],part=cam['part'],method=key,N=n,zero=len(pix),selected=len(which),
           target=int(goal.sum()),eligible=int(target.sum()),changed=int(changed.sum()),
           fixed=int((target&bright&gain).sum()),wrong=int((target&bright&bad).sum()),
           still=int(goal.sum())-int((target&bright).sum()),gain=int(gain.sum()),worse=int(bad.sum()),
           off=int((bad&~target).sum()),initial=z0,final=z1,reduction=improvement,brightReduction=delta,
           orig=U.stat(plain/n),base=U.stat(lo/n),psnr=score,stand=stand,net=score-U.stat(lo/n),
           total=score-U.stat(plain/n),single=stand-U.stat(plain/n),sse=3.*(lo-improvement))
        assert 0<=row['fixed']+row['wrong']+row['still']<=row['target']
        rows.append(row)
    for trio in [('First','Nearest','Average'),('Seen','NearSeen','AvgSeen'),('Large','NearLarge','AvgLarge')]:
        for col in ('selected','eligible'):
            assert len({q[col] for q in rows if q['method'] in trio})==1
    return rows,files
def summarize(rows):
    out=[]
    for s in ('all','near','wide'):
        for k in dict.fromkeys(x['method'] for x in rows):
            a=[x for x in rows if x['method']==k and s in ('all',x['part'])]
            assert len(a)==(10 if s=='all' else 5)
            avg='orig base psnr stand net total single'.split()
            totals={f:sum(z[f] for z in a) for f in a[0] if f not in ('index','idx','part','method') and f not in avg}
            data={f:mean(z[f] for z in a) for f in avg};net=[x['net'] for x in a]
            out.append(dict(part=s,method=k,**data,**totals,positive=sum(t>1.e-10 for t in net),
                            negative=sum(t< -1.e-10 for t in net),minimum=min(net),maximum=max(net),med=median(net)))
    return out
def main(sc,tag,h,out):
    p,r,a,doc=evidence(sc,tag,h);d=B.folder(sc,out)
    f,q,b=X.inherit(sc,r['prior'],r['lock']);cams=P.record(sc,q['source']);src=P.dest(sc)/'test'
    z=rec.verify(src)['request'];assert z['lock']==q['source']
    meta=dict(scene=sc,inputs=N,tag=tag,out=out,lock=h,test=rec.sha(src/'verified.json'),
              code={Path(f).name:rec.sha(Path(f)) for f in (__file__,X.__file__,U.__file__,P.__file__)})
    if not (d/'verified.json').exists():
        rec.put(d/'request.json',meta);files=[d/'request.json'];rows=[];st=time.monotonic()
        for j,((cam,hw),old,c) in enumerate(zip(cams,b,a)):
            k,x,zero=X.original(f,j,old);im=B.imgread(src/cam['name'])
            rr,ff=examine(k,x,zero,im,j,c,cam,p,d,np.array(r['mu'],'f4'));rows+=rr;files+=ff
            print('RIM_TEST',sc,N,j,rr[1]['fixed'],rr[1]['wrong'],round(rr[1]['net'],5),flush=True)
            del im,k,x,zero;gc.collect()
        for name,items in [('views',rows),('report',summarize(rows))]:
            loc=d/(name+'.csv');rec.table(loc,items);files.append(loc)
        rec.seal(d,meta,files,seconds=time.monotonic()-st,peak=doc['peak'],prepare=doc['seconds'])
    rec.verify(d,meta);print('RIM_RESULT',sc,N,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',choices=SCENES);p.add_argument('lock')
    p.add_argument('--tag',default='radius1');p.add_argument('--out',default='radius1')
    a=p.parse_args();assert __debug__;main(a.scene,a.tag,a.lock,a.out)
