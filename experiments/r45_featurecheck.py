"""R45B0. Open central-camera depths after sealing two-view estimates."""
from . import r45_realfeature as F,r45_peakread as D
from .r45_peakfit import M,P,R,rec,SOURCES,path,meta,np,cv2,argparse
from .r45_realfeature import A
import time,csv
OLD='c3865d4a9c49c3c149577e5daa3f7d62961d1cc60f3411075fe361151a746e1c'
READ='7656b5289559b5d8a71dd4a4392bf943c9f94e24de35e0672993dcec67717176'
def table(f):return list(csv.DictReader(open(f)))
def stats(n,key,g):
    a=[r for r in g if r['valid']]
    b=[r for r in a if r['test']]
    return dict(scan=n,mode=key,count=len(g),valid=len(a),within1=sum(r['err']<=1 for r in a),within5=sum(r['err']<=5 for r in a),
        centreSide=sum(r['coarse'] for r in a),border=sum(r['edge'] for r in g),test=len(b),win=sum(r['margin']>0 for r in b),
        median=float(np.median([r['err'] for r in a])),mean=float(np.mean([r['err'] for r in a])),
        top5=sum(r['err']<=5 and r['strong'] for r in a),topValid=sum(r['strong'] for r in a),
        visible5=sum(r['err']<=5 and r['visible'] for r in a),visible=sum(r['visible'] for r in a))
def run(tag,seal):
    p=F.registry(tag);rec.match(p/'verified.json',seal);v=rec.verify(p)['request']
    old=A.dest('peak1');rec.match(old/'verified.json',OLD);rec.verify(old)
    prev=rec.checked(rec.base(45)/'results'/'45A-peakread'/'peak1')
    rec.match(prev/'verified.json',READ);rec.verify(prev)
    obs={(int(r['scan']),int(r['task'])):r for r in table(prev/'observations.csv') if r['mode']=='K'}
    rows=table(old/'frozen.csv')
    with np.load(old/'fit.npz',allow_pickle=False) as h:curves=h['correlation']
    frozen={(int(r['scan']),int(r['task'])):(int(r['index']),c) for r,c in zip(rows,curves)}
    assert len(obs)==len(frozen)==56 and v['samples']==448
    order=['K']+F.KEYS
    t0=time.monotonic();out=[];summary=[];depth={};usage=[]
    for n in rec.DEV:
        d=F.directory(n,tag);rec.match(d/'verified.json',v['stamps'][str(n)])
        w=rec.verify(d);q=w['request']
        assert q['prior']==A.PINS[str(n)] and q['methods']==F.KEYS and q['fit']==[22,28] and q['images_generated']==0
        assert q['model']['stamp']==v['model'] and q['commit']==v['commit'] and q['positions']==(A.GRID*1000.).tolist()
        pts,k,e,_=A.load(n);ks,es=R.src.camera(n,SOURCES);np.testing.assert_allclose(es,e,atol=2.e-6,rtol=0.)
        data,depth[str(n)]=D.Q.referee(n,25)
        timing=table(d/'timing.csv');assert sum(int(x['forwards']) for x in timing)==len(pts)*8==w['samples']
        usage.append(dict(scan=n,seconds=w['seconds'],peak=w['peak'],forwards=w['samples'],max_warp=max(float(r['warp_error']) for r in timing)))
        saved={(int(r['task']),r['mode']):r for r in table(d/'estimates.csv')};assert len(saved)==len(pts)*len(F.KEYS)
        top={}
        for key in F.KEYS:
            best=sorted(range(len(pts)),key=lambda j:(-float(saved[j,key]['gap']),j))
            top[key]=set(best[:len(pts)//2])
        for j,pt in enumerate(pts):
            plane,ray=A.make(pt,e[1]);z,y=D.lookup(data,ks[1],es[1],plane)
            diff=(z[40]-y[40])*1000.;valid=int(y[40]>.1)
            errors=abs(diff+1000.*A.GRID*float(ray@es[1,:3,:3][2]));near=errors<=1.;far=errors>=6.
            before=obs[n,j];assert int(before['valid'])==valid
            if valid:assert abs(float(before['err25'])-abs(diff))<1.e-6
            with np.load(d/f't{j:02d}.npz',allow_pickle=False) as h:c=h['curves']
            i0,baseline=frozen[n,j]
            np.testing.assert_allclose(baseline,c[0],rtol=0.,atol=1.e-7);assert i0==c[0].argmax()
            for key,curve in zip(order,[None]+list(c)):
                if key=='K':idx=48;gap=0.;strong=0;coarse=1;margin=0.;test=0
                else:
                    h=saved[j,key];idx=int(curve.argmax());assert idx==int(h['index'])
                    away=abs(A.GRID-A.GRID[idx])>=.006-1.e-10
                    gap=float(curve[idx]-curve[away].max());assert abs(gap-float(h['gap']))<1.e-7
                    strong=int(j in top[key]);test=int(valid and near.any() and far.any())
                    coarse=int(curve[48]>curve[[0,24,72,96]].max())
                    margin=float(curve[near].max()-curve[far].max()) if test else 0.
                row=dict(scan=n,task=j,mode=key,valid=valid,visible=int(before['visible']),index=idx,err=float(errors[idx]) if valid else -1.,
                    delta=float(A.GRID[idx]*1000.),edge=int(idx in (0,96)),gap=gap,strong=strong,coarse=coarse,test=test,margin=margin)
                out.append(row)
        for key in order:summary.append(stats(n,key,[r for r in out if r['scan']==n and r['mode']==key]))
    assert len(out)==56*len(order)
    for key in order:
        g=[r for r in out if r['mode']==key];r=stats(0,key,g)
        if key in ('K','RGB','VAE','VAEshift','t261u1','t261u1shift') or key[-1] in '123':
            print('RESULT',key,*[r[k] for k in ('valid','within1','within5','centreSide','border','win','test','top5','visible5')],round(r['mean'],5),flush=True)
        summary.append(r)
    dest=rec.checked(rec.base(45)/'results'/'45B-featureread'/tag)
    req=dict(tag=tag,seal=seal,referee=depth,origin=OLD,prior=READ,**meta(__file__,F.__file__,A.__file__,D.__file__,D.Q.__file__))
    rec.put(dest/'request.json',req)
    files=[dest/'request.json']
    for name,rows in [('measurements',out),('summary',summary),('usage',usage)]:
        f=dest/(name+'.csv');rec.table(f,rows);files.append(f)
    rec.seal(dest,req,files,seconds=time.monotonic()-t0);rec.verify(dest,req)
    print('FEATURE_DIAG',rec.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--seal',required=True)
    a=p.parse_args();cv2.setNumThreads(1);run(a.tag,a.seal)
