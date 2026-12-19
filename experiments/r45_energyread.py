"""Read independent central depth and withheld pixels after R45B1 is sealed."""
from . import r45_energy as E,r45_peakread as D
from .r45_realfeature import M,P,R,A,rec,SOURCES,path,meta,np,cv2,argparse
import csv,time
def run(tag,seal):
    st=time.monotonic();p=E.registry(tag);rec.match(p/'verified.json',seal)
    v=rec.verify(p)['request'];assert v['count']==4480
    rows=[];show=[];prov={}
    for n in rec.DEV:
        w=E.where(n,tag);rec.match(w/'verified.json',v['stamps'][str(n)])
        h=rec.verify(w);q=h['request']
        assert q['prior']==A.PINS[str(n)] and q['commit']==v['commit'] and q['offsets']==E.STEPS.tolist()
        assert q['generated']==0 and h['samples']==80*h['count']//(3*len(E.KIND))
        saved=list(csv.DictReader(open(w/'predictions.csv')))
        logs=list(csv.DictReader(open(w/'profiling.csv')))
        pts,k,e,im,proof=E.get(n);ks,es=R.src.camera(n,SOURCES);truth,prov[str(n)]=D.Q.referee(n,25)
        assert len(pts)==len(logs) and len(saved)==len(pts)*3*len(E.KIND)
        for j,pt in enumerate(pts):
            bg,pair,warp,coord=E.library(j,pt,k,e,im,proof)
            assert M.sha(pair)==logs[j]['pair'] and M.sha(bg)==logs[j]['scene'] and coord==logs[j]['coord']
            img=im[1];r=proof[j,25];ref=E.patch(img,(int(r['x']),int(r['y'])));assert M.sha(ref)==r['gt']
            target=ref[E.SL,E.SL].astype('f4')/127.5-1.
            photom=np.abs(pair-target).mean((2,3,4))
            plane,ray=A.make(pt,e[1]);z,y=D.lookup(truth,ks[1],es[1],plane);assert y[40]>.1
            diff=(z[40]-y[40])*1000.+E.STEPS*float(ray@es[1,:3,:3][2]);err=abs(diff)
            assert err.min()<6. and err.max()>6.
            with np.load(w/f'e{j:02d}.npz',allow_pickle=False) as f:cost=f['cost']
            result=E.entries(n,j,cost);subset=saved[j*len(result):(j+1)*len(result)]
            for x,u in zip(result,subset):
                key=x['side'];idx=x['choice']
                assert x['mode']==u['mode'] and x['side']==u['side'] and idx==int(u['choice']) and int(u['task'])==j
                for t in range(5):assert abs(x['cost'+str(t)]-float(u['cost'+str(t)]))<1.e-7
            for key,pixels in [('left',photom[0]),('right',photom[1]),('both',photom.mean(0))]:
                # Provide depth and photo residuals independently of the estimates.
                for i,(a,b,c) in enumerate(zip(E.STEPS,diff,pixels)):
                    rows.append(dict(scan=n,task=j,side=key,index=i,offset=a,delta=b,absolute=abs(b),mae255=float(c)*127.5))
                for u in [x for x in result if x['side']==key]:
                    idx=u['choice'];i=int(err.argmin())
                    costs=np.array([u['cost'+str(z)] for z in range(5)])
                    show.append(dict(scan=n,task=j,mode=u['mode'],side=key,origin=int(idx==2),best=int(idx==i),
                        d5=int(err[idx]<=5.),d1=int(err[idx]<=1.),error=float(err[idx]),far=int(err[idx]>=6.),
                        wins=int((costs[i]<costs[err>=6.]).sum()),pairs=int((err>=6.).sum()),
                        mae255=float(pixels[idx])*127.5,tie=u['tie']))
        print('CHECKED',n,len(pts),h['samples'],h['peak'],round(h['seconds'],2),flush=True)
    dest=rec.checked(rec.base(45)/'results'/'45B-energyread'/tag)
    req=dict(tag=tag,seal=seal,referee=prov,**meta(__file__,D.__file__,E.__file__,D.Q.__file__,A.__file__))
    rec.put(dest/'request.json',req);rec.table(dest/'depth.csv',rows);rec.table(dest/'scores.csv',show)
    rec.seal(dest,req,[dest/x for x in ('depth.csv','scores.csv','request.json')],seconds=time.monotonic()-st)
    rec.verify(dest,req)
    for key in E.KIND:
        g=[x for x in show if x['side']=='both' and x['mode']==key];assert len(g)==56
        print('TEST',key,*[sum(w[k] for w in g) for k in ['origin','best','d1','d5','far','wins','pairs','tie']],
            *[round(np.mean([w[k] for w in g]),4) for k in ['error','mae255']],flush=True)
    print('ENERGY_DIAG',rec.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);ap.add_argument('--seal',required=True)
    a=ap.parse_args();cv2.setNumThreads(1);run(a.tag,a.seal)
