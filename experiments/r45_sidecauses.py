"""R45C9c. Post-seal error decomposition only. No retuning, selection or writes into the proposal tree."""
from . import r45_sideaudit as A
from .r45_sideaudit import U,S,C,R,D,L,rec,rk,Path,CAM,np,cv2,csv,argparse,time
from statistics import mean,median
import itertools
def table(p): 
    with p.open() as f:return list(csv.DictReader(f))
def testgate(plane,k,e,c,tx,x,y):
    # Match the real-image centre convention and the five-tap continuity rule used by D1b.
    pts=np.column_stack([x,y])
    z=plane[y,x].astype('f8')
    v=np.stack([plane[y+b,x+a] for a,b in ((0,0),(0,-1),(0,1),(-1,0),(1,0))],axis=1)
    good=(v.min(1)>200.)&((v.max(1)-v.min(1))<=6.)
    w=R.P.unproject(pts,z*.001,k,e)
    d=np.linalg.norm(w-c[tx],axis=1)
    same=(d+D.RADIUS<=D.f.RADIUS-1.e-7)&(z>200.)
    return z,good,same
def probe(n,t,depth,audit):
    a=S.link(n,t,'audit',audit);assert a['request']['inputs']==depth
    root=S.site(n,t,'audit');r=rk.arr(root/'rays.npz');g=C.read(n,t,depth)
    fields,pin=S.loadfields(n,t)
    assert pin==S.link(n,t,'depth')['request']['fields']
    rays=r['id'];tasks=r['task'];x,y=rays%1600,rays//1600%1200;donor=r['donor'];truth=r['observed_mm']
    N=len(x);assert len(np.unique(rays))==N and np.array_equal(donor,rays//1920000)
    assert np.all((x>=1)&(x<1599)&(y>=1)&(y<1199))
    rows=[];pairs=[];effects=[];err={};loss={}
    records=table(root/'fixed.csv');hits={}
    for key in C.MODES:
        valid=r[key]>10.;err[key]=np.where(valid,np.abs(r[key]-truth),np.inf);loss[key]=np.minimum(200.,err[key])
        smooth=np.zeros(N,bool);target=np.zeros(N,bool)
        for j,cam in enumerate(CAM):
            ix=donor==j
            if not ix.any() or cam not in g:continue
            f=fields[cam]
            plane=C.full(g[cam][key])*1000.
            z,smooth[ix],target[ix]=testgate(plane,f['sensor'].astype('f4'),f['e'].astype('f4'),f['centres'],tasks[ix],x[ix],y[ix])
            assert np.max(np.abs(z-r[key][ix]))<.001
        row,=[z for z in records if z['model']==key and z['part']=='all']
        counts=dict(smooth=smooth,inside=target,proposal=smooth&target,hit5=err[key]<=5,hit20=err[key]<=20,h3=err[key]<=3,
            early20=valid&(r[key]<truth-20),late20=valid&(r[key]>truth+20),missing=~valid,pass5=(err[key]<=5)&smooth&target)
        assert counts['hit5'].sum()==int(row['hit5']) and abs(loss[key].sum()-float(row['cost']))<1.e-6
        hits[key]=counts['hit5']
        assert (counts['missing']|counts['early20']|counts['late20']|counts['hit20']).all()
        u=dict(scan=n,model=key,n=N,ntasks=len(np.unique(tasks)),
               L200=loss[key].mean(),acc5=hits[key].mean(),taskL=mean(loss[key][tasks==j].mean() for j in np.unique(tasks)),
               taskAcc5=mean(hits[key][tasks==j].mean() for j in np.unique(tasks)))
        for name,mask in counts.items():
            u[name]=int(mask.sum());u[name+'Tasks']=len(np.unique(tasks[mask]))
        rows.append(u)
    for k in ('DecLayer','ReplayLayer','DA3Layer','ShiftLayer'):
        name=k[:-5]
        signals={p:np.full(N,-1.,'f8') for p in ('distance','Mass','Sigma')}
        for j,cam in enumerate(CAM):
            sel=donor==j
            if not sel.any() or cam not in g:continue
            m=g[cam];u,v=m['coords'].T
            for p in signals:
                field=np.zeros((504,672),'f4');field[v,u]=m[p if p=='distance' else name+p]
                signals[p][sel]=C.full(field)[y[sel],x[sel]]
        for signal,z in signals.items():
            ok=z>=0.
            if not ok.any():continue
            q=np.median(z[ok])
            for kind,a in [('low',ok&(z<=q)),('high',ok&(z>q))]:
                if not a.any():continue
                local=name+'Local';ref=name+'Global'
                effects.append(dict(scan=n,arm=k,signal=signal,part=kind,total=int(a.sum()),cut=q,
                    value=z[a].mean(),hit5=int(hits[k][a].sum()),L200=loss[k][a].mean(),
                    vsLocal=(loss[k][a]-loss[local][a]).mean(),vsGlobal=(loss[k][a]-loss[ref][a]).mean(),
                    correction=np.abs(r[k][a]-r[local][a]).mean()))
    for key in C.MODES:
        if key=='DecLayer':continue
        a=hits['DecLayer'];b=hits[key]
        paired=loss['DecLayer']-loss[key]
        u=dict(scan=n,base=key,total=N,add=int((a&~b).sum()),lose=int((b&~a).sum()),
               L200=float(paired.mean()),acc5=(int(a.sum())-int(b.sum()))/N)
        u['both']=int(u['acc5']>0. and u['L200']<0.)
        pairs.append(u)
    return rows,pairs,effects
def main(t):
    start=time.monotonic();cv2.setNumThreads(1)
    book,lock=U.previous(t,'audit');veto,z=U.previous(t,'veto');query,q=U.previous(t,'query');depth,p=U.previous(t,'depth')
    assert (book['previous'],veto['previous'],query['previous'])==(z,q,p)
    assert len(set(depth['noise']))==len(depth['noise'])
    rows=[];pairs=[];effects=[];times=[];receipts={}
    for n in rec.DEV:
        r,c,y=probe(n,t,p,book['pins'][str(n)])
        rows+=r;pairs+=c;effects+=y
        for stage in ('fields','prior','sample','depth','query','veto','audit'):
            a=S.link(n,t,stage);d=S.site(n,t,stage);pin=rec.sha(d/'verified.json')
            receipts[f'{n}-{stage}']=pin
            times.append(dict(scan=n,stage=stage,time=a['seconds'],peak=a.get('peak',0)/1048576,sha=pin))
    common=[r for r in table(U.book(t,'audit')/'common.csv') if r['part']=='all']
    meanrows=[];pairmeans=[]
    for k in C.MODES:
        v=[x for x in rows if x['model']==k];assert len(v)==4
        a,=[r for r in common if r['model']==k]
        agg={'model':k}
        for name in v[0]:
            if name not in ('scan','model'):agg[name]=(mean if name in ('L200','acc5','taskAcc5','taskL') else sum)(x[name] for x in v)
        assert agg['n']==2625 and int(a['hit5'])==agg['hit5']
        for key in ('acc5','L200'):assert abs(agg[key]-float(a[key]))<1.e-8
        meanrows.append(agg)
        if k=='DecLayer':continue
        y=[r for r in pairs if r['base']==k]
        result=dict(base=k,add=sum(u['add'] for u in y),lose=sum(u['lose'] for u in y),
           d_L200=mean(x['L200'] for x in y),d_acc5=mean(x['acc5'] for x in y),
           scenes=sum(x['both'] for x in y),best3=min(mean(x['L200'] for x in y if x!=a) for a in y),
           worst3=max(mean(x['L200'] for x in y if x!=a) for a in y),
           worst3acc=min(mean(x['acc5'] for x in y if x!=a) for a in y))
        result['pass']=int(result['d_L200']<0 and result['d_acc5']>0 and result['scenes']>=3)
        pairmeans.append(result)
    ok=[x['pass'] for x in pairmeans if x['base'] in ('DecLocal','DA3Layer','ShiftLayer')]
    assert len(ok)==3
    d=S.base(t,'reads')/'explain1'
    req=dict(tag=t,prior=lock,chain=receipts,models=list(C.MODES),
             **S.meta(__file__,S.__file__,U.__file__,A.__file__,D.__file__,C.__file__))
    files=[]
    for name,tab in [('scene',rows),('paired',pairs),('diagnostics',effects),('stages',times),('all',meanrows),('comparison',pairmeans)]:
        f=d/(name+'.csv');rec.table(f,tab);files.append(f)
    rec.seal(d,req,files,read_test=all(ok),seconds=time.monotonic()-start);rec.verify(d,req)
    print('C9_READS',sum(ok),len(depth['noise']),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--tag',required=True)
    assert __debug__;main(parser.parse_args().tag)
