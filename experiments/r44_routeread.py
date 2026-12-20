"""44G8. Decompose misses after verifying a source-only readout contract. Four development scans."""
from . import r44_route as D,r44_comparecap as X
from .r44_route import U,T,A,G,B,R,L,rk,rec,np,sh,torch,Path,gc,argparse,DEV
from .r44_comparecap import N,mean
import math
def contract(t,h):
    f=D.base(t)/'sealed';rec.match(f/'verified.json',h);req=rec.verify(f)['request']
    assert tuple(req['cameras'])==D.IDS==N.COMMON and req['methods']==list(D.POLICIES)
    assert req['tag']==t and req['cap']==D.CAP==X.X.PIN
    for name,pin in req['code'].items():rec.match(Path(__file__).parent/name,pin)
    src=A.table(f/'readout.csv');assert len(src)==len(DEV)*21
    return {(int(r['scan']),int(r['camera'])):r for r in src}
def regions(n,i,k,f,m,z,black,r,e,b,im,y,fg):
    a=k['alpha'];live=fg&(y>0);lit=im.amax(-1)>10./255.
    low=m&(a>0.);empty=m&~low
    sets={'All':torch.ones_like(m),'Hit':~m,'Miss':m,'Positive':low,'None':empty,'LowFail':low&~r,
          'R':r,'E':e,'B':b,'BhasR':b&r,'Bzero':b&empty,'OnlyR':r&~b,'OnlyB':b&~r,
          'BothEB':e&b,'Neither':m&~e&~b,'NeitherRaw':m&~r&~b}
    # One array of integers, split by state without treating black as a depth label.
    code=black.long()+2*lit.long()+4*fg.long()+8*live.long()
    keys=['raw','black','black_lit','fg','fgblack','fgblack_lit','valid','checkedblack','checkedblack_lit']
    w=torch.arange(16,device=black.device)
    basis=torch.stack([w>=0,(w&1)>0,(w&3)==3,(w&4)>0,(w&5)==5,(w&7)==7,
                       (w&8)>0,(w&9)==9,(w&11)==11],1).int()
    assert tuple(basis.shape)==(16,len(keys))
    rows=[]
    for group,mask in sets.items():
        bins=torch.bincount(code[mask],minlength=16)
        vals=(bins[:,None]*basis).sum(0).tolist()
        rows.append(dict(scan=n,camera=i,category=group,**dict(zip(keys,vals))))
    return rows
def classify(p):
    z=p['zone'];r=p['r'];b=p['b'];y=p['y'].astype('f8')
    m=len(z);one=np.ones(m,bool)
    assert np.all(z<6) and np.all(y>0.)
    same=(z>=3);blocked=z==2;outside=z==0;unmapped=z==1
    er=abs(p['Rz'].astype('f8')*1000.-y);eb=abs(p['Bz'].astype('f8')*1000.-y)
    ro=r&(er<=5.);bo=b&(eb<=5.)
    masks=dict(total=one,noAlpha=~p['alpha'],visible=same,strict=blocked,outside=outside,uncertain=unmapped,
               litBlack=p['dark']&p['lit'],rb=r&b,badR=r&(er>20.),badB=b&(eb>20.),
               rightR=ro,rightB=bo)
    sections={}
    for name,use in [('R',r),('E',p['e'])]:
        ok=use&ro;agree=use&b
        states=dict(Ronly=ok&~bo,Bonly=bo&~ok,both=ok&bo,unsolved=~ok&~bo)
        assert np.all(sum(v.astype('i1') for v in states.values())==1)
        left=~(ok|(~use&bo));chosen=use|b
        mismatch=agree&(abs(p['Rz'].astype('f8')-p['Bz'].astype('f8'))>.005)
        states.update(read=use,geo=b,overlap=agree,disagree=mismatch,readHit=ok,geoHit=bo,
                      hiddenB=bo&blocked,hiddenR=ok&blocked,geoLost=bo&use&~ok,readLost=ok&b&~bo,
                      wrongBoth=agree&~ok&~bo,after=left,noAction=~chosen,activeWrong=chosen&left)
        for k,v in states.items():sections[name+k]=v
    return masks,sections
def parts(n,i,p):
    m,s=classify(p);out=[]
    for key,a in dict(All=m['total'],Dark=m['litBlack'],Alpha=~m['noAlpha'],Empty=m['noAlpha']).items():
        for k,group in dict(All=m['total'],**s).items():
            here=a&group
            out.append(dict(scan=n,camera=i,scope=key,state=k,**{label:int((here&v).sum()) for label,v in m.items()}))
    return out
def control(n,i,m,src,mid,sign,y,zone,fg,p):
    idx=p['pixel'];rows=[];valid=fg&(y>0)
    for name in ('NativeCheck','DepthCheck'):
        key='Mid'+name;d=src[key][0];ref=rk.arr(d/f'v{i:02d}'/'events.npz')
        test=X.decode(ref,mid);assert (R.digest(test['z']),R.digest(test['id']))==sign[key,i][:2]
        added=(test['id']>=0)&(mid['id']<0)
        # Only count the committed member of the extra layer.
        actual=torch.zeros_like(m);px=ref['pixel'][ref['task']>=0].astype('i8')
        actual.view(-1)[torch.as_tensor(px,device=m.device)]=True
        on=actual&m&added
        err=(test['z'].double()*1000.-y.double()).abs()
        get=lambda a:sh.numpy(a).reshape(-1)[idx]
        used=get(on);correct=get(on&(err<=5.));bad=get(on&(err>20.))
        p[key]=used;p[key+'Ok']=correct;p[key+'Bad']=bad
        _,s=classify(p);hidden=p['zone']==2
        rows.append(dict(scan=n,camera=i,arm=key,changed=len(ref['pixel']),named=len(px),new=int(added.sum()),
             off=int((on&~fg).sum()),unknown=int((on&fg&~valid).sum()),used=int(used.sum()),good=int(correct.sum()),
             gross=int(bad.sum()),strict=int((correct&hidden).sum()),strictBad=int((bad&hidden).sum()),
             independentR=int((correct&s['Rafter']).sum()),independentE=int((correct&s['Eafter']).sum()),
             strictR=int((correct&hidden&s['Rafter']).sum()),strictE=int((correct&hidden&s['Eafter']).sum()),
             onlyNoAlpha=int((correct&~p['alpha']).sum()),noRead=int((correct&s['RnoAction']).sum())))
    return rows
def score(n,i,k,mid,alt,miss,black,route,im,y,fg,old):
    crop=fg&(y>0);bright=im.amax(-1)>10./255.
    blacklegit=black&miss&crop&bright
    zones=[]
    def calc(name,z,rgb,s):
        err=(z.double()*1000.-y.double()).abs()
        e=torch.where(z>0,err,torch.full_like(err,1.e9))
        vals=e[crop];loss=(rgb.clamp(0.,1.)-im).square().mean(-1).double()
        ps=lambda d:-10.*math.log10(d)
        hit=(z>0)&miss
        q=dict(scan=n,camera=i,arm=name,n=len(vals),raw=int(hit.sum()),valid=int((hit&crop).sum()),
               off=int((hit&~fg).sum()),unknown=int((hit&fg&~crop).sum()),
               good=int((hit&crop&(e<=5.)).sum()),gross=int((hit&crop&(e>20.)).sum()),
               early=int((hit&crop&(z.double()*1000.<y-20.)).sum()),
               miss=int((z[crop]<=0.).sum()),within5=int((vals<=5.).sum()),
               L5=float(vals.clamp_max(5.).mean()),L200=float(vals.clamp_max(200.).mean()),
               psnr=ps(float(loss[fg].mean())),whole=ps(float(loss.mean())),mse=float(loss.mean()),
               lost=int(((k['z']>0)&((k['z'].double()*1000.-y.double()).abs()<=5.)&(e>5.)&crop).sum()),
               blackTarget=int(blacklegit.sum()),stillDark=int(((rgb.amax(-1)<=1./255.)&blacklegit).sum()),
               targetMSE=float(loss[blacklegit].sum()),blackCorrect=int((blacklegit&(e<=5.)).sum()))
        assert q['valid']+q['off']+q['unknown']==q['raw']
        if name in ('Full','Mid'):
            status=[q[x] for x in ('L5','L200','miss','within5','n')]
            assert max(abs(x-y0) for x,y0 in zip(status,old[name,i]))<1.e-5
        else:
            assert q['lost']==0 and q['raw']==int((s!=0).sum())
        zones.append(q)
    calc('Full',k['z'],k['rgb'],None);calc('Mid',mid['z'],mid['rgb'],None)
    for name,s in route.items():
        u=s==1;b=s==2
        z=torch.where(u,alt['z'],torch.where(b,mid['z'],k['z']))
        rgb=torch.where(u[...,None],alt['rgb'],torch.where(b[...,None],mid['rgb'],k['rgb']))
        calc(name,z,rgb,s)
    return zones
@torch.no_grad()
def run(t,h,out):
    sealed=contract(t,h);p=D.base(t)/out;st=R.now()
    pins={};allrows={x:[] for x in ('totals','decisions','controls','states')}
    for n in DEV:
        setup=D.init(n,t);src,cert,sign,old=X.source(n)
        target=N.target(DEV);assert N.ready(DEV)==rec.read(target/'eligibility.json')
        bank,_,_,sig=N.bank34(n,DEV,target);zones=N.geo.Zones(n)
        req=dict(scan=n,signature=sig,prior=cert,masks=zones.hashes,tag=t,seal=h,out=out,
                 **R.meta(__file__,D.__file__,X.__file__,N.__file__,N.geo.__file__))
        d=p/f'scan{n}'
        if not (d/'verified.json').exists():
            rec.put(d/'request.json',req);files=[d/'request.json'];rows={key:[] for key in allrows}
            start=R.now();torch.cuda.reset_peak_memory_stats();count=0
            for i,ki,ei,im,y,sets in bank:
                if i not in D.IDS:continue
                v=setup[-1][i];assert np.array_equal(ki,v.k) and np.array_equal(ei,v.e)
                row,pack=D.flow(n,i,setup);assert {k:str(z) for k,z in row.items()}==sealed[n,i]
                k,mid,alt,m,black,route=pack
                assert tuple(row['Mid'+f] for f in ('z','id','alpha','rgb'))==sign['Mid',i]
                fg=sets['fg'][0];valid=fg&(y>0);inside=valid&m
                inds=torch.where(inside.flatten())[0]
                code=zones.camera(ki,ei,y.double(),inside)%8
                assert len(inds)==len(code)
                read=route['R']>0;entry=route['E']>0;b=route['B']>0
                at=lambda x:sh.numpy(x[inside])
                p0=dict(pixel=sh.numpy(inds.int()),zone=sh.numpy(code),r=at(read),e=at(entry),b=at(b),
                        alpha=at(k['alpha']>0.),lit=at(im.amax(-1)>10./255.),dark=at(black),
                        y=at(y),Rz=at(alt['z']),Bz=at(mid['z']))
                rows['controls']+=control(n,i,m,src,mid,sign,y,code,fg,p0)
                rows['totals']+=regions(n,i,k,fg,m,code,black,read,entry,b,im,y,fg)
                rows['decisions']+=score(n,i,k,mid,alt,m,black,route,im,y,fg,old)
                rows['states']+=parts(n,i,p0)
                for key in ('R','E'):
                    rank=next(x for x in rows['decisions'][-9:] if x['arm']==key+'B')
                    fix=next(x for x in rows['states'] if x['scope']=='All' and x['state']==key+'after' and x['camera']==i)
                    assert rank['good']+fix['total']==len(inds)
                f=d/f'v{i:02d}.npz';rk.pack(f,**p0);assert L.digest(p0)==L.digest(rk.arr(f));files.append(f)
                count+=1
                if count%7==0:print('ROUTE_CHECK',n,count,flush=True)
            assert count==21
            for name,r in rows.items():
                f=d/(name+'.csv');rec.table(f,r);files.append(f)
            rec.seal(d,req,files,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
        rec.verify(d,req);pins[str(n)]=rec.sha(d/'verified.json')
        for name in allrows:allrows[name]+=A.table(d/(name+'.csv'))
        del setup,bank,zones;gc.collect();torch.cuda.empty_cache()
    d=p/'all';files=[]
    for name,r in allrows.items():
        path=d/(name+'.csv');rec.table(path,r);files.append(path)
    rec.seal(d,dict(tag=t,seal=h,out=out,pins=pins,**R.meta(__file__,D.__file__,X.__file__)),files,seconds=R.now()-st)
    rec.verify(d);print('ROUTE_REPORT',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('seal');p.add_argument('out')
    a=p.parse_args();assert __debug__ and a.out.isalnum();R.setup();R.renderer.check_id();run(a.tag,a.seal,a.out)
