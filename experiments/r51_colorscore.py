"""Post-seal 51D optical invariance and radiance audit.
Keep raw-vs-raw and per-Gaussian clipped-vs-clipped separately.
The original r51_light.center_cuda mixed those domains. Do not use it.
"""
from r51_light import *
import r51_light as L, r48_depth as D
from statistics import mean
PROGRAM=sha(Path(__file__).resolve())
BASE=J/'reports/51D'
def loadpair(d,a,p):
    obj=M.fetched(p,a['model'])
    fields={t:sh.tensors(sh.read(d/(t+'.npz'),obj.geo)) for t in ('JSH0','JSH1','JSH3','HSH3')}
    for f in fields.values():assert all(torch.equal(f[t],obj.geo[t]) for t in sh.GEOMETRY)
    direct={t:compact_file(d/(t+'.bin'),obj.geo) for t in ('Jdirect','Hdirect')}
    direct['frozen']=obj
    return fields,direct
def compare(n,fields,direct):
    rows=[]
    gen=torch.Generator(device='cuda').manual_seed(510400+n)
    xyz=direct['frozen'].geo['xyz']
    for i in range(4):torch.randn(len(xyz),3,generator=gen,device='cuda')
    cc=direct['frozen'].params[-1]
    for j in range(7):
        cen=cc[j] if j<3 else cc.mean(0)+torch.nn.functional.normalize(torch.randn(3,device='cuda',generator=gen),dim=0)*.25
        v=torch.nn.functional.normalize(cen[None]-xyz,dim=-1)
        for t,obj in direct.items():
            a=sh.raw(fields['HSH3' if t=='Hdirect' else 'JSH3'],v)
            with M.strict():b=obj.run(cen.contiguous())
            raw=numdiff(a,b);clipped=numdiff(a.clamp(0,1),b.clamp(0,1))
            rows.append(dict(scan=n,arm=t,i=j,test='source' if j<3 else 'random',**raw,clip=clipped['worst'],mixed=numdiff(a.clamp(0,1),b)['worst']))
    return rows
def run(n,d,a,p,req,out):
    if (out/'verified.json').exists():R.verify(out,req);return
    R.put(out/'request.json',req)
    fields,direct=loadpair(d,a,p);pairs=[('JSH3','Jdirect'),('HSH3','Hdirect'),('JSH3','frozen')]
    ticks=compare(n,fields,direct);old=D.table(d/'random.csv')
    for arm in ('J','H'):
        new=[x for x in ticks if x['test']=='random' and x['arm']==arm+'direct']
        last=[x for x in old if x['arm']==arm and x['test']=='random_center_cuda']
        assert len(new)==len(last)==4 and all(x['mixed']==float(y['worst']) for x,y in zip(new,last))
        print('CUDA_RGB',n,arm,max(x['worst'] for x in new),max(x['clip'] for x in new),max(x['mixed'] for x in new),flush=True)
    R.table(out/'raw.csv',ticks)
    bank,truth=E.A.E.bank(n);assert len(bank)==25
    rows=[];photo=[];test=[];source=[];t0=sync()
    def renders(view):
        refs={t:eng.render(f,view) for t,f in fields.items()}
        refs.update({t:D.render(f,view) for t,f in direct.items()})
        assert all(torch.equal(f[k0],refs['frozen'][k0]) for f in refs.values() for k0 in ('id','z','alpha'))
        return refs
    trip,w,_=B.inputs(n)
    for j,e in enumerate(w['E']):
        for kv,h,wid in [(trip[0][j],1200,1600),(w['K'][j],504,672)]:
            view=eng.P.View('score',kv,e,h,wid,'readout',-1)
            r=renders(view)
            for x,y in pairs:source.append(dict(scan=n,camera=j,h=h,base=x,arm=y,z=V.msha(r[x]['z']),alpha=V.msha(r[x]['alpha']),id=V.msha(r[x]['id']),**numdiff(r[x]['rgb'],r[y]['rgb'])))
    for idx,(v,kv,e,im,y,s) in enumerate(bank):
        view=eng.P.View('score',kv,e,1200,1600,'readout',-1);r=renders(view)
        by={}
        for t,f in r.items():
            rows.append(dict(scan=n,camera=v,arm=t,**{k:V.msha(f[k]) for k in ('id','z','alpha','rgb')}))
            u=V.measure(n,t,v,0.,f['rgb'],f['z'],f['alpha'],im,y,s)
            by[t]={z['part']:z for z in u}
            for z in u:photo.append(dict(z,method=t))
        for x,q in pairs:
            diff=numdiff(r[x]['rgb'],r[q]['rgb'])
            for part in ['whole','fg']:
                l=by[x][part];m=by[q][part]
                assert all(l[c]==m[c] for c in ['L200','miss','within5','n'])
                for c in ['psnr','ssim']:diff[part+'_'+c]=m[c]-l[c]
            test.append(dict(scan=n,camera=v,base=x,arm=q,**diff))
        if idx in (0,9,19,24):print('COLOR',n,idx+1,round(sync()-t0,2),flush=True)
    for name,r in [('views',rows),('photo',photo),('difference',test),('source',source)]:R.table(out/(name+'.csv'),r)
    R.seal(out,req,B.allfiles(out),targets=truth);R.verify(out,req)
@torch.no_grad()
def allscans(group):
    eng.setup();torch.set_num_threads(2);k.precise();k.reset39()
    pin,pack=E.records(J/'results/48B',group,['111']);proof={}
    q=OUT/(group+'-sealed.json');lock=read(q);dst=BASE/group
    totals={t:[] for t in ('cost','bound','random','views','photo','difference','source','raw')}
    for n in sets[group]:
        a,p=pack['111'][n];d=OUT/f'scan{n}';R.match(d/'verified.json',lock[str(n)]);R.verify(d)
        req=dict(source=pin,build=sha(q),artifact=lock[str(n)],model=a,program=PROGRAM,fit=L.VERSION,n=n)
        out=dst/f'scan{n}';run(n,d,a,p,req,out);proof[str(n)]=sha(out/'verified.json');gc.collect();torch.cuda.empty_cache()
        for key,items in totals.items():items.extend(D.table((d if key in ('cost','bound','random') else out)/(key+'.csv')))
    for key,items in totals.items():R.table(dst/(key+'.csv'),items)
    for t in ('Jdirect','Hdirect','frozen'):
        z=[x for x in totals['difference'] if x['arm']==t];assert len(z)==len(sets[group])*25
        print('RGB_COMP',group,t,max(float(x['worst']) for x in z),sum(int(x['bytes_diff']) for x in z),sum(int(x['num']) for x in z),
            *[max(abs(float(x[q])) for x in z) for q in ('whole_psnr','whole_ssim','fg_psnr','fg_ssim')],flush=True)
    for t in dict.fromkeys(x['method'] for x in totals['photo']):
        print('RGB_Q',group,t,*[round(mean(float(x[q]) for x in totals['photo'] if x['method']==t and x['part']==part),8) for part in ['whole','fg'] for q in ['psnr','ssim']],flush=True)
    R.seal(dst,dict(group=group,source=sha(q),proof=proof,program=PROGRAM),sorted(dst.glob('*.csv')));R.verify(dst)
    print('RGB_PROOF',group,sha(dst/'verified.json'),flush=True)
if __name__=='__main__':allscans(sys.argv[1])
