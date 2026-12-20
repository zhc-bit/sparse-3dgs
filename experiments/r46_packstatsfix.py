"""46J: separate numerics at fixed geometry from cold pipeline reproducibility."""
from . import r46_packviewsfix as U,r46_packgeo as Mesh
from .r46_packviewsfix import F,P,H,G,rec,Path,table,mean,argparse,np
def geo(n,t,lock,obj):
    p=Mesh.root(t)/f'scan{n}/Native';q=rec.read(p/'ok.json')
    assert q['scan']==n and q['lock']==lock and q['key']=='Native'
    for f,h in q['files'].items():rec.match(p/f,h)
    assert rec.read(p/'lock.json',q['stamp'])['model']['source']==obj['files']['surface.ply']
    u=rec.read(p/'verified.json')['row']
    assert u['mesh']==obj['files']['surface.ply']['sha']
    v,=[x for x in rec.read(p/'region.json')['rows'] if x['zone']=='all']
    assert abs(float(v['cd'])-u['keep'])<1.e-8
    return v,rec.sha(p/'ok.json')
def select(z,n,**kw):
    y,=[x for x in z if int(x['scan'])==n and all(x[k]==str(v) for k,v in kw.items())]
    return y
def audit(t,g):
    tm=P.root(t,'time')/g;w=rec.verify(tm)['request'];j=w['seal']
    assert w['source']==P.RUN and w['tag']==t and w['device']==g
    cur=P.locked(t,j);summ=table(tm/'summary.csv');tr=table(tm/'all.csv')
    hp=H.root(F.ORIGINAL,'report')/g;pr=rec.verify(hp)['request'];prior=table(hp/'results.csv')
    h=pr['source'][g]['source'];base=H.locked(F.ORIGINAL,h)
    seal=dict(dense=rec.sha(hp/'verified.json'),time=rec.sha(tm/'verified.json'),denseLock=h,compactLock=j,scans={},refit={})
    for k,s in [('H',h),('J',j)]:
        p=P.root(t,'refit')/k/('card'+g);z=rec.verify(p)['request']
        assert z['source']==s and z['arm']==k and z['device']==g
        seal['refit'][k]=rec.sha(p/'verified.json')
    compact=[];differences=[];paired=[]
    for n in P.W.PART[g]:
        b=base[str(n)]['Native'];o=cur[str(n)]['Native'];r=select(prior,n)
        assert b['source']==o['source'] and b['hw']==o['hw'] and b['monitor']==r['monitor']
        assert o['gpu']==b['gpu']==g
        d=P.root(t,'read')/f'scan{n}';q=rec.verify(d)['request']
        assert q['reference']==b and q['model']==o and q['direct']==j and q['raw']==h
        assert q['paired']==[seal['refit'][k] for k in ('H','J')]
        assert q['earlier']==pr['source'][g]['scans'][str(n)]['views']
        scores=table(d/'summary.csv');pairs=table(d/'pairs.csv');err=table(d/'errors.csv')
        assert len(scores)==4 and len(err)==3 and len(pairs)==75
        assert len({x['camera'] for x in pairs})==25
        for i,k in enumerate(('H','J')):
            fit=F.place(n,t,k);rec.match(fit/'verified.json',q['fit'][i]);z=rec.verify(fit)['request']
            assert z['base']==(b if k=='H' else o)
            m=select(table(fit/'summary.csv'),n,arm=k);e=select(err,n,pair='Fixed'+k)
            allviews=[v for v in pairs if v['pair']=='Fixed'+k];assert len(allviews)==25
            for key in ('rgb','whole_psnr','fg_psnr','common_psnr','whole_ssim','fg_ssim','common_ssim'):
                assert abs(max(abs(float(x[key])) for x in allviews)-float(e[key]))<1.e-10
            for key in ('z','ids','alpha','byte_change','samples'):
                assert sum(int(x[key]) for x in allviews)==int(e[key])
            a=dict(scan=n,gpu=g,fixed=k,upper=float(m['worst']),over=int(m['over']),literal=int(m['literal']),
                source=float(m['source_rgb']),rgb=float(e['rgb']),primary=float(e['whole_psnr']),
                psnr=max(float(e[v+'_psnr']) for v in ('whole','fg','common')),
                ssim=max(float(e[v+'_ssim']) for v in ('whole','fg','common')),
                bytes_changed=int(e['byte_change']),channels=int(e['samples']),
                geom=int(e['z'])+int(e['ids'])+int(e['alpha']))
            a['passed']=int(a['upper']<=1.e-5 and a['over']==a['literal']==a['geom']==0 and
                            max(a['rgb'],a['source'])<=2.e-5 and a['psnr']<.0001)
            paired.append(a)
        grid,ms=geo(n,t,j,o)
        seal['scans'][str(n)]=dict(model=o['monitor'],mesh=ms,views=rec.sha(d/'verified.json'))
        first=select(tr,n,cold=1,warm=0)
        assert first['measured']==o['measured'] and first['field_sha']==o['files']['field.json']['sha']
        assert first['geometry']==o['geometry'] and first['mesh']==o['files']['surface.ply']['sha']
        unit=dict(scan=n,gpu=g,first=float(first['field']),first_grid=float(first['common']),
                first_peak=float(first['peak']),first_bytes=int(first['bytes']),dense_bytes=int(r['first_bytes']),
                saving=1.-int(first['bytes'])/int(r['first_bytes']),same_geo=int(o['geometry']==b['geometry']),
                same_mesh=int(first['mesh']==r['mesh']))
        for mode in ('cold','resident'):
            s=select(summ,n,mode=mode)
            for key in ('field','common','elapsed','peak','fit_s','sh_s','min_s','max_s','same_geo','same_model','same_mesh','same_front'):
                unit[mode+'_'+key]=float(s[key])
        u=select(scores,n,arm='J');v=select(scores,n,arm='H')
        for col,key in [('psnr','fg_psnr'),('ssim','fg_ssim'),('whole_psnr','whole_psnr'),('whole_ssim','whole_ssim'),
              ('common_psnr','common_psnr'),('L200','fg_L200'),('L5','fg_L5'),('miss','fg_miss_rate'),('hit5','fg_hit5')]:
            assert abs(float(v[key])-float(r[col]))<1.e-6
            unit[col]=float(u[key])
        for key in ('cd','mean','F1','F5'):unit[key]=float(grid[key])
        deltas=dict(scan=n,gpu=g)
        for key,x in unit.items():
            if key in ('scan','gpu','same_geo','same_mesh','dense_bytes','saving'):continue
            deltas[key]=x-float(r[key])
            assert np.isfinite(deltas[key])
        unit['passed']=int(abs(deltas['L200'])<=.025 and abs(deltas['psnr'])<=.01 and abs(deltas['cd'])<=.005)
        compact.append(unit);differences.append(deltas)
    return compact,differences,paired,seal
def run(t,g):
    results=[];diff=[];pairs=[];evidence={}
    for key in ('0','1') if g=='all' else (g,):
        a,b,c,h=audit(t,key);results+=a;diff+=b;pairs+=c;evidence[key]=h
    assert len(results)==len(diff)==(6 if g=='all' else 3) and len(pairs)==2*len(results)
    summary=lambda z:{k:mean(x[k] for x in z) for k in z[0] if k not in ('gpu','scan')}
    d=P.root(t,'report')/g
    req=dict(tag=t,device=g,source=evidence,num=[1.e-5,2.e-5,.0001],rebuild=[.025,.01,.005],
             **G.protocol(__file__,P.__file__,H.__file__,F.__file__,Mesh.__file__,U.__file__))
    files=[]
    for name,rows in [('compact',results),('vs_dense',diff),('fixed',pairs),('summary',[summary(results)]),('delta',[summary(diff)])]:
        p=d/(name+'.csv');rec.table(p,rows);files.append(p)
    rec.seal(d,req,files);rec.verify(d,req)
    print('PACK_REPORT',g,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--card',choices=('0','1','all'),required=True)
    a=p.parse_args();assert __debug__;run(a.tag,a.card)
