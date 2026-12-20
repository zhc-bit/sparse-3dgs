"""46H pair timing medians and same-model quality; all comparisons use seen scenes."""
from . import r46_onceviews as U,r46_oncegeo as H,r46_rebuilt as D3
from .r46_onceviews import D,F,K,A,R,G,rec,sh,k,SIX,np,torch,Path,argparse,V,csv,mean,table
COLD='b1640ba51b4769f8b3b07fc02d445e1031428d783ceab8f112899cf01e067c8c'
PIN='088302cc6f7d682f6177b3e555ec9e4744610ef3542450195b531e67cfcd3641'
def prior():
    p=D3.root('cold2','report');rec.match(p/'verified.json',PIN)
    q=rec.verify(p)['request'];assert q['seal']==COLD and q['scans']==list(SIX)
    d=table(p/'primary.csv');assert len(d)==36
    return {(int(r['scan']),r['arm']):r for r in d}
def geometry(n,t,tag,entry):
    p=H.root(t)/f'scan{n}/Native'
    q=rec.read(p/'ok.json');assert q['scan']==n and q['lock']==tag and q['key']=='Native'
    for f,h in q['files'].items():rec.match(p/f,h)
    assert rec.read(p/'lock.json',q['stamp'])['model']['source']==entry['files']['surface.ply']
    v=rec.read(p/'verified.json')['row']
    assert v['mesh']==entry['files']['surface.ply']['sha']
    z,=[r for r in rec.read(p/'region.json')['rows'] if r['zone']=='all']
    assert abs(float(z['cd'])-v['keep'])<1.e-8
    return z,rec.sha(p/'ok.json')
def group(g,t,base):
    p=D.root(t,'time')/g;locked=rec.verify(p)['request'];h=locked['seal']
    models=D.locked(t,h);summary=table(p/'summary.csv');full=table(p/'all.csv')
    proof=dict(source=h,timing=rec.sha(p/'verified.json'),scans={})
    cross=D.root(t,'refit')/('card'+g);v=rec.verify(cross)['request']
    assert v['source']==h and v['device']==g;proof['refit']=rec.sha(cross/'verified.json')
    allrows=[];arms=[];times=[]
    for n in D.W.PART[g]:
        a=models[str(n)]['Native']
        geo,pin=geometry(n,t,h,a)
        refit=cross.parent/f'scan{n}';rec.match(refit/'verified.json',v['scans'][str(n)])
        x=rec.verify(refit);assert x['request']['base']==a
        p0=D.root(t,'read')/f'scan{n}';m=rec.verify(p0)['request']
        assert m['model']==a and m['source']==h and m['refit']==proof['refit']
        proof['scans'][str(n)]=dict(model=a['monitor'],mesh=pin,views=rec.sha(p0/'verified.json'))
        rows=table(p0/'summary.csv');pix=table(p0/'pixels.csv')
        assert len(rows)==12 and len(pix)==25
        r0,=[r for r in full if int(r['scan'])==n and r['cold']=='1' and r['warm']=='0']
        assert r0['measured']==a['measured'] and r0['field_sha']==a['files']['field.npz']['sha']
        u=base[n,'Native'];o=base[n,'M0']
        r=dict(scan=n,gpu=g,monitor=a['monitor'],field_sha=r0['field_sha'],mesh=r0['mesh'],first=float(r0['field']),
              first_grid=float(r0['common']),first_wall=float(r0['elapsed']),first_peak=float(r0['peak']),
              first_bytes=int(r0['bytes']),exact_front=int(x['request']['train']['same_estimate']),
              coef_max=max(float(z['max']) for z in table(refit/'coeff.csv')),
              source_max=max(float(z['max']) for z in table(refit/'pixels.csv')),
              pixel_max=max(float(z['rgb_max']) for z in pix),identical=sum(int(z['identical']) for z in pix),
              byte_diff=sum(int(z['bytes_changed']) for z in pix))
        for state in ('cold','resident'):
            stat,=[z for z in summary if int(z['scan'])==n and z['mode']==state]
            for key in ('field','common','elapsed','peak','fit_s','sh_s','min_s','max_s','same_front','same_model','same_geo','same_mesh'):
                r[state+'_'+key]=float(stat[key])
        sc={(z['arm'],z['part']):z for z in rows};assert len(sc)==12
        for arm in U.ARMS:
            fg,w,c=[sc[arm,j] for j in ('fg','whole','common')]
            m=dict(scan=n,arm=arm,L200=float(fg['L200']),L5=float(fg['L5']),psnr=float(fg['psnr']),
                ssim=float(fg['ssim']),miss=float(fg['miss_rate']),hit5=float(fg['hit5']),
                whole_psnr=float(w['psnr']),whole_ssim=float(w['ssim']),common_psnr=float(c['psnr']))
            assert all(np.isfinite(z) for key,z in m.items() if key!='arm')
            arms.append(m)
            if arm=='Once':r.update({k:v for k,v in m.items() if k not in ('scan','arm')})
            else:
                for k in ('psnr','whole_psnr','whole_ssim','ssim','common_psnr','L200'):r['vs_'+arm+'_'+k]=r[k]-m[k]
        r.update(cd=float(geo['cd']),F5=float(geo['F5']),F1=float(geo['F1']),mean=float(geo['mean']))
        r['cold_ratio']=float(o['seconds_field'])/r['first']
        for col,ref in [('Native',u),('M0',o)]:
            for j in ('cd','F5','L200','psnr','whole_psnr'):r['vs_'+col+'_'+j]=r[j]-float(ref[j])
        r['vs_History_cd']=r['cd']-float(u['old_cd'])
        r.update(pass_L=int(abs(r['vs_History_L200'])<=.025),pass_P=int(abs(r['vs_History_psnr'])<=.01),
                 pass_cd=int(abs(r['vs_History_cd'])<=.005))
        r['all_ok']=min(r['pass_L'],r['pass_P'],r['pass_cd'])
        assert abs(float(sc['History','fg']['L200'])-float(u['old_L200']))<1.e-5
        allrows.append(r)
    return allrows,arms,full,proof
def run(t,g):
    base=prior();rows=[];photo=[];trials=[];proof={}
    for card in ('0','1') if g=='all' else (g,):
        a,b,c,h=group(card,t,base);rows+=a;photo+=b;trials+=c;proof[card]=h
    assert len(rows)==(6 if g=='all' else 3) and len(trials)==len(rows)*6
    rows.sort(key=lambda z:z['scan'])
    means={k:mean(x[k] for x in rows) for k in rows[0] if k not in ('scan','monitor','gpu','field_sha','mesh')}
    d=D.root(t,'report')/g
    req=dict(tag=t,device=g,source=proof,prior=PIN,threshold=[.025,.01,.005],
        **G.protocol(__file__,D.__file__,U.__file__,F.__file__,H.__file__))
    files=[]
    for k,a in [('results',rows),('summary',[means]),('appearance',photo),('repeats',trials)]:
        p=d/(k+'.csv');rec.table(p,a);files.append(p)
    rec.seal(d,req,files);rec.verify(d,req)
    print('ONCE_RESULTS',g,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--card',required=True,choices=('0','1','all'))
    a=p.parse_args();assert __debug__;run(a.tag,a.card)
