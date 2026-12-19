"""Read only. Test novel donor medians against a fixed native B replay."""
import argparse,csv,time,gc
import numpy as np,torch
from . import r44_contest as M,r44_nativeread as N
from .r44_contest import R,B,rec,L,rk,sh,J
def path(n,tag):return R.location(n,tag,'44E-contest-read')
def collect(ctx,b,a,sel,p,key,m,d):
    reload=list(csv.DictReader(open(p/'reload.csv')))[12:84]
    med=rk.arr(p/'credits.npz')['medians']
    clouds=[];act=sh.numpy(a['ix'])
    assert len(reload)==len(ctx.X.virtual)==len(med)==72
    for j,v in enumerate(ctx.X.virtual):
        before,after,r,nz,_=M.render(ctx,b,a,v)
        assert L.digest(R.cpu(before))==reload[j]['deletion'] and L.digest(R.cpu(after))==reload[j]['out']
        assert np.array_equal(nz,med[j])
        w=torch.where((after['id']>=m).flatten())[0]
        ix=sh.numpy(after['id'].flatten()[w].long()-m)
        px=sh.numpy(w)
        z=sh.numpy(after['z'].flatten()[w]).astype('f8')
        assert len(px)==nz.sum() and r['contested']==int(reload[j]['contested']) and r['changes']==int(reload[j]['changes'])
        uv=np.column_stack((px%v.width,px//v.width))
        clouds.append(dict(x=R.P.unproject(uv,z,v.k,v.e)*1000.,act=act[ix],task=sel['task'][ix],
                      view=np.full(len(ix),j,'i2'),pixel=px.astype('i4')))
    q={k:np.concatenate([c[k] for c in clouds]) for k in clouds[0]}
    f=d/key/'virtual.npz';f.parent.mkdir(parents=True,exist_ok=True);rk.pack(f,**q)
    assert L.digest(q)==L.digest(rk.arr(f))
    print('VIRTUAL_READ',ctx.n,key,len(q['x']),flush=True)
    return f
@torch.no_grad()
def run(n,tag,PIN):
    t=R.now();torch.cuda.reset_peak_memory_stats()
    root=M.locked('contest1');lock=rec.read(root/'sealed.json',PIN)
    rec.match(root/'all.csv',lock['summary'])
    ctx=M.setup(n,tag+'Read');d=path(n,tag);arms={};files=[d/'request.json']
    main=N.sub.book_read('anchor');scene=main['scenes'][str(n)];kt,index=N.read_parent(n,'K',scene['base'])
    req=dict(scan=n,tag=tag,source=ctx.X.req,parent=ctx.pin,field=ctx.X.s.fingerprint,seal=PIN,
       cameras=list(N.COMMON),**R.meta(__file__,M.__file__,J.__file__,N.__file__,B.__file__,N.A.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    for key,book in M.CHOICES.items():
        p=M.dest(n,'contest1',key);rec.match(p/'verified.json',lock['files'][str(n)+'-'+key]);r=rec.verify(p)
        assert r['request']['parent']==ctx.pin and r['request']['base']==J.SEALS[book]
        b=M.parent(ctx,key);a,sel=M.reload(ctx,b,p)
        assert L.digest(B.payload(b))==r['request']['old']
        m=len(ctx.X.s.ids['uid'])+len(b['row']);assert m==1016064+len(b['row'])
        h=N.scorepath(book,n,'CapLive');doc=rec.verify(h)
        assert doc['request']['lock']==J.SEALS[book] and doc['request']['parent']==scene['base']['field']
        files.append(collect(ctx,b,a,sel,p,key,m,d))
        arms[key]=(h,doc,b,a,sel,m)
    rt=N.target(rec.DEV);assert N.ready(rec.DEV)==rec.read(rt/'eligibility.json')
    bank,_,_,hh=N.bank34(n,rec.DEV,rt);assert hh==index['request']['proof'] and len(bank)==25
    g=N.geo.Zones(n);assert g.hashes==index['request']['source']
    rows=[];stats=[];proofs=[]
    for v,k,e,im,y,sets in bank:
        if v not in N.COMMON:continue
        fn=f'v{v:02d}/verified.json';orig=rec.read(kt/fn,index['files'][fn])
        mask=sets['fg'][0]&(y>0);zone=g.camera(k,e,y.double(),mask);areas=N.v42.add_domain(sets,zone,mask)
        for key,(h,doc,b,a,sel,m) in arms.items():
            old=rec.read(h/fn,doc['files'][fn])
            view=R.P.View('score',k,e,1200,1600,'readout',-1)
            st=R.now();ref,pred,r,nz,_=M.render(ctx,b,a,view);seconds=R.now()-st
            assert all(N.msha(ref[name])==val for name,val in old['sha'].items()),(n,key,v)
            f=d/key/f'v{v:02d}';f.mkdir(exist_ok=True,parents=True)
            cnt=N.events(f,key,v,k,e,ref,pred,mask,zone,y,sel['task'],sh.numpy(a['ix']),m)
            assert r['id_or_z']==0 and r['direct']<=r['contested']<=r['potential']
            assert r['passed'] and cnt==r['changes']==r['gained']+r['contested'] and r['new_median']==nz.sum()
            files.append(f/'events.npz')
            stats.append(dict(scan=n,arm=key,camera=v,offset=m,**r))
            proofs.append(dict(key=key,camera=v,ref=old['sha'],trial={x:N.msha(pred[x]) for x in old['sha']}))
            q=N.A.measure(n,key,v,seconds,pred['rgb'],pred['z'],pred['alpha'],im,y,areas)
            for part in ('fg','whole','common'):
                row=dict(scan=n,arm=key,camera=v,part=part)
                for label,table in [('trial',q),('base',old['metrics']),('K',orig['metrics'])]:
                    a0,=[w for w in table if w['part']==part]
                    for field in ('n','pixels','miss','L5','L200','psnr','PSNR','ssim','SSIM'):
                        if field in a0:row[label+'_'+field]=a0[field]
                assert row['base_n']==row['trial_n']==row['K_n'] and row['trial_miss']<=row['base_miss']
                if part=='fg':
                    assert row['base_miss']-row['trial_miss']<=r['gained']
                rows.append(row)
        if len(stats)%14==0:print('APPEND_NATIVE',n,len(stats),round(R.now()-t,2),flush=True)
    assert len(stats)==42 and len(rows)==126
    rec.put(d/'proofs.json',proofs);files.append(d/'proofs.json')
    for title,table in [('metrics',rows),('summary',stats)]:
        f=d/(title+'.csv');rec.table(f,table);files.append(f)
    rec.seal(d,req,files,seconds=R.now()-t,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print('READ44E1',n,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    p.add_argument('--pin',required=True);args=p.parse_args();assert len(args.pin)==64;R.setup();N.renderer.check_id()
    for n in args.scan:run(n,args.tag,args.pin);gc.collect();torch.cuda.empty_cache()
