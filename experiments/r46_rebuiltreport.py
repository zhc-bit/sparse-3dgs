"""46D3. Aggregate the actual first cold-start outputs; the reference scores cannot replace them."""
from . import r46_rebuilt as D,r46_rebuiltviews as V,r46_rebuiltgeo as H
from .r46_rebuilt import audit,G,rec,SIX,Path,np,ARMS,MESH,BANK,QUAL,csv,argparse,time
from statistics import mean,median
import itertools
def load(p,h):
    with rec.match(p,h).open() as f:return list(csv.DictReader(f))
def priormesh(n,key,roots):
    d=BANK/f'score/scan{n}'/key
    assert (d/'ok.json').exists(),(n,key)
    b=rec.read(d/'ok.json');assert b['scan']==n and b['key']==key and b['lock']==QUAL
    link=b['files'];row=rec.read(d/'verified.json',link['verified.json'])['row']
    assert row['mesh']==roots['meshes'][key]['sha']
    r=rec.read(d/'region.json',link['region.json']);head,=[x for x in r['rows'] if x['zone']=='all']
    assert abs(float(head['cd'])-row['keep'])<1.e-8
    return head,rec.sha(d/'ok.json')
def priorviews(n,key,roots,books):
    if key in V.EXTRA:
        prior=D.TABLE[V.EXTRA[key]];k='CapLive'
        path=V.Y.dst(prior,'move1',n)/k
        m=rec.read(path/'verified.json');req=m['request']
        assert req['aperture']==prior and req['seal']==audit.Z.PINS[prior]
        assert req['model']==books[prior]['scenes'][str(n)]['branches'][k]
    else:
        k=D.TABLE[key];path=BANK/f'views/scan{n}'/k
        m=rec.read(path/'verified.json');req=m['request']
        assert req['lock']==QUAL and req['model']==roots['models'][k]['sha']
    assert req['scan']==n and m['views']==25 and req['arm']==k
    v=load(path/'metrics.csv',m['files']['metrics.csv'])
    assert len(v)==75
    for row in m['summary']:
        sub=[x for x in v if x['part']==row['part']]
        assert len(sub)==25
        for name in ('L200','L5','psnr','ssim','miss_rate'):assert abs(mean(float(a[name]) for a in sub)-row[name])<1.e-7
    return v,rec.sha(path/'verified.json')
def priorcloud(n,key,books):
    prior=D.TABLE[V.EXTRA[key]];d=V.Y.dst(prior,'move1',n,'volume')
    q=rec.read(d/'verified.json');r=q['request']
    assert r['scan']==n and r['lock']==audit.Z.PINS[prior] and r['aperture']==prior
    p=d/'1c/CapLive';v=rec.read(p/'verified.json',q['files']['1c/CapLive/verified.json'])
    assert v['request']['grid']=='1c' and v['request']['arm']=='CapLive'
    head,=[x for x in v['rows'] if x['zone']=='all']
    return head,rec.sha(d/'verified.json')
def old(n,roots,books):
    models=roots[str(n)];hist={};views={};meshes={}
    for k in V.LOOK:views[k],hist['photo_'+k]=priorviews(n,k,models,books)
    for k in MESH:meshes[k],hist['mesh_'+k]=priormesh(n,k,models)
    for k in V.EXTRA:meshes[k],hist['cloud_'+k]=priorcloud(n,k,books)
    assert len(hist)==14
    return views,meshes,hist

GRID={'K':'Krebuild','Native':'Native','M0':'M0-grid','M1':'M1-grid','KX':'KX','NativeX':'NativeX'}
def actual(n,t,h):
    ref=D.locked(t,h)[str(n)];rows={};meshes={};stamps={};times={}
    for a in ARMS:
        d=D.root(t)/f'scan{n}'/a
        p=rec.verify(d)
        assert p['request']['entry']==ref[a]
        r,=load(d/'timing.csv',p['files']['timing.csv'])
        assert r['seal']==ref[a]['monitor'] and int(r['launch'])==1
        times[a]=r;stamps[a]=rec.sha(d/'verified.json')
    for place,name in [('read','metrics'),('volume','summary')]:
        d=D.root(t,place)/f'scan{n}'
        v=rec.verify(d);q=v['request']
        assert q['seal']==h and q['scan']==n
        stamps[place]=rec.sha(d/'verified.json')
        z=load(d/(name+'.csv'),v['files'][name+'.csv'])
        assert all(int(r['scan'])==n for r in z)
        if name=='metrics':
            assert len(z)==450 and set(r['arm'] for r in z)==set(V.LOOK)
            for a in V.LOOK:
                rows[a]=[r for r in z if r['arm']==a]
                assert len(rows[a])==75
        else:
            assert q['grid']=='1c'
            for a in V.EXTRA:
                m,=[r for r in z if r['arm']==a and r['zone']=='all']
                meshes[a]=m
    for k,(a,file) in MESH.items():
        d=H.root(t)/f'scan{n}'/k
        r=rec.read(d/'ok.json');assert r['scan']==n and r['key']==k and r['lock']==h
        req=rec.read(d/'lock.json',r['stamp'])
        assert req['model']['source']==ref[a]['files'][file] and req['model']['seal']==times[a]['seal']
        b=rec.read(d/'verified.json',r['files']['verified.json'])['row']
        assert b['mesh']==ref[a]['files'][file]['sha']
        location=rec.read(d/'region.json',r['files']['region.json'])
        head,=[x for x in location['rows'] if x['zone']=='all']
        assert abs(float(head['cd'])-b['keep'])<1.e-8
        meshes[k]=head;stamps[k+'Mesh']=rec.sha(d/'ok.json')
    assert set(meshes)==set(MESH)|set(V.EXTRA)
    return rows,meshes,stamps,times
def score_part(n,key,part,hist,now):
    def make(x):
        p=[v for v in x if v['part']==part]
        d={int(r['camera']):r for r in p}
        assert len(d)==len(p)==25 and all(int(r['scan'])==n and int(r['n'])>0 for r in p)
        return d
    a,b=map(make,(hist,now));assert a.keys()==b.keys()
    measures=['L5','L200','psnr','ssim','miss_rate']
    if part=='fg':measures+=['H20','H5','within5','repair20']
    def get(r,k):
        v=float(r[k]);assert np.isfinite(v)
        if k in ('H20','H5','within5','repair20'):return v*100./int(r['n'])
        return v
    points=[]
    for cam,x in a.items():
        y=b[cam]
        assert all(x[k]==y[k] for k in ('n','pixels','windows','camera','part','scan')),(n,key,part,cam)
        w=dict(scan=n,arm=key,part=part,camera=cam,n=int(x['n']),pixels=int(x['pixels']))
        for k in measures:w[k]=get(y,k);w['old_'+k]=get(x,k);w['d_'+k]=w[k]-w['old_'+k]
        points.append(w)
    result=dict(scan=n,arm=key,part=part)
    for k in measures:
        for p in ('','old_','d_'):result[p+k]=mean(r[p+k] for r in points)
        result['max_abs_'+k]=max(abs(r['d_'+k]) for r in points)
        result['mae_'+k]=mean(abs(r['d_'+k]) for r in points)
    return result,points
def geomrow(n,k,p,q):
    v=dict(scan=n,mesh=k,kind='all-layer points' if k in V.EXTRA else ('official' if k.endswith('official') else 'common'))
    for x in ('cd','mean','F1','F5'):
        v[x]=float(q[x]);v['old_'+x]=float(p[x]);v['d_'+x]=v[x]-v['old_'+x]
        assert np.isfinite(v['d_'+x])
    return v
def summary(tag,h):
    assert len(h)==64
    scenes,books=audit.bank();src={};scores=[];cameras=[];meshes=[];main=[];vs=[]
    t0=time.monotonic()
    for n in SIX:
        photo,mesh,before=old(n,scenes,books)
        obs,geometry,after,times=actual(n,tag,h)
        src[str(n)]={'ref':before,'new':after}
        met={}
        for k in mesh:
            q=geomrow(n,k,mesh[k],geometry[k]);meshes.append(q);met[k]=q
        seen={}
        for a in V.LOOK:
            for part in ('fg','whole','common'):
                s,c=score_part(n,a,part,photo[a],obs[a]);scores.append(s);cameras+=c
                seen[a,part]=s
        for a in V.LOOK:
            p=seen[a,'fg'];q=seen[a,'whole'];g=met[GRID[a]];r=times[V.EXTRA.get(a,a)]
            s=dict(scan=n,arm=a,mesh=GRID[a],protocol=g['kind'],monitor=r['seal'],
                seconds_field=float(r['ext_field' if a in V.EXTRA else 'field']),
                seconds_extract=float(r['ext_volume' if a in V.EXTRA else 'common']),
                bytes=int(r['bytes_ext' if a in V.EXTRA else 'model_bytes']),peak_run=int(r['device_MiB']))
            for z,k in [(p,'L200'),(p,'L5'),(p,'psnr'),(p,'ssim'),(p,'miss_rate'),(p,'within5'),(p,'H20'),(p,'repair20'),
                        (g,'cd'),(g,'mean'),(g,'F1'),(g,'F5'),(q,'psnr'),(q,'ssim')]:
                for t in ('','d_','old_'):s[t+('whole_' if z is q else '')+k]=z[t+k]
            s['pass_L']=int(abs(p['d_L200'])<=.025);s['pass_P']=int(abs(p['d_psnr'])<=.01)
            s['pass_CD']=int(abs(g['d_cd'])<=.005) if a in ARMS else ''
            s['pass_all']=min(s['pass_L'],s['pass_P'],s['pass_CD']) if a in ARMS else ''
            main.append(s)
        for a,b in [('KX','K'),('NativeX','Native'),('Native','K'),('M1','M0'),('K','M0'),('Native','M0'),('KX','M0'),('NativeX','M0')]:
            x,y=seen[a,'fg'],seen[b,'fg']
            c=dict(scan=n,contrast=a+'-'+b)
            for k in ('L200','L5','psnr','ssim','miss_rate','within5'):
                c[k]=x[k]-y[k];c['old_'+k]=x['old_'+k]-y['old_'+k]
            c['whole_psnr']=seen[a,'whole']['psnr']-seen[b,'whole']['psnr']
            c['pct_L200']=100*c['L200']/y['L200']
            if a in ARMS and b in ARMS:
                for k in ('cd','mean','F1','F5'):c[k]=met[GRID[a]][k]-met[GRID[b]][k]
            vs.append(c)
    assert len(main)==36 and len(cameras)==2700 and len(meshes)==48 and len(scores)==108
    ar=[]
    for a in V.LOOK:
        z=[r for r in main if r['arm']==a];assert len(z)==6
        w=dict(arm=a,passed=sum(x['pass_all'] for x in z) if a in ARMS else '')
        for k in ('seconds_field','seconds_extract','bytes','peak_run','L200','L5','psnr','ssim','whole_psnr','within5','H20','repair20','cd','mean','F1','F5'):
            w[k]=mean(r[k] for r in z)
            if 'd_'+k in z[0]:
                w['d_'+k]=mean(r['d_'+k] for r in z)
                w['max_abs_'+k]=max(abs(r['d_'+k]) for r in z)
        ar.append(w)
        print('D3_QUALITY',a,w['passed'] if a in ARMS else '-',*(round(w[k],6) for k in
              ('L200','psnr','whole_psnr','cd','F5','max_abs_L200','max_abs_psnr','max_abs_cd')),flush=True)
    d=D.root(tag,'report')
    q=dict(tag=tag,seal=h,proof=src,scans=list(SIX),thresholds=[.025,.01,.005],**G.protocol(__file__,D.__file__,V.__file__,H.__file__))
    rec.put(d/'request.json',q);files=[d/'request.json']
    for name,z in [('camera',cameras),('scored',scores),('geometric',meshes),('primary',main),('paired',vs),('summary',ar)]:
        files.append(V.union(d,name,z))
    rec.seal(d,q,files,seconds=time.monotonic()-t0);rec.verify(d,q)
    print('D3_READ_DONE',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag');p.add_argument('--seal');p.add_argument('--prior',action='store_true')
    a=p.parse_args();assert __debug__
    if a.prior:
        sc,bk=audit.bank()
        for n in SIX:
            e,m,s=old(n,sc,bk)
            for k,z in e.items():
                for part in ('fg','whole','common'):assert score_part(n,k,part,z,z)[0]['max_abs_L200']==0.
            for k,z in m.items():assert geomrow(n,k,z,z)['d_cd']==0.
            print('D3_REF',n,len(s),flush=True)
    else:summary(a.tag,a.seal)
