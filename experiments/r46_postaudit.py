"""46D2. CPU post-run provenance and drift check; no trial or model selection."""
from . import r46_transfer as G,r46_moveseal as S,r46_split as Z
from .r46_transfer import Path,rec,SIX,np,argparse,os,time
import csv,hashlib,statistics as stats
HERE=Path(__file__).parent
LAB=rec.base(46)/'results/46D-clock'
BANK=rec.base(42)/'results/42E'
from . import r46_checkmem as guard
ORIGINAL='73eade53ffab6b0651e761ad892dd6963d85a3b4'
POST='b1c04c61ef3637459a847ce94d6ddecba73475ff'
def assert_program():
    first=(HERE/'r46_clock.py').read_bytes()
    later=(HERE/'r46_postclock.py').read_bytes()
    def timed(z):return z[:z.index(b'def driver_identity():')]+z[z.index(b'def preserve_first('):]
    assert timed(first)==timed(later)
    old=(HERE/'r46_timemonitor.py').read_bytes()
    new=(HERE/'r46_postmonitor.py').read_bytes().replace(b'r46_postclock',b'r46_clock')
    start=new.index(b'    from . import r46_checkmem as guard')
    end=new.index(b'    apps={index}',start)
    assert old==new[:start]+new[end:]
def protocol_check(d,q,s,cold):
    assert_program()
    if q['commit']==ORIGINAL:
        assert q['worker']==rec.sha(HERE/'r46_clock.py') and q['monitor']==rec.sha(HERE/'r46_timemonitor.py')
        return
    assert cold in (2,3) and q['commit']==POST
    assert q['worker']==rec.sha(HERE/'r46_postclock.py') and q['monitor']==rec.sha(HERE/'r46_postmonitor.py')
    m=rec.read(d/'driver-memory.json',s['receipts']['driver-memory.json'])
    assert guard.verify(m,259) and m['gpu']==q['gpu'] and s['driver_worker']==m['driver']
    assert int((d/'worker-pid.txt').read_text())==m['process']
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def bank():
    root=rec.read(BANK/'predictions.json',G.ROOT)
    assert root['refs']==G.REF and root['inputs']==G.F.PIN
    books={t:S.verify(t,'move1',Z.PINS[t]) for t in G.PARENTS}
    return root['scenes'],books
def obtain(n,arm,row):
    if arm in ('K','Native'):
        _,_,truth,pin=G.files(n,'Krebuild' if arm=='K' else arm)
        assert truth['field']['count']==1016064 and truth['mode']=='K' and truth['video']==0
        return truth,pin
    assert arm in ('M0','M1')
    h=row['details'][arm+'-alignment']
    p=G.pin(h);ref=rec.read(p,h['sha']);src=BANK/'42C'/f'scan{n}'
    assert p==src/arm/'alignment.json'
    reg=rec.read(src/'shared/round2-sfm.json',ref['identity']['sfm'])
    f=rec.match(p.parent/'initial.npz',ref['files']['initial.npz'])
    with np.load(f,allow_pickle=False) as a:raw={k:a[k] for k in ('disp','z')}
    assert [m['view'] for m in ref['prior']]==[22,25,28]
    assert len(reg['artifacts'])==11 and all(np.isfinite(a).all() for a in raw.values())
    return (reg['artifacts'],ref,raw),h['sha']
def preflight():
    roots,books=bank()
    for n in SIX:
        hashes=[]
        for arm in ('K','Native','M0','M1'):
            data,h=obtain(n,arm,roots[str(n)]);hashes.append(h[:7])
        print('BASELINE46',n,*hashes,flush=True)
def check_m(part,o,ref,row,arm,stages):
    f,src,x=ref;proof=o['phase_audit'];e=proof['state']
    assert proof['phase']==dict(sfm=True,align=True,grid=False) and proof['variant']=='quality'
    assert proof['base']==rec.sha(HERE/'r42_clock.py')
    assert all(e[k]['matmul'] for k in ('sfm','sfm_call','sfm_end','align','align_call','align_end','priors','charts',
        'depth_weights','fit22','fit25','fit28')) and not e['grid']['matmul'] and not e['grid_end']['matmul']
    fa=rec.read(part/'sfm-artifacts.json',proof['sfm'])['artifacts'];assert set(f)==set(fa)
    ca=rec.read(part/'chart-artifacts.json',proof['charts'])
    diff=sum(fa[k]!=f[k] for k in fa if k!='cameras.json')
    assert [v['image_hash'] for v in src['prior']]==proof['image']
    assert [v['tensor'] for v in src['prior']]==proof['tensor']
    anchors=[v['anchor_hash'] for v in src['prior']]==proof['anchor']
    same_z=proof['inputs']['z']==digest(x['z']);same_d=proof['inputs']['disp']==digest(x['disp'])
    info=dict(sfm_changes=diff,anchors=int(anchors),depth=int(same_z),disparity=int(same_d),
             initial=int(anchors and same_z and same_d and not diff),official_exact=int(o['native_mesh']==row['meshes'][arm+'-official']['sha']))
    if arm=='M1':
        p=rec.match(part/'diagnostic.npz',proof['diagnostic'])
        with np.load(p,allow_pickle=False) as y:
            for k in ('disp','z'):
                a=y[k];assert a.shape==x[k].shape and digest(a)==proof['inputs'][k]
                residual=np.abs(a.astype('f8')-x[k].astype('f8'))
                assert np.isfinite(residual).all() and bool((residual==0).all())==bool(same_z if k=='z' else same_d)
                info[k+'_mae']=float(residual.mean());info[k+'_peak']=float(residual.max())
    assert abs(o['official_s']-(stages['field']+stages['official']-stages['common']))<.00001
    return info
def check_k(part,o,ref,record,branch,stages):
    value=rec.read(part/'field-receipt.json',o['base_complete'])
    assert value['field']['sha']==o['model'] and value['mesh']['sha']==o['mesh']
    assert value['inputs']['rgb']==ref['inputs']['rgb'] and value['field']['count']==o['points']==1016064
    ext=o['extension'];assert ext['count']==o['points']+ext['live'] and ext['method']=='CapLive'
    assert ext['volume']['source_same'] and ext['live']<=G.CAP
    assert o['extended_bytes']==o['model_bytes']+ext['bytes']
    assert stages['common']<=stages['extension_check']<=stages['extension_cloud']
    return dict(median=int(value['files']['median.npz']==ref['files']['median.npz']),
        live=ext['live'],delta_live=ext['live']-branch['count'],layer=int(ext['identity']==branch['identity']),
        ext_field=stages['extension_check'],ext_volume=stages['extension_cloud'],bytes_ext=o['extended_bytes'])
def one(prefix,n,arm,cold,roots,books,ref,pin):
    name=f'{prefix}-{n}-{arm}-c{cold}'
    d=rec.checked(LAB/name);s=rec.read(d/'monitor.json');q=s['request']
    assert q['scan']==n and q['arm']==arm and q['cold']==cold and q['tag']==name
    assert q['gpu']==('0' if n in (55,65,83) else '1') and s['exclusive'] and s['errors']==0
    assert len(s['records'])==(4 if cold==3 else 1)
    protocol_check(d,q,s,cold)
    assert q['extension']==rec.sha(HERE/'r46_timecast.py')
    assert all(rec.sha(d/k)==v for k,v in s['receipts'].items())
    row=roots[str(n)];prior='Krebuild' if arm=='K' else arm
    key=prior if prior in G.PARENTS else prior+'-grid'
    samples=[];stamps=[]
    for j,w in enumerate(s['records']):
        part='cold' if not j else 'warm'+str(j);assert w['part']==part
        p=d/part;v=rec.read(p/'verified.json',s['receipts'][part+'/verified.json'])
        ident=v['request'];assert ident['source']==q['commit'] and ident['repeat']==j
        assert ident['device']==q['gpu'] and ident['scan']==n and ident['arm']==arm and ident['seed']==601
        assert ident['input']==rec.sha(G.F.src.folder('R41')/f'handoff/inputs/scan{n}.json')
        assert w['exclusive'] and abs(w['end']-v['elapsed'])<1.e-6 and w['field']<=w['common']<=w['end']
        o=v['result'];ev=v['events'];stages={k:a['elapsed'] for k,a in ev.items()}
        assert o['points']==w['points'] and o['model_bytes']==w['model_bytes']
        assert sum(sp['centres'] for sp in w['stages'])==w['samples']
        assert abs(sum(sp['wall'] for sp in w['stages'])-w['end'])<.0001
        assert abs(sum(sp['busy_estimate'] for sp in w['stages'])-w['busy_estimate'])<.0001
        info=dict(scan=n,arm=arm,device=int(q['gpu']),launch=cold,part=part,state='resident' if j else 'cold',prefix=prefix)
        if arm in ('K','Native'):
            add=check_k(p,o,ref,row,books[prior]['scenes'][str(n)]['branches']['CapLive'],stages)
        else:add=check_m(p,o,ref,row,arm,stages)
        item=dict(**info,seal=rec.sha(d/'monitor.json'),lock=pin,run=q['commit'],monitor=q['monitor'],worker=q['worker'],
              gpu=q['hardware'],model_sha=o['model'],mesh_sha=o['mesh'],model=int(o['model']==row['models'][prior]['sha']),
              mesh=int(o['mesh']==row['meshes'][key]['sha']),**{k:v for k,v in w.items() if k not in ('part','stages')},**add)
        samples.append(item)
        for stage in w['stages']:stamps.append(dict(**info,**stage))
    return samples,stamps
def collect(a):
    roots,books=bank()
    rows=[];stamps=[];t0=time.monotonic()
    assert a.output.isalnum() and a.tag.isalnum()
    for n in a.scan:
        for arm in a.arms:
            group=[];ref,pin=obtain(n,arm,roots[str(n)])
            for rep in a.repeats:
                u,v=one(a.tag,n,arm,rep,roots,books,ref,pin)
                rows+=u;stamps+=v;group+=u
            med=lambda key:round(stats.median(r[key] for r in group),3)
            print('COST_OK',n,arm,len(group),med('field'),med('common'),med('end'),
                *(sum(r.get(k,0) for r in group) for k in ['model','mesh','initial','official_exact','median','layer']),flush=True)
    assert len(rows)==len({(r['scan'],r['arm'],r['launch'],r['part']) for r in rows})
    dest=rec.checked(rec.base(46)/'results/46D-times'/a.output)
    req=dict(tag=a.tag,rows=len(rows),inputs=G.ROOT,move=Z.PINS,timing=list(dict.fromkeys(r['seal'] for r in rows)),
             **G.protocol(__file__,S.__file__,Z.__file__,guard.__file__))
    rec.put(dest/'request.json',req);files=[dest/'request.json']
    for key,tab in [('observations',rows),('stages',stamps)]:
        names=list(dict.fromkeys(v for r in tab for v in r));p=dest/(key+'.csv')
        rec.table(p,[{v:r.get(v,'') for v in names} for r in tab]);files.append(p)
    rec.seal(dest,req,files,seconds=time.monotonic()-t0);rec.verify(dest,req)
    print('CLOCK_AUDITED',rec.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':
    k=argparse.ArgumentParser()
    k.add_argument('--test',action='store_true');k.add_argument('--tag');k.add_argument('--output')
    k.add_argument('--scan',type=int,choices=SIX,nargs='+')
    k.add_argument('--arms',choices=['K','Native','M0','M1'],nargs='+')
    k.add_argument('--repeats',type=int,choices=[1,2,3],nargs='+',default=[1,2,3])
    a=k.parse_args()
    if a.test:assert_program();print("R46_BODIES_EQUAL",flush=True)
    else:collect(a)
