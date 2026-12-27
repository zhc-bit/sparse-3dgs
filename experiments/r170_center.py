"""R170B. Matched-aperture Pile. No DP priors, alpha or held-out inputs in construction.
Keep trained native R168 unchanged. Produce signed, reversible meshes and median planes.
Timings are instrumented shared-process times, not exclusive cold starts.
"""
import sys,os,time,gc,csv,hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
START=time.monotonic()
J=Path(os.environ['J'])
assert __debug__ and J==Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round48/job-26122025') and J.resolve()==J
sys.path[:0]=[str(J/'src'/x) for x in ['a6036e0726333a15029e65f2ccfe10f05834312d','85aed87753b87457989cad9a706496b758b38ae9']]
import r168_pair15 as C,r169_archive as Z
from r168_pair15 import A,B,k,R,sha,read,save,load,torch,np
from r169_archive import encode_ply,decode_ply
assert C.P=='1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0' and Z.CODE=='4d9fabd7b5526ab8e1cdfdeb046986ca7cf305943d37d538739f16bb67cdeff3'
P=sha(Path(__file__).resolve())
PIN='33a0fbec9938164ea2da94268a57fe8a706fffc7c6c7af038b47c8e7b95ca008'
BASE=J/'data/52/centered'
SRC=BASE/'handoff/inputs'
ROOT=J/'results/R170PC'
SCANS=C.SCANS
SLOT=int(os.environ['CUDA_VISIBLE_DEVICES'])
def guard():
    f=J/'logs/170pduA.log'
    assert f.with_suffix('.rc').read_text().strip()=='0'
    b=int(f.read_text().split()[0])
    use=sum(x.stat().st_blocks*512 for sub in ['R170DP','R170PC','R170Eval'] for x in (J/'results'/sub).rglob('*') if x.is_file())
    bound=b+use+2*825000000+490000000
    print('STORAGE170B',b,use,bound,flush=True)
    assert bound<1024000000000
def source(n):
    seal=read(BASE/'sealed.json',PIN)
    ck=read(SRC/f'scan{n}.checks.json',seal['checks'][str(n)])
    assert ck['scan']==n and ck['script']==seal['script']
    assert [v['camera'] for v in ck['views']]==[22,25,28]
    assert all(v['same_pixels'] and not v['alpha_used'] and v['crop']==[46,38,1554,1162] and v['ray_error']<1.e-12 for v in ck['views'])
    file=SRC/f'scan{n}.json';R.match(file,ck['manifest'])
    assert all(BASE in Path(a['file']).parents and Path(a['file']).resolve()==Path(a['file']) for a in read(file)['photos'])
    name,trip,meta=k.read_inputs(file)
    assert name==f'scan{n}' and meta==dict(aperture='rectified',rgb=ck['images'],manifest=ck['manifest'])
    assert all(x.shape==(1200,1600,3) for x in trip[2])
    print('RGB170',n,meta['manifest'],flush=True)
    return trip,meta
def copy(src,f):
    with R.produce(f) as out:out.write(src.read_bytes())
    assert sha(f)==sha(src)
def predict(n,work,d,dest,models):
    start=A.N.sync()
    k.reset39();k.precise();torch.cuda.reset_peak_memory_stats()
    trip,meta=source(n)
    model,api,net=models
    w,summary,peak=A.N.estimate(trip,api,model,net,None,work)
    assert w['z'].shape==(3,504,672) and w['keep'].size==1016064
    t=A.N.sync()
    req=dict(scan=n,program=P,upstream=C.P,source=PIN,aperture=meta,control=A.VERSION,field=B.PROGRAM,seed=601,
        shape=[3,504,672],fraction=.70,fit=[180,48,24],widths=[7,5],weights=k.base.FILES,raft=k.SHA,
        front={key:k.rawsha(w[key]) for key in ['rgb','z','center','keep','low','high','delta','basis']})
    k.reset39();k.precise()
    moves={}
    for key in ['C','U70']:
        with torch.enable_grad():u,v=A.motion(n,w,key,work/('move-'+key),req)
        assert v['output']==B.sig(u)
        moves[key]=v['output']
        gc.collect();torch.cuda.empty_cache()
    tm=A.N.sync()
    with torch.no_grad():data,info=C.prep(n,w,trip,u)
    ts=A.N.sync()
    identity=dict(req,tag='Pile',observations=info,moves=moves)
    proof=B.field(trip,w,data,d,identity,C.custom('Pile',d))
    end=A.N.sync()
    R.verify(d)
    assert read(d/'optics168.json')['program']==C.P and proof['field']['count']==1016064
    z=load(d/'median.npz')
    assert z['z'].shape==(3,504,672) and np.isfinite(z['z']).all() and np.array_equal(z['K'],w['K']) and np.array_equal(z['E'],w['E'])
    save(dest/'median.npz',**z)
    pack=dest/'surface.kply';x=(d/'surface.ply').read_bytes()
    with R.produce(pack) as f:f.write(encode_ply(x))
    assert decode_ply(pack.read_bytes())==x and sha(d/'surface.ply')==proof['mesh']['sha']
    for name in ['optics168.json','verified.json','field.json','checks.csv','rates.csv','profile.json']:
        if (d/name).is_file():copy(d/name,dest/name)
    for name in ['matches.csv','sensors.csv','intrinsics.json','move-C/training.csv','move-C/loss.csv','move-C/verified.json','move-U70/verified.json']:
        copy(work/name,dest/name)
    a=dict(scan=n,model=proof['field']['sha'],geometry=proof['field']['geometry'],mesh=proof['mesh']['sha'])
    timing=dict(shared_total=end-start,init=t-start,motion=tm-t,observations=ts-tm,build=end-ts,profile=proof['time'],front_peak=peak,device=SLOT)
    files={str(f.relative_to(dest)):sha(f) for f in dest.rglob('*') if f.is_file() and f.name!='sealed.json'}
    assert sum((dest/f).stat().st_size for f in files)<40000000
    R.put(dest/'sealed.json',dict(request=identity,record=a,files=files,timing=timing))
    print('PRED170',n,sha(dest/'sealed.json'),timing['shared_total'],flush=True)
def measure(n,tag,d,dest):
    import r48_eval as E
    pin=sha(dest/'sealed.json');v=read(dest/'sealed.json',pin);a=v['record']
    for k0,h in v['files'].items():R.match(dest/k0,h)
    E.A.verify(d,a);R.verify(d)
    out=dest/'score'
    E.A.route(out,{n:(a,d)},pin)
    geo=E.measured(out,n,pin)
    ev=E.A.E;bank=ev.bank
    def held(i):
        with patch.object(ev.L,'BASE',ev.TRUTH.parent):return bank(i)
    with patch.object(ev,'bank',held):ev.views(n,pin)
    u=out/f'views/scan{n}'
    assert R.verify(u)['request']['seal']==pin
    row={'scan':n,'tag':tag,**{k:v for k,v in geo.items() if k not in ('scan','arm','tag','source')}}
    v,=csv.DictReader((u/'summary.csv').open())
    row.update({k:float(x) for k,x in v.items() if k not in ('scan','arm','tag')})
    R.table(dest/'joint.csv',[row])
    R.put(dest/'done.json',dict(program=P,score=sha(dest/'joint.csv'),pred=pin,views=sha(u/'verified.json'),geo=sha(out/f'fixed23/scan{n}/K5/proof.json')))
    print('SCORE170B',tag,n,row['keep'],row['F1'],row['fg_psnr'],row['whole_L200'],flush=True)

def check(n):
    dest=ROOT/f'scan{n}'
    f=dest/'done.json';q=read(f)
    assert q['program']==P
    s=read(dest/'sealed.json',q['pred'])
    assert s['request']['program']==P and s['request']['upstream']==C.P and s['request']['scan']==n
    for a,h in s['files'].items():R.match(dest/a,h)
    assert hashlib.sha256(decode_ply((dest/'surface.kply').read_bytes())).hexdigest()==s['record']['mesh']
    R.match(dest/'joint.csv',q['score'])
    R.match(dest/f'score/views/scan{n}/verified.json',q['views'])
    R.match(dest/f'score/fixed23/scan{n}/K5/proof.json',q['geo'])
    return sha(f)
def main(task):
    assert SLOT in (0,1)
    if task=='inputs':
        for n in SCANS:source(n)
        return
    assert task=='build'
    guard();A.init();k.precise();k.reset39()
    model,api,_=k.setup();net=k.getnet()
    print('READY170B',time.monotonic()-START,flush=True)
    R.put(ROOT/'plan.json',dict(program=P,scans=SCANS,source=PIN,implementation=C.P))
    for n in SCANS:
        dest=ROOT/f'scan{n}'
        if not (dest/'done.json').exists():
            guard()
            with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix=f'pc170-{n}-') as tmp:
                work=Path(tmp);d=work/'Pile'
                predict(n,work,d,dest,(model,api,net))
                gc.collect();torch.cuda.empty_cache()
                measure(n,'PileCenter',d,dest)
            gc.collect();torch.cuda.empty_cache()
        check(n)
    R.put(ROOT/'all.json',{str(n):check(n) for n in SCANS})
    print('READY170PC',sha(ROOT/'all.json'),flush=True)
if __name__=='__main__':main(sys.argv[1])
