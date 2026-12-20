"""Garden: disjoint 3-of-5 input manifest and direct SH3 from the source geometry."""
import re
from . import r44_mipkernel as M,r44_mipdata as data
from .r44_mipkernel import (Q,S0,N,rec,sh,la,Z,torch,Path,np,timestamp,setup,store,
   ExitStack,patch,forbidden,solve,op,argparse,A,C,LAMBDA,STEP)
SC='garden'
ORIGINAL='9e087f0d93f0a955246800fea84f69c5c15faf3d33b20cc7b191474fc4fd2e02'
IDX=(0,46,92,138,184,33,80,61,167,158,116,6,16,29,89)
KEEP=(0,2,4)
def key():return data.base()/'splits-garden-v1.json'
def trainpin():return ORIGINAL if N==5 else rec.sha(key())
def posed():
    if N==5:return data.posed(SC,ORIGINAL)
    info=rec.read(key(),trainpin())[SC];d=data.dest(SC)/'calib'
    rec.match(d/'verified.json',info['seal']);rec.match(d/'split.json',info['calibration'])
    v=rec.verify(d)['request']
    assert v==rec.read(d/'split.json') and v['scene']==SC and v['source']==ORIGINAL
    assert [a['idx'] for a in v['views']]==[0,92,184,*IDX[5:]]
    return v
def nested(action,done,scored):
    assert N==3 and action in ('train','test')
    p=rec.checked(rec.base(44)/'mip5')
    ref=p/'score'/SC/done;rec.match(ref/'verified.json',scored)
    # Only check the five-view lock, do not read any score.
    orig=rec.read(p/'splits-v1.json',ORIGINAL)[SC]
    source=p/'data'/SC;dest=data.dest(SC)
    d=source/'calib';rec.match(d/'verified.json',orig['seal'])
    raw=rec.read(d/'split.json',orig['calibration'])
    assert raw['scene']==SC and [x['idx'] for x in raw['views']]==list(IDX)
    inputs=[raw['views'][i] for i in KEEP];tests=raw['views'][5:]
    assert len(set(x['name'] for x in inputs+tests))==13
    assert [x['part'] for x in inputs]==['input']*3
    assert [x['part'] for x in tests]==['near']*5+['wide']*5
    c=dest/'calib'
    info=dict(scene=SC,views=inputs+tests,total=raw['total'],source=ORIGINAL,positions=list(KEEP),
              calibration=orig['calibration'],protocol='nested-3-5-garden-v1')
    if action=='train' and not key().exists():
        rec.put(c/'split.json',info);rec.seal(c,info,[c/'split.json'])
        rec.put(key(),{SC:dict(name=SC,calibration=rec.sha(c/'split.json'),seal=rec.sha(c/'verified.json'))})
    assert posed()==info
    if action=='test':
        for tag in ('rgb1','compact2'):
            v=rec.verify(Q.folder(SC,tag))['request'];assert v['scene']==SC and v['pin']==trainpin()
    seq=inputs if action=='train' else tests
    ix=KEEP if action=='train' else range(10)
    old=source/action;v=rec.read(old/'verified.json');meta=v['request']
    assert meta['lock']==ORIGINAL and meta['part']==action and meta['scene']==SC
    assert [meta['views'][i] for i in ix]==seq
    sizes=[meta['sizes'][i] for i in ix]
    root=dest/action;files=[]
    for row in seq:
        name=row['name'];assert re.fullmatch(r'[a-zA-Z0-9_-]+[.](jpg|jpeg|png)',name,re.I)
        src=old/name;file=root/name
        rec.match(src,v['files'][name])
        if not file.exists():
            with rec.produce(file) as fp:fp.write(src.read_bytes())
        rec.match(file,v['files'][name]);files.append(file)
    r=dict(scene=SC,part=action,views=seq,sizes=sizes,lock=trainpin())
    if not (root/'verified.json').exists():rec.seal(root,r,files)
    rec.verify(root,r)
    print('GARDEN_FRAME',action,len(seq),sizes[0],rec.sha(root/'verified.json'),flush=True)
    print('GARDEN_PIN',trainpin(),flush=True)
def preset(t):
    assert N in (3,5) and t.isalnum()
    return dict(input=N,scene=SC,pin=trainpin(),tag=t,lam=LAMBDA,degree=3,step=STEP,
        code={Path(x).name:rec.sha(Path(x)) for x in (__file__,M.__file__,S0.__file__,Q.__file__,Z.__file__,la.__file__,A.__file__,C.__file__)})
@torch.no_grad()
def run(t):
    setup();d=Q.folder(SC,t);st=timestamp()
    m,w,views,geom,c0,h,meta=S0.load(SC,trainpin(),'grid1','geo1')
    assert len(c0)==N*448*672 and set(geom)==set(sh.GEOMETRY)
    g=sh.geo_digest(geom)
    req=dict(**preset(t),source=meta,parent=h,geometry=g)
    if (d/'verified.json').exists():
        rec.verify(d,req);print('MIP_KERN_LOCK',N,rec.sha(d/'verified.json'));return
    rec.put(d/'request.json',req)
    with ExitStack() as u:
        for mod,key in [(sh,'design'),(sh,'fold'),(sh,'read'),(S0,'fit'),(S0,'conditioning'),
                        (la,'recover'),(Z,'choose'),(Z,'decode')]:
            u.enter_context(patch.object(mod,key,forbidden))
        S=S0.prepare_light(views,m,'both')
        cams=torch.stack([i['cam'].raster_settings.campos for i in S[0][:N]]).contiguous()
        src=Z.directions(geom['xyz'],cams)
        assert all(torch.equal(i['d'],src[:,j%N]) for j,i in enumerate(S[0]))
        del src
        before=timestamp();torch.cuda.reset_peak_memory_stats()
        base=torch.cuda.memory_allocated()
        P,H,Y,diag=solve(S,c0,op)
        assert [x['step'] for x in H]==list(S0.STEPS) and len(Y)==2*N*len(H)
        assert diag['angle']==3 and diag['step']==24
        with rec.produce(d/'angles.bin') as f:s=store(f,P,cams,g)
        end=timestamp();inc=torch.cuda.max_memory_allocated()-base
        assert s['literal']==0 and s['size']==(d/'angles.bin').stat().st_size
        with rec.produce(d/'geometry.npz') as f:np.savez(f,**{k:sh.numpy(geom[k]) for k in sh.GEOMETRY})
        rec.table(d/'trace.csv',H);rec.table(d/'source.csv',Y)
        files=[d/v for v in ['request.json','angles.bin','geometry.npz','trace.csv','source.csv']]
        spec=dict(format='KDIFF03',order=3,views=N,geometry=g,count=len(c0),sizes=s,
                  files={k.name:rec.sha(k) for k in files if k.suffix in ('.npz','.bin')})
        rec.put(d/'field.json',spec);files.append(d/'field.json')
        size=sum((d/k).stat().st_size for k in ('field.json','angles.bin','geometry.npz'))
        rec.seal(d,req,files,stats=s,diag=diag,length=size,peak=torch.cuda.max_memory_allocated(),
            iteration_extra=inc,seconds=end-before,load=before-st)
    rec.verify(d,req)
    print('MIP_KERN_LOCK',N,rec.sha(d/'verified.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('train','test','fit'))
    p.add_argument('--score');p.add_argument('--after',default='holes1')
    a=p.parse_args();assert __debug__ and a.after.isalnum()
    if a.action=='fit':run('compact2')
    else:nested(a.action,a.after,a.score)
