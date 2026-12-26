"""48C. True per-ray free parameters plus two amplitude-exact sign controls.
Only the map from geometry parameters to admissible displacement changes.
"""
import csv
import r48_factor as B
from r48_factor import *
from experiments import r22_fit
from contextlib import contextmanager
ROOT=J/'results'/'48C'
VERSION=sha(Path(__file__).resolve())
ARMS=('free','abs','shift')
@contextmanager
def intervention(arm,d):
    assert arm in ARMS
    class Modified(k.Motion32):
        def arm(self,mode,colour):
            assert mode=='atlas' and colour and self.modes.shape==(3,3,504,672)
            M=self.modes
            shape=M.abs()
            def audit(x):
                return k.rawsha(k.arr(x.detach()))
            doc=dict(arm=arm,source=audit(M),absolute=audit(shape),before_positive=int((M>0).sum()),zero=int((M==0).sum()))
            if arm!='free':
                sign=torch.where(M<0.,-1.,1.)
                shifted=sign.roll((252,336),dims=(2,3))
                self.modes=shape if arm=='abs' else shape*shifted
                assert torch.equal(self.modes.abs(),shape)
                doc.update(absolute_after=audit(self.modes.abs()),output=audit(self.modes),positive=int((self.modes>0).sum()),
                    changed=int((self.modes!=M).sum()),roll=[252,336] if arm=='shift' else [],zero_sign=1)
                assert doc['absolute_after']==doc['absolute'] and doc['changed']>0
                R.put(d/'intervention.json',doc)
                return super().arm(mode,colour)
            # Independent signed scalar for EVERY ray. Same colour chart, TV,
            # physical movement penalty and hard ray bounds as the K5 baseline.
            geo=torch.zeros_like(self.z,requires_grad=True)
            paint=torch.zeros((3,3,126,168),device=geo.device,requires_grad=True)
            pars=[dict(params=[x],lr=.045) for x in (geo,paint)]
            lo,hi=self.bound
            assert float(lo.min())>=-24 and float(hi.max())<=24
            assert geo.numel()==1016064
            doc.update(numel=geo.numel(),clipped_parameters=int((hi<=lo).sum()),parameterization='24*tanh(latent/2) mm; derivative at origin 12')
            R.put(d/'intervention.json',doc)
            def state():
                dc=torch.nn.functional.interpolate(paint,size=self.size,mode='bilinear',align_corners=False).tanh().permute(0,2,3,1)*.12
                col=(self.rgb+dc).clamp(0,1)
                u=24.*torch.tanh(geo*.5)
                penalty=.00012*u.abs().mean()+.00025*r22_fit.reg(geo)+.02*dc.abs().mean()+.00025*r22_fit.reg(paint)
                return u,col,penalty
            self.proposal=state
            def limited():
                u,c,p=state()
                return u.clamp(lo,hi),c,p
            return limited,pars,geo,paint
    with patch.object(k,'Motion32',Modified):
        yield
def stats(n,arm,d,v,s):
    rp=list(csv.DictReader((d/'Atlas/replay.csv').open()))
    part=lambda cross:[a for a in rp if int(a['step'])==180 and int(a['cross'])==cross]
    assert len(part(0))==len(part(1))==3
    out=dict(scan=n,tag=arm,params=v['geo'],colour_params=v['paint'],seconds=v['seconds'],peak=v['peak'],mesh_seconds=s['time']['mesh'],
             backend_peak=s['peak'],**v['move'])
    for cross,name in [(0,'train'),(1,'other_sources')]:
        for key in ['psnr','photo','lost','rgbchange']:out[name+'_'+key]=mean(float(a[key]) for a in part(cross))
    return out
def run_control(n):
    d=ROOT/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    trip,w,pin=inputs(n);r=dict(req(n,pin),intervention=VERSION)
    R.put(d/'request.json',r)
    b=B.BASE/f'scan{n}';v0=R.verify(b/'proposal')
    assert v0['request']['input']==pin
    R.match(b/'111/verified.json',read(b/'sealed.json')['cells']['111'])
    rows=[stats(n,'signed',b/'proposal',v0,R.verify(b/'111'))];cells={}
    for arm in ARMS:
        dm=d/('motion-'+arm)
        a,v=movement(w,dm,r,arm,lambda:intervention(arm,dm))
        assert v['geo']==(1016064 if arm=='free' else 3024) and v['paint']==v0['paint']
        update,s=snapshot(trip,w,a,d/('snapshot-'+arm),dict(r,arm=arm))
        result=field(trip,w,update,d/arm,dict(r,cell=arm,snapshot=sha(d/('snapshot-'+arm)/'verified.json')))
        rows.append(stats(n,arm,dm,v,result));cells[arm]=sha(d/arm/'verified.json')
        print('CONTROL',n,arm,v['geo'],round(rows[-1]['train_psnr'],5),v['move']['mean'],flush=True)
    R.table(d/'training.csv',rows)
    R.put(d/'sealed.json',dict(request=r,cells=cells,reference=sha(b/'111/verified.json'),training=sha(d/'training.csv'),
        motion={a:sha(d/('motion-'+a)/'verified.json') for a in ARMS},update={a:sha(d/('snapshot-'+a)/'verified.json') for a in ARMS}))
    print('SCENE48C',n,sha(d/'sealed.json'),flush=True)
def control(group):
    init();assert group in ('dev','six');ns=sets[group]
    parent=B.BASE/(group+'-sealed.json')
    assert set(read(parent))==set(map(str,ns))
    if group=='six':assert read(ROOT/'dev.json')['version']==VERSION and len(read(ROOT/'dev-sealed.json'))==4
    R.put(ROOT/(group+'.json'),dict(parent=sha(parent),version=VERSION,backend=B.PROGRAM,arms=list(ARMS),scans=list(ns),plan=PIN))
    for n in ns:run_control(n);gc.collect()
    R.put(ROOT/(group+'-sealed.json'),{str(n):sha(ROOT/f'scan{n}/sealed.json') for n in ns})
    print('LOCK48C',group,sha(ROOT/(group+'-sealed.json')),flush=True)
if __name__=='__main__':control(sys.argv[1])
