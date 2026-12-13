"""Input-only per-edge widths. No held cameras or labels."""
from .r21_ribbon import *
from .r21_colour import STEPS,FRACTIONS
def photo_data(n,src='21C3a'):
    d=folder('R21')/src/f'scan{n}';a=io.read(d/'sealed.json')
    assert a['steps']==STEPS and a['fractions']==FRACTIONS
    def get(k):
        f=k+'.npz'
        with np.load(io.verified(d/f,a['files'][f])) as z:return {name:to(z[name]).int() for name in z.files}
    return get,a,io.sha(d/'sealed.json')
def prefix(m):
    return ((~m).int().cumprod(1)).sum(1)*.25
def rules(v):
    yield 'depth',prefix(v['claim']>0)
    yield 'dual',prefix(v['lose']>v['win'])
    yield 'sham',prefix(v['lose']<v['win'])
    yield 'back',prefix(v['background']>0)
    yield 'vote',prefix((v['claim']>0)&(2*v['foreground']<=v['claim']))
    yield 'inner',prefix(v['change']>v['same'])
def record(n,key,k,w,p,rows,widths):
    length=to(p['length']);z=w.double().reshape(-1)
    assert len(z)==len(length) and bool(z.isfinite().all()) and bool((z>=0.).all()) and bool((z<=4.000001).all())
    assert key not in widths
    widths[key]=z.cpu().numpy()
    visible=z>0.
    area=float((length*z).sum())
    a=dict(scan=n,arm=key,kind=k,total=len(z),used=int(visible.sum()),area=area,meanwidth=area/float(length.sum()),
           removed=int((~visible).sum()),small=int(((z>0)&(z<.05)).sum()))
    for j,s in enumerate(['center','tail','added']):a[s]=float((length*z)[to(p['source']==j)].sum())
    rows.append(a)
def seal_widths(n,d,source,h,rows,widths,t,code):
    table(d/'decision.csv',rows);io.npz_atomic(d/'widths.npz',**widths)
    io.put(d/'sealed.json',dict(scan=n,source=source,pool=h,arms={q['arm']:q['kind'] for q in rows},
        files={k:io.sha(d/k) for k in ['widths.npz','decision.csv']},code=io.sha(code),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
def decisions(n,src):
    d=folder('R21')/src/f'scan{n}';a=io.read(d/'sealed.json')
    with np.load(io.verified(d/'widths.npz',a['files']['widths.npz'])) as z:w={k:z[k] for k in z.files}
    assert set(w)==set(a['arms'])
    return w,a,io.sha(d/'sealed.json')
def parts21(X,p,w,k):
    ok=np.flatnonzero(w>0.)
    if not len(ok):return []
    return [strips(X,p,k,w[ok],ok)]
@torch.no_grad()
def run(n,out):
    t=time.monotonic();torch.set_num_threads(2);d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    test=prefix(to(np.array([[True,False,True],[False,False,True],[False,False,False]])))
    assert test.tolist()==[0.,.5,.75]
    _,p,tag,h=load21(n);read,a,info=photo_data(n);assert a['source']==h
    widths={};rows=[];length=to(p['length'])
    for k in KINDS:
        v=read(k)
        for suffix,w in rules(v):
            for lim in [1,4]:
                key=k[0]+str(lim)+'_'+suffix;z=w.clamp_max(lim)
                record(n,key,k,z,p,rows,widths)
                if suffix in ['depth','dual']:
                    z0=(length*z).sum()/length.sum();uniform=z.double()*0.+z0
                    record(n,key+'area',k,uniform,p,rows,widths)
                    assert abs(rows[-2]['area']-rows[-1]['area'])<1.e-5
        print('PHOTO',n,k,len(rows),round(time.monotonic()-t,1),flush=True)
    seal_widths(n,d,info,h,rows,widths,t,Path(__file__))
def export(n,src,out,arms):
    t=time.monotonic();d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    body,p,tag,h=load21(n);w,a,info=decisions(n,src);assert a['pool']==h
    bank=base(n)
    for name in arms:
        tails=parts21(body[0],p,w[name],a['arms'][name])
        checked(d,name,bank,body,tails)
        print('BUILD',n,name,bank[name]['faces'],round(time.monotonic()-t,1),flush=True)
    io.put(d/'sealed.json',dict(scan=n,source=info,stage=src,bank=bank,parent=tag['bank'],arms=arms,files={},code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(arms),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a.add_argument('--out',default='21C3b')
    a.add_argument('--arms',nargs='+');a.add_argument('--src',default='21C3b');b=a.parse_args()
    for n in b.scan:
        if b.arms:export(n,b.src,b.out,b.arms)
        else:run(n,b.out)
