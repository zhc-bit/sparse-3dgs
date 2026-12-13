"""26B1: rebuild all calibrated chart centres, tangent frames and visibility, then fit from photographs.
Identical optimizer to 23B1a. Separate initialization from a weak-region anchor.
"""
from .r26_field import *
from .r23_fit import train,ARMS
from .r22_factor import overlaps
from .r22_fit import Model
from . import r22_fit
from unittest.mock import patch
# initial scene, weak anchor (if any)
TASKS=dict(replay=('std',None),halfinit=('half',None),maskinit=('mask',None),localinit=('affine',None),
    wronginit=('wrongtransfer',None),fieldinit=('transfer',None),plusinit=('inject',None),
    projectinit=('projected',None),rejectinit=('reject',None),hiinit=('highmix',None),
    targetlocal=('std','affine'),targetwrong=('std','wrongtransfer'),targetfield=('std','transfer'))
def setup_fit(n,t,fields,old,rig,valid,gate):
    init,target=TASKS[t]
    Z=fields['Z'];orig=Z['std'];half=Z['half']
    new=Z[init] if init!='mask' else np.where(gate.cpu().numpy(),half,orig)
    b,A,C,N,D=rig
    for k in ('E','K','rgb','ids'):np.testing.assert_array_equal(b[k],fields[k])
    np.testing.assert_array_equal(b['Z']['fix25'],orig)
    base=dict(b,Z=dict(b['Z'],entry=new))
    with patch.object(r22_fit,'views',return_value=(base,A,C,N,D)):m=Model(n,'entry')
    z=T(orig);goal=T(half)
    m.gate=gate.clone()
    if target:
        goal=torch.where(gate,goal,T(Z[target]));m.gate=gate|valid
    m.goal=((goal-m.z)*1000.).clamp(-24.,24.)
    # Control amplitude is defined once in physical coordinates for all starting points.
    fixed=((T(old['Z']['fixed'])-z)*1000.).clamp(-16,16)
    adapt=((T(old['Z']['adaptive'])-z)*1000.).clamp(-16,16)
    span=((T(A)-z[None])*1000.).clamp(-24,24).abs().mean(0).clamp(0,16)
    m.direction=torch.stack([fixed,adapt,span],1)
    m.baseline_modes=m.modes;m.anchors=overlaps(m)
    ARMS[t]=('unsigned','gate','cross')
    return m
def run(n,out,src,tasks):
    precision();torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601)
    d=out26(n,out);t0=time.monotonic();fields=scene26(n,src)
    rig=r22_fit.views(n)
    w,gate,agree,old=photos26(n)
    with np.load(verified26(n,src,'effects.npz')) as p:
        assert np.array_equal(p['gate'],gate.cpu().numpy())
        valid=T(p['valid'],torch.bool)
    priors={src:b26(n,src)[2],'23A2':old,'code':io.sha(Path(__file__)),'start':'fix25'}
    Z=fields['Z'];zc=dict(std=Z['std'],half=Z['half']);colors={};extras=[];rows=[]
    trained=charts23(n,'full','23B1a')
    for k in tasks:
        m=setup_fit(n,k,fields,w,rig,valid,gate);start=m.z.cpu().numpy()
        train(m,d,k,180,priors);end=d/k/'done.json';meta=io.read(end)
        extras.append(k+'/done.json')
        for f,h in meta['files'].items():io.verified(d/k/f,h)
        with np.load(d/k/'state.npz') as p:
            zc[k]=start+.001*p['delta'];colors[k]=p['rgb']
        move=lambda a,b:float(abs(a-b).mean()*1000)
        mm=move(zc[k],trained['Z']['unsigned_reg'])
        rows.append(dict(scan=n,arm=k,init=TASKS[k][0],target=TASKS[k][1],gate=int(m.gate.sum()),
                initial=move(start,Z['std']),step=move(zc[k],start),total=move(zc[k],Z['std']),comp=mm,
                anchor=float(m.goal[m.gate].abs().mean()),seconds=meta['seconds']))
        table(d/'arms.csv',rows)
        io.put(d/'trained.json',{k:io.sha(d/k/'done.json') for k in colors})
        print('ARM',n,k,round(mm,5),round(time.monotonic()-t0,1),flush=True)
        del m
    seal23(n,d,w,zc,dict(priors=priors,arms=tasks,steps=180,code=io.sha(Path(__file__)),seconds=time.monotonic()-t0,
           peak=torch.cuda.max_memory_allocated()),extras+['arms.csv','trained.json'],colors)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',default='26B1');a.add_argument('--src',default='26A2')
    a.add_argument('--arms',nargs='+',default=list(TASKS),choices=list(TASKS));a.add_argument('--scan',nargs='+',required=True,type=int,choices=NS)
    u=a.parse_args()
    for n in u.scan:run(n,u.out,u.src,u.arms)
