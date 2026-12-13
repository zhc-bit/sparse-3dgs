"""23P. Pre-registered TF32 comparison. Matching priors remain frozen."""
from .r23_state import *
from . import r22_fit as primary,r22_factor as controls
CHOICES={'joint':'22C3','color_span':'22C7','cross_joint':'22C3','cx_span':'22C7'}
def read(path):
    r=io.read(path/'done.json')
    for k,h in r['files'].items():io.verified(path/k,h)
    with np.load(path/'state.npz') as a:return a['delta'].copy(),a['rgb'].copy()
def run(n,out):
    torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601)
    d=output(n,out);base=folder('R22');w=charts(n,'full','22B3');z=w['Z']['fix25']
    prior={a:io.sha(base/a/f'scan{n}'/'sealed.json') for a in ['22B1','22A2','22B3','22C3','22C7']}
    zc={'std':z};colors={};cmp=[];extras=[];record={};master={};old={}
    for k,stage in CHOICES.items():
        path=base/stage/f'scan{n}'/k
        io.verified(path/'done.json',io.read(path.parent/'sealed.json')['files'][k+'/done.json'])
        delta,col=old[k]=read(path)
        zc['original_'+k]=z+.001*delta;colors['original_'+k]=col
    for full in [False,True]:
        label='fp32' if full else 'tf32'
        precision(full);mode=torch.get_float32_matmul_precision();m=primary.Model(n,'fix25')
        b=d/label;b.mkdir(exist_ok=True)
        master[label]=m.p0[0].clone()
        record[label]=dict(matmul=mode,start=digest(m.p0),autocast=torch.is_autocast_enabled())
        sign=io.read(base/f'22B3/scan{n}/sealed.json')['states']['full_fix25']['state']
        print('MATCH',n,label,sign==record[label]['start'],mode,flush=True)
        for k in CHOICES:
            runner=primary if k in primary.ARMS else controls
            runner.train(m,b,k,180,dict(prior=prior,mode=label))
            delta,col=read(b/k)
            zc[label+'_'+k]=z+.001*delta;colors[label+'_'+k]=col
            x,y=old[k]
            cmp.append(dict(scan=n,mode=label,arm=k,same=int(sign==record[label]['start']),
                shift_mm=float(np.abs(delta).mean()),diff_mm=float(np.abs(delta-x).mean()),
                large=int((np.abs(delta-x)>1.).sum()),worst_mm=float(np.abs(delta-x).max()),
                delta_rgb=float(np.abs(col-y).mean())))
            extras.append(label+'/'+k+'/done.json')
            table(d/'comparison.csv',cmp)
        del m
    dv=(master['tf32']-master['fp32']).norm(dim=-1)*1000.
    drift=[float(x) for x in torch.quantile(dv,T([.5,.95,.99,1.]))]
    print('DRIFT',n,drift,flush=True)
    seal23(n,d,w,zc,dict(prior=prior,precision=record,displacement=drift,code=io.sha(Path(__file__))),extras+['comparison.csv'],colors)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',default='23P1')
    a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);b=a.parse_args()
    for n in b.scan:run(n,b.out)
