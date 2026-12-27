"""72B. Test optically supervising inferred depth only where enough
real graph support lies near the inferred displacement, no data added to S."""
from scipy.ndimage import distance_transform_edt
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R72B1'
WIDE='bc6fb52d02887144f2684f48240fa66f56213f0b95a737f63a4f5b254129dddd'
KERNEL=r"""
extern "C" __global__ void onset(const int *ptr,const int *ids,const float *g,const float *dep,
 const float *a,int *which,float *z,int n) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float t=1.f;which[i]=-1;z[i]=0;
 for(int j=ptr[i];j<ptr[i+1];++j){
   float v=a[ids[j]]*g[j];if(v<1.f/255.f)continue;
   t*=1.f-v;
   if(t<=.5f){which[i]=j;z[i]=dep[j];break;}
 }
}
"""

def ref(n,label):
    r,l=('R54C',FINE) if label=='Fine' else ('R66B',WIDE)
    d=J/f'results/{r}/scan{n}';v=read(d/'sealed.json',read(d.parent/'dev-sealed.json',l)[str(n)])
    R.match(d/label/'verified.json',v['cells'][label]);proof=R.verify(d/label)
    a=load(R.match(d/(label+'-state.npz'),v['tables'][label+'-state.npz']))
    assert B.sig(a)==proof['request']['data']
    return T(a['z']),T(a['target']),T(a['mask']).bool(),T(load(d/label/'median.npz')['z'])
def one(n,e):
    trip,w,h=B.inputs(n);s,y,m,median=ref(n,'Fine')
    idx=list(A.DEV).index(n)%2;f=J/f'results/R72A/scan{n}'
    pin=read(f.parent/(['even.json','odd.json'][idx]))[str(n)]
    R.match(f/'verified.json',pin);r=R.verify(f);a=load(f/'weight.npz')
    assert B.sig(a)==r['hashes'] and torch.equal(T(a['unknown']).bool(),~m)
    stats=r['stats'];assert stats['total']<.005 and stats['mass']<.005 and stats['viol']<.005 and stats['negative']>-.005,stats
    src=J/f'results/R65A/scan{n}';vf=R.verify(src);b=load(src/'block.npz')
    assert vf['hashes']==B.sig(b)
    assert float(abs(T(b['nominal'])-T(a['x'])).max())<.0001
    d=ROOT/f'scan{n}';req=dict(code=P,scan=n,fine=FINE,origin=pin,front=h)
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    cert=(T(a['lower'])>.5)&~m;p=T(a['p']);bound=T(a['lo'])
    dist=T(np.stack([distance_transform_edt(~t.astype(bool)) for t in b['valid']]))
    def select(v):
        out=torch.zeros_like(m)
        for i in range(3):
            ordered=torch.argsort(v[i].masked_fill(m[i],-1.e8).flatten(),descending=True,stable=True)
            out[i].view(-1)[ordered[:int(cert[i].sum())]]=True
        assert torch.equal(out.sum((1,2)),cert.sum((1,2))) and not (out&m).any()
        return out
    choices=dict(Cert=cert,All=~m,Support=(p>.5)&~m,Nearest=select(-dist),Rank=select(p),
                 Integral=(bound>.5)&~m,Repeat=torch.zeros_like(m))
    print('MASKS',n,{x:int(t.sum()) for x,t in choices.items()},flush=True)
    g=F.build(w,s);base=F.reference_cam(w,g)
    bank=F.collect34w(e,0,w,g,y,m);F.mix_mats(w,g,base,bank)
    x0=torch.stack([g[0].new_full((len(g[0]),),p) for p in (.24,.86)])
    rows=[];timing=A.N.sync()
    def fit(goal):
        for q in bank:
            sub=O.coords(504,672,q['s'])[2]
            val=sub(goal[q['view']]).flatten().contiguous()
            assert val.numel()==q['n'];q['goal']=val
            e('pick',q['n'],q['ptr'],q['factor'],q['depth'],val,q['picks']['z'],torch.empty_like(val),2.5,q['n'])
        tr=[];axes,stats=F.fit_w(0,e,bank,x0,'Risk4',tr);images=[]
        for q in bank:
            if q['s']!=1:continue
            assert q['view']==len(images)
            x=torch.lerp(axes[0],axes[1],q['mix']).clamp(0.,.86)
            z=x.new_empty(q['n']);idx=q['ptr'].new_empty(q['n'])
            e('onset',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],x,idx,z,q['n'])
            images.append(z.view(504,672))
        return torch.stack(images),stats
    ori=torch.where(m,y,0.);z0,st=fit(ori)
    bad=((z0>0)!=(median>.01))|((z0>0)&((z0-1000.*median).abs()>.0002))
    mismatch=float(bad.float().mean())
    print('REPLAY',n,mismatch,int(cert.sum()),flush=True)
    assert mismatch<.005
    save(d/'baseline.npz',z=k.arr(z0),pool=cert.cpu().numpy())
    rng=torch.Generator(device=s.device).manual_seed(720200+n)
    used=0
    for draw in range(-1,32):
        keys=choices if draw<0 else {'Random':select(torch.rand(s.shape,device=s.device,generator=rng))}
        payload={}
        for label,active in keys.items():
            assert not (active&m).any()
            target=torch.where(active,s*1000.,ori)
            assert torch.equal(target[m],y[m])
            z,info=fit(target);id0=(z!=z0).flatten().nonzero().flatten()
            payload[label+'Id']=np.diff(id0.int().cpu().numpy(),prepend=np.int32(0))
            payload[label+'Val']=k.arr(z.flatten()[id0])
            rows.append(dict(scan=n,draw=draw,tag=label,num=int(active.sum()),changes=len(id0),hash=k.rawsha(k.arr(z)),**info))
        np.savez_compressed(d/f'grid{draw}.npz',**payload)
        used+=int((d/f'grid{draw}.npz').stat().st_size)
        print('DRAW',n,draw,len(rows),used,A.N.sync()-timing,flush=True)
        assert used<96000000
    R.table(d/'detail.csv',rows)
    R.seal(d,req,B.allfiles(d),mismatch=mismatch,n=len(rows),base=st,seconds=A.N.sync()-timing)
    R.verify(d,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/72limitB.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+420000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('72b-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
