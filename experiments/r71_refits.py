"""71A. Randomized paired optical refits. No labels and no held cameras.
Each optical run reuses only the fixed incidence and geometry."""
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R71A'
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
    trip,w,h=B.inputs(n);s,y,m,median=ref(n,'Fine');u,t,r,_=ref(n,'WideT')
    assert torch.equal(u,s) and not (m&~r).any()
    d=ROOT/f'scan{n}';req=dict(code=P,scan=n,fine=FINE,wide=WIDE,front=h)
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    pool=r&~m
    ix=torch.arange(m.numel(),device=m.device).view_as(m)
    cell=((ix//672)%504)*16//504*21+(ix%672)*21//672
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
    print('REPLAY',n,mismatch,int(pool.sum()),flush=True)
    assert mismatch<.005
    save(d/'baseline.npz',z=k.arr(z0),pool=pool.cpu().numpy())
    for draw in range(-1,32):
        seed=71010000+n*100+draw
        rng=torch.Generator(device=s.device).manual_seed(seed)
        sel=pool.clone();rnd=torch.zeros_like(m);scr=s*1000.
        for i in range(3):
            if draw>=0:
                mask=torch.randperm(336,device=s.device,generator=rng)<168
                sel[i]&=mask[cell[i]]
            ids=torch.where(sel[i].flatten())[0];cnt=len(ids)
            movable=torch.where(~r[i].flatten())[0]
            assert len(movable)>=cnt
            rnd[i].view(-1)[movable[torch.randperm(len(movable),device=s.device,generator=rng)[:cnt]]]=True
            res=(t[i]-s[i]*1000.).flatten()[ids]
            scr[i].view(-1)[ids]+=res[torch.randperm(cnt,device=s.device,generator=rng)]
        assert rnd.sum()==sel.sum() and not (m&(sel|rnd)).any()
        keys=dict(Real=(t,sel),Same=(s*1000.,sel),Shuffled=(scr,sel),Random=(s*1000.,rnd))
        if draw<0:keys=dict(Real=keys['Real'],Same=keys['Same'],Repeat=(t,torch.zeros_like(sel)))
        payload={'sel':np.packbits(sel.cpu().numpy()),'rnd':np.packbits(rnd.cpu().numpy())}
        for label,(val,active) in keys.items():
            target=torch.where(active,val,ori)
            assert torch.equal(target[m],y[m]) and torch.isfinite(target).all() and (target>=0).all()
            z,info=fit(target);id0=(z!=z0).flatten().nonzero().flatten()
            payload[label+'Id']=id0.int().cpu().numpy();payload[label+'Val']=k.arr(z.flatten()[id0])
            rows.append(dict(scan=n,draw=draw,seed=seed,tag=label,num=int(active.sum()),changes=len(id0),hash=k.rawsha(k.arr(z)),**info))
        np.savez_compressed(d/f'grid{draw}.npz',**payload)
        used=sum(p.stat().st_size for p in d.glob('*.npz'))
        print('DRAW',n,draw,len(rows),used,A.N.sync()-timing,flush=True)
        assert used<117000000
    R.table(d/'detail.csv',rows)
    R.seal(d,req,B.allfiles(d),mismatch=mismatch,n=len(rows),base=st,seconds=A.N.sync()-timing)
    R.verify(d,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/71limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+480000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('71-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
