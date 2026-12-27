"""77A. Causal dissection of measured residuals in the unchanged
first-hit model. No model selection, no post-hoc regions, no references."""
from itertools import permutations,product
from r53_build import parent
from r58_exchange import stereo,G
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R77A'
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
def read_at(bank,field):
    out=[]
    for i in range(3):
        pair=[]
        for j in range(3):
            if i==j:continue
            a=bank[i,j]
            keep=a[field]
            pair.append((keep,a['d']))
        (x,a),(y,b)=pair
        num=x.float()+y.float()
        ok=(x|y)&~(x&y&((a-b).abs()>1.75))
        value=(x*a+y*b)/num.clamp_min(1.)
        out.append((torch.where(ok,value,0.),ok))
    return tuple(map(torch.stack,zip(*out)))
def one(n,e):
    trip,w,h=B.inputs(n);s,y,m,median=ref(n,'Fine');src,u,c,v=parent(n,w,h)
    d=ROOT/f'scan{n}';req=dict(code=P,scan=n,fine=FINE,front=h)
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    big=stereo(w,K,im,z,load(src/'stereo-U70/measurement.npz'))
    small={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    def group(field):
        x,l=read_at(big,field);b,t=read_at(small,field)
        return z*1000.+torch.where(l,x,b),(l|t)&~m
    f,fd=group('folded');v,vd=group('valid');vd&=~fd;rest=~m&~fd&~vd
    root=J/f'results/R70A/scan{n}';doc=read(root/'sealed.json',read(root.parent/'dev-sealed.json')[str(n)])
    old=load(R.match(root/'OpenFold-state.npz',doc['tables']['OpenFold-state.npz']))
    assert torch.equal(T(old['mask']).bool(),m|fd) and torch.equal(T(old['target']),torch.where(fd,f,y))
    assert torch.equal(s,T(old['z']))
    near=fd&(f-s*1000.<-2.5);far=fd&(f-s*1000.>2.5);close=fd&~(near|far)
    bins=[near,close,far];assert torch.equal(near|close|far,fd)
    cert=fd
    print('LAYERS',n,*[int(a.sum()) for a in bins],flush=True)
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
    save(d/'baseline.npz',z=k.arr(z0),pool=cert.cpu().numpy(),layer=(near.int()+2*close.int()+3*far.int()).byte().cpu().numpy())
    rng=torch.Generator(device=s.device).manual_seed(770100+n)
    shape=s*1000.;used=0
    choices={}
    for flat in product('0SP',repeat=3):
        target=ori
        for key,mask in zip(flat,bins):
            if key!='0':target=torch.where(mask,shape if key=='S' else f,target)
        choices['G'+''.join(flat)]=target
    assert torch.equal(choices['GPPP'][fd],f[fd])
    for draw in range(-1,32):
        keys=choices
        if draw>=0:
            alt=ori.clone()
            for mask in bins:
                for i in range(3):
                    ix=mask[i];delta=(f[i]-shape[i])[ix];order=torch.randperm(len(delta),device=s.device,generator=rng)
                    alt[i][ix]=shape[i][ix]+delta[order]
            assert torch.equal(alt>0.,fd|m) and (alt[fd]>1.).all()
            keys=dict(Within=alt)
        payload={}
        for label,target in keys.items():
            active=(target>0.)&~m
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
    path=J/'logs/77limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+400000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('77a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
