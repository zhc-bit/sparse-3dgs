"""112A. Separate center displacement, reprojection and extinction refit at the actually selected event."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R112A'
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
from r58_exchange import G,extra
from itertools import permutations
H=A.H
def matches(w,trip,d):
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.;z=T(w['center'])+.001*d
    m=k.measure39(0,w,K,im,z)
    small={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    for i,j in small:G.cycle(z,small,i,j)
    obs=extra(G.stack_33(w,small),dict(d=m['cycle'],valid=m['cycle_valid']))
    state=dict(z=k.arr(z),delta=k.arr(d))
    a,y,b,counts=k.refine39(0,w,state,obs,[])
    return z,obs,a,y,b
from experiments import r32_transport as TR
def links109(n,w):
    K,E,z=map(T,(w['K'],w['E'],w['z']))
    pairs=load(J/f'results/48-inputs/scan{n}/pairs.npz')
    q={}
    for i,j in permutations(range(3),2):
        key=f'e{i}{j}_'
        q[i,j]={t:T(pairs[key+t]) for t in ('zero','neutral','cycle_score')}
        q[i,j]['neutral']=q[i,j]['neutral'].bool()
    fields,links,_,_=TR.reduce32(w,q,'zero')
    assert torch.equal(fields['keep'],T(w['keep']).bool())
    h,b=z.shape[1:];uv=G.uvgrid(h,b);rows=[]
    gen=torch.Generator(device='cuda').manual_seed(109010+n)
    for i,j,xy,m,initial,dst,A0 in links:
        ok=m>0.;x,y=xy[ok].unbind(1);ids=ok.flatten().nonzero().flatten()+i*h*b
        u=x.floor().long();v=y.floor().long();a=x-u;b1=y-v
        wt=torch.stack([(1.-a)*(1.-b1),a*(1.-b1),(1.-a)*b1,a*b1],1)
        jj=lambda s,t:(v+t).clamp(0,h-1)*b+(u+s).clamp(0,b-1)+j*h*b
        picks=torch.stack([jj(0,0),jj(1,0),jj(0,1),jj(1,1)],1)
        d0=uv[ok]@torch.linalg.inv(K[i]).T@E[i,:3,:3]
        d1=torch.stack([x,y,torch.ones_like(x)],1)@torch.linalg.inv(K[j]).T@E[j,:3,:3]
        X=q[i,j]['zero'][ok]
        c0=-E[i,:3,3]@E[i,:3,:3];c1=-E[j,:3,3]@E[j,:3,:3]
        Y=(X*d0.mv(E[j,2,:3])+c0.dot(E[j,2,:3])+E[j,2,3])
        err=(c0+X[:,None]*d0-c1-Y[:,None]*d1).abs().amax()
        assert err<2.e-5 and torch.allclose(wt.sum(1),torch.ones_like(x),atol=1.e-6)
        per=torch.randperm(len(x),device=x.device,generator=gen)
        rows.append((ids,picks,wt,.5*m[ok],X,Y,d0.square().sum(1),d1.square().sum(1),-(d0*d1).sum(1),d0.mv(E[j,2,:3]),per))
        print('PAIR109',i,j,len(x),float(err),flush=True)
    return [torch.cat(v) for v in zip(*[(*r[:-1],r[-1]+sum(len(k[0]) for k in rows[:ix])) for ix,r in enumerate(rows)])]
NAMES=['Fine','World','Source','Separate','Axis','Shuffle','Dose']
def positions109(w,z,s,o,edges):
    ids,picks,wt,conf,X,Y,Aa,Bb,Cc,proj,idx=edges
    valid=o['cycle_valid'];tex=T(w['rgb']).permute(0,3,1,2)/255.
    graph=[(a,q) for a,q,_ in RF.coeff32(tex,z,1,False)]
    data=torch.full((3,*z.shape),.09,dtype=z.dtype,device=z.device)
    data[0]=.004+valid.float();args=(data,graph,1.5,False,2.5)
    base=RF.diag33(*args)[0]
    diag={};deltas={}
    for tag in ['World']:
        a,b,c=Aa,Bb,Cc
        u,tgt,pair=picks,wt,Y
        if tag=='Source':b,c=0.*Bb,0.*Cc
        if tag=='Separate':c=0.*Cc
        if tag=='Axis':a,b,c=proj.square(),torch.ones_like(proj),-proj
        if tag=='Shuffle':u,tgt,pair=picks[idx],wt[idx],Y[idx]
        a,b,c=conf*a,conf*b,conf*c
        assert (a*b-c.square()).min()>-1.e-5
        def sample0(x):
            v=x.flatten();return v[ids],(v[u]*tgt).sum(1)
        def scatter(l,r,squared=False):
            out=torch.zeros_like(s).flatten()
            out.index_add_(0,ids,l)
            val=r[:,None]*(tgt.square() if squared else tgt)
            out.index_add_(0,u.flatten(),val.flatten())
            return out.reshape_as(s)
        def action(l,r):return scatter(a*l+c*r,b*r+c*l)
        def L(v):return action(*sample0(v))
        l,r=sample0(s)
        rhs=action(1000.*(X-l),1000.*(pair-r))
        D=base+scatter(a,b,True)
        def system(v):
            xx=v[None].expand_as(data)
            return RF.system(xx,*args)[0]+L(v)
        # Ray-chain adjoint and quadratic energy on two nonconstant probes.
        f=(s-z)*1000.;g=o['cycle'];lf,lg=L(f),L(g);left,right=sample0(f)
        Q=(a.double()*left**2+2.*c.double()*left*right+b.double()*right**2).sum()
        val=(lf.double()*f).sum()
        cross=((lf.double()*g).sum()-(lg.double()*f).sum()).abs()
        scale=((lf.double()*g).abs().sum()+(lg.double()*f).abs().sum()).clamp_min(1.)
        assert abs(Q-val)<1.e-5*(Q.abs()+1.) and cross<1.e-5*scale,(Q,val,cross)
        tr=[];x,r0=RF.pcg(rhs,D,system,160,tr)
        assert r0<.004 and torch.isfinite(x).all()
        topos=lambda q:z+.001*((s-z)*1000.+q).clamp(-12.,12.)
        p=topos(x)
        assert p.min()>.01
        return p,r0
def field112(e,w,p,y,m):
    g=F.build(w,p);base=F.reference_cam(w,g)
    bank=F.collect34w(e,0,w,g,y,m);F.mix_mats(w,g,base,bank)
    x0=torch.stack([g[0].new_full((len(g[0]),),q) for q in (.24,.86)])
    axes,stats=F.fit_w(0,e,bank,x0,'Risk4',[])
    return g[0],bank,axes
def fire112(e,bank,axes,idx):
    hits=[];ids=[]
    for q in bank:
        if q['s']!=1:continue
        assert q['view']==len(hits)
        x=torch.lerp(axes[0],axes[1],q['mix']).clamp(0.,.86)
        z=x.new_empty(q['n']);u=q['ptr'].new_empty(q['n'])
        e('onset',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],x,u,z,q['n'])
        v=torch.where(u>=0,q['ids'][u.clamp_min(0).long()],-1)
        assert ((v<0)==(z==0)).all()
        hits.append(z);ids.append(v)
    return torch.cat(hits)[idx],torch.cat(ids)[idx]
def one(n,e):
    trip,w,h=B.inputs(n)
    root=ROOT/f'scan{n}';path=J/f'results/R97A/scan{n}';prior=J/f'results/R109A/scan{n}'
    side=list(A.DEV).index(n)%2
    file=['even.json','odd.json'][side]
    pin=read(path.parent/file)[str(n)]
    old=read(prior.parent/file,['5c5e580465801388517c37e40fcd9195fa473dbcd152c6819754d1a22a13e9fc','3eff05a3a1b31b42c1e71dfa82cf3a5513251b9f17faef827f10b49ad30ad01f'][side])[str(n)]
    R.match(path/'verified.json',pin);R.verify(path)
    R.match(prior/'verified.json',old);r=R.verify(prior)
    assert r['request']['program']=='789209b0dad4bfa3aa29c6f4fdbd7726316ef003c7bcaf1cb754e6dfb773f3fe'
    req=dict(program=P,n=n,front=h,source=pin,trial=old)
    if (root/'verified.json').exists():R.verify(root,req);return
    R.put(root/'request.json',req);rows=[]
    idx=T(load(prior/'index.npz')['id'],torch.int64);assert len(idx)==31752
    save(root/'index.npz',id=k.arr(idx))
    axes=T(w['E'])[:,2,:3].contiguous()[idx//338688]
    links=links109(n,w)
    for perm in permutations(range(3)):
        for letter in 'UC':
            tag=letter+''.join(map(str,perm));src=load(path/(tag+'.npz'));d=T(src['step'])
            z,o,s,y,m=matches(w,trip,d);assert torch.equal(s,T(src['solver']))
            p,err=positions109(w,z,s,o,links)
            fields=[field112(e,w,t,y,m) for t in (s,p)]
            movement=(fields[1][0]-fields[0][0])*1000.
            data=[None]*8;ident=[]
            for i in range(2):
                for j in range(2):
                    a,ad=fire112(e,fields[i][1],fields[j][2],idx)
                    delta=(axes*movement[ad.long().clamp_min(0)]).sum(1)
                    delta=torch.where(ad>=0,delta,0.)
                    for h0 in (0,1):
                        data[h0+2*i+4*j]=a+(h0-i)*delta
                    if i==j:ident.append(ad)
            hits=torch.stack(data);ident=torch.stack(ident)
            assert torch.isfinite(hits).all()
            oldhits=T(load(prior/(tag+'.npz'))['hit'])
            bad=[float(((oldhits[j]-hits[v]).abs()>.01).float().mean()) for j,v in enumerate([0,7])]
            assert max(bad)<.005,bad
            save(root/(tag+'.npz'),hit=k.arr(hits),owner=k.arr(ident))
            rows.append(dict(scan=n,tag=tag,A=bad[0],B=bad[1],err=err,hash=k.rawsha(k.arr(hits))))
            print('SWAP112',n,tag,bad,flush=True);del fields,movement
    assert len(rows)==12 and sum(p.stat().st_size for p in root.glob('*'))<22200000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/108duA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+640000000+2480000000+110000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('112a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
