"""32C0. Source ablation intervals as deformation bases for a real Gaussian field.
No geometry labels, side photos, previous models, or metrics enter fitting.
"""
from .r32_paired import *
from . import r22_fit,r23_fit,r7_mesh
from unittest.mock import patch

PLAIN=('raw','dascale','fine','median')
MODES=dict(paint=('none','cross'),free=('free','cross'),mid=('atlas','cross'),
           edge=('atlas','cross'),roll=('atlas','cross'),noise=('atlas','cross'),
           size=('span','cross'),selfedge=('atlas','all'))
def arr(x):return x.detach().contiguous().cpu().numpy()
def bases(n,src):
    a=get(n,src,'full_std');z=T(a['z']);v,h,w=z.shape
    assert tuple(a['ids'])==SOURCES and v==3
    scaled=get(n,src,'full_native')
    hi=get(n,src,'full_hi')
    for m in [scaled,hi]:
        np.testing.assert_array_equal(m['ids'],a['ids'])
        np.testing.assert_allclose(m['E'],a['E'])
    np.testing.assert_array_equal(scaled['rgb'],a['rgb'])
    uv=uvgrid(h,w)
    fine=torch.stack([sample(T(x),((uv@torch.linalg.inv(T(k)).T)@T(l).T)[...,:2])
             for x,k,l in zip(hi['z'],a['K'],hi['K'])])
    pairs={}
    for i in SOURCES:
        for mode in ['std','reverse']:
            b=get(n,src,'p'+str(i)+'_'+mode)
            assert tuple(b['ids'])==tuple(v for v in SOURCES if v!=i)
            for j,u in enumerate(b['ids']):
                ix=SOURCES.index(u)
                np.testing.assert_equal(b['rgb'][j],a['rgb'][ix])
                np.testing.assert_allclose(b['K'][j],a['K'][ix])
                np.testing.assert_allclose(b['E'][j],a['E'][ix])
                pairs[i,u,mode]=T(b['z'][j])
    pack=lambda mode:torch.stack([torch.stack([pairs[i,u,mode] for i in SOURCES if i!=u]) for u in SOURCES])
    p,q=pack('std'),pack('reverse')
    mid=(p+q)*.5
    center=mid-z[:,None]
    radius=abs(p-q)*.5
    robust=center.sign()*(center.abs()-radius).relu()
    lo=torch.minimum(p,q);up=torch.maximum(p,q)
    assert (robust-(z[:,None].clamp(min=lo,max=up)-z[:,None])).abs().max()<1.e-6
    third=(fine-z)[:,None]
    combine=lambda x: (1000*torch.cat((x,third),1)).clamp(-15.9,15.9).contiguous()
    M=combine(robust)
    mats=dict(mid=combine(center),edge=M,noise=combine(center-robust),roll=M.roll((h//2,w//2),dims=(2,3)))
    stats=dict(internal=float((robust==0).float().mean()),mid=float(center.abs().median()*1000),
            radius=float(radius.median()*1000),edge=float(robust.abs().median()*1000))
    bank=dict(raw=a['z'],dascale=scaled['z'],fine=arr(fine),median=arr(torch.cat((z[:,None],mid),1).median(1).values))
    return a,bank,mats,stats

def grid(a,z):
    return [r7_mesh.grid_mesh(dict(K=k,w2c=e),zz) for k,e,zz in zip(a['K'],a['E'],z)]
def payload(n,tag,k):
    d,q,idx=receipt(n,tag);a=get(n,q['inputs'],'full_std')
    assert q['source']==receipt(n,q['inputs'])[2]
    b=get(n,tag,k);G=build(a,b['z'],b['rgb'])
    assert digest(G)==q['states'][k]['digest']
    return a,b,G
def solve(n,tag,src,keys):
    precise();torch.manual_seed(601);np.random.seed(601)
    d=out(n,tag);files={};rows=[];states={};t=time.monotonic()
    a,bank,mats,stats=bases(n,src)
    ref=receipt(n,src)[2];print('INTERVAL',n,stats,flush=True)
    w=dict(a,Z={'base':bank['raw']})
    directions=arr(mats['edge'].transpose(0,1))*.001+a['z'][None]
    with patch.object(r22_fit,'views',return_value=(w,directions,None,None,None)):
        m=r22_fit.Model(n,'base')
    for k in keys:
        initial=time.monotonic();opt=0.
        if k in PLAIN:
            z=bank[k];col=arr(m.rgb)
        else:
            mode,observe=MODES[k];m.baseline_modes=mats.get(k,mats['edge'])
            ctx=dict(input=ref,code=io.sha(Path(__file__)),steps=180,arm=k,observe=observe,mode=mode)
            with patch.dict(r23_fit.ARMS,{k:(mode,'none',observe)}),patch.object(r23_fit,'coupling',lambda m,o,delta,j:delta.new_zeros(())):
                r23_fit.train(m,d,k,180,ctx)
            done=io.read(d/k/'done.json');files[k+'/done.json']=io.sha(d/k/'done.json')
            opt=done['seconds']
            for f,h in done['files'].items():io.verified(d/k/f,h)
            with np.load(d/k/'state.npz',allow_pickle=False) as b:
                z=a['z']+.001*b['delta'];col=b['rgb']
        assert np.isfinite(z).all() and np.min(z)>.01
        archive(d,files,k,z=z,rgb=col)
        G=build(a,z,col)
        mesh=r7_mesh.write_mesh(d/(k+'.ply'),grid(a,z))
        files[k+'.ply']=mesh['sha'];states[k]=dict(digest=digest(G),mesh=mesh)
        row=dict(scan=n,arm=k,points=len(G[0]),vertices=mesh['vertices'],faces=mesh['faces'],
                 move=float(abs(z-a['z']).mean()*1000.),paint=float(abs(col-arr(m.rgb)).mean()),
                 opt_seconds=opt,seconds=time.monotonic()-initial,**stats)
        rows.append(row);table(d/'fit.csv',rows)
        print('OUTPUT',n,k,mesh['vertices'],round(row['move'],4),round(row['seconds'],2),flush=True)
    finish(n,tag,d,files,__file__,source=ref,inputs=src,arms=list(keys),states=states,seconds=time.monotonic()-t,
           peak=torch.cuda.max_memory_allocated(),interval=stats)
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,type=int,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--source',required=True)
    p.add_argument('--arms',nargs='+',choices=PLAIN+tuple(MODES),default=PLAIN+tuple(MODES))
    a=p.parse_args()
    for n in a.scan:solve(n,a.out,a.source,a.arms)
