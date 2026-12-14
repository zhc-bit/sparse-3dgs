"""R36A. Form physically occluded alternatives from the three frozen depth charts.
All array indices persist through the compact conditional model export.
"""
from .r36_state import *
from .r35_cap import PROGRAM35,bound35,old,TOL35,Device
from . import r35_cap as proof, r35_query as edgecode
from .r33_order import incidence
TRIALS={'Raw':'N','Chart':'N','Old':'N','Near':'N','Tangent':'T','Far':'F',
        'SumN':'N','SumT':'T','ChoiceN':'N','ChoiceT':'T'}
CERT=['Near','Tangent','Far','SumN','SumT','ChoiceN','ChoiceT','Old']
def radial36(z,idx,hop,ok):
    # idx is the nearest stable background source in the chart, indexed by the target pixel.
    dst=torch.where(ok.flatten())[0]
    src=idx.flatten()[dst];length=hop.flatten()[dst].long()
    step=(src-dst)//length
    assert ((step.abs()==1)|(step.abs()==W)).all() and torch.equal(step*length+dst,src)
    sx,sy=src%W,src//W
    dx=torch.where(step.abs()==1,step,0)
    dy=torch.where(step.abs()==W,step.sign(),0)
    r=torch.arange(1,7,device=z.device)[:,None]
    x=sx+r*dx;y=sy+r*dy
    anchor=z.flatten()[src];base=z.flatten()[dst]
    samples=z[y.clamp(0,H-1),x.clamp(0,W-1)]
    valid=(x>=0)&(x<W)&(y>=0)&(y<H)&((samples-anchor).abs()<=(.002+.001*r))
    # Stop on the first inconsistent sample instead of skipping an intervening edge.
    valid=valid.int().cumprod(0).bool()
    slope=(samples.reciprocal()-anchor.reciprocal())/r.float()
    med=torch.nanmedian(slope.masked_fill(~valid,float('nan')),0).values.nan_to_num()
    pred=(anchor.reciprocal()-med*length).clamp_min(.01).reciprocal()
    res=(anchor.reciprocal()+med*r.float()).clamp_min(.01).reciprocal()-samples
    local=(res.abs().masked_fill(~valid,0).amax(0)<.002)&(valid.sum(0)>=3)
    local&=((pred-anchor).abs()<=.012)&(pred>base+.005)
    return dst,src,length,valid.sum(0),med,local,pred

def generate36(w,seed):
    trays={k:[] for k in 'NTF'};pieces=[]
    for i,(k,e) in enumerate(zip(w['K'],w['E'])):
        z=T(w['z'][i]);idx,hop,ok=depth_edge(z)
        dst,src,length,support,slope,local,pred=radial36(z,idx,hop,ok)
        z0=z.flatten()[src];col=(T(w['rgb'][i])/255.).view(-1,3)[idx]
        near,valid=form(z.flatten()[idx],k,e,col,flat=True,alpha=.86)
        assert valid.all()
        G=take35(near,dst);center=(-T(e)[:3,3]@T(e)[:3,:3])[None]
        def shift(value):
            # Fixed tangent axes, scales, colour, alpha and identity. Only move the centre.
            x=center+(G[0]-center)*(value/z0)[:,None]
            return (x.contiguous(),*G[1:])
        tan=shift(pred);far=shift(z0+.015)
        local&=depth_behind(tan[0],w)
        tan=(torch.where(local[:,None],tan[0],G[0]).contiguous(),*G[1:])
        for key,v in zip('NTF',(G,tan,far)):trays[key].append(v)
        pieces.append(dict(dst=dst+H*W*i,src=src+H*W*i,length=length,support=support,slope=slope,local=local,
               mm=1000*z0,delta=torch.where(local,1000*(pred-z0),0.),gap=1000*(z0-z.flatten()[dst])))
    layers={k:fuse(v) for k,v in trays.items()};diag={k:torch.cat([p[k] for p in pieces]) for k in pieces[0]}
    m=depth_behind(layers['N'][0],w);ix=torch.where(m)[0];limit=3*H*W//20
    if len(ix)>limit:ix=ix[T(np.sort(np.random.default_rng(seed).choice(len(ix),limit,replace=False)),torch.long)]
    layers={k:take35(v,ix) for k,v in layers.items()};diag={k:x[ix] for k,x in diag.items()}
    diag['far_ok']=depth_behind(layers['F'][0],w)
    assert depth_behind(layers['T'][0],w).all()
    diag['id']=ix
    info=dict(edge=len(m),behind=int(m.sum()),cap=limit,picked=len(ix),active=int(diag['local'].sum()),
        far_out=int((~diag['far_ok']).sum()),abs_mm=float(diag['delta'].abs().sum())/max(1,int(diag['local'].sum())))
    return layers,diag,info

def limit36(n,w,M,layers,dev):
    near,alt,far=[layers[k] for k in 'NTF'];L=len(near[0])
    weight=near[0].new_ones(4,L);wf=torch.ones_like(weight);chart=weight[0].clone()
    flags=torch.zeros(L,dtype=torch.int32,device='cuda');loads=[]
    for tag,v,k,e,h,b in cameras36(n,w):
        cam=calibration(k,e,h,b);G=query(cam,M)
        if L:
            z=bound35(dev,G,near,alt,k,e,h,b,weight)
            # Reusing both slots gives the identical single-state constraint in the first slot.
            f=bound35(dev,G,far,far,k,e,h,b,wf)[0]
            old.grant(dev,cam,fuse([G,near]),len(G[0]),TOL35,flags,near[0].new_zeros(L))
            f['arm']='Shifted';z.append(f)
            for row in z:loads.append(dict(scan=n,lattice=tag,view=v,**row))
        if tag=='chart':chart=weight[0].clone()
        print('BUDGET36',n,tag,v,L,*[round(float(q.double().sum()),2) for q in weight],flush=True)
    a,b,c,d=weight
    assert (c<=d+1.e-5).all() and (d<=a+1.e-5).all() and (d<=b+1.e-5).all()
    return dict(Raw=torch.ones_like(a),Chart=chart,Old=(flags==0).float(),Near=a,Tangent=b,Far=wf[0],
        SumN=c,SumT=c,ChoiceN=d,ChoiceT=d),loads

@torch.no_grad()
def construct36(n,ns,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    arms=['Parent']+list(TRIALS)
    if saved36(n,tag,lock,arms):return
    d=out36(n,tag);files={};seed=360000+n
    w,M,err=base36(n,ns)
    layers,diag,stats=generate36(w,seed)
    print('GEOMETRY36',n,stats,'reproj',err,flush=True)
    t1=time.monotonic()
    dev=Device(d,PROGRAM35,('collect','budgets','levy35'))
    weights,rows=limit36(n,w,M,layers,dev);t2=time.monotonic()
    bank=dict(mode=TRIALS,layers=layers,weight=weights,anno=diag)
    savebank36(d,files,bank)
    if rows:table(d/'loads.csv',rows)
    check=identity36(bank)
    bank=readbank36(d,files['bank.npz'],TRIALS)
    assert identity36(bank)==check
    trace=[];audit=[]
    for label in TRIALS:
        a=bank['weight'][label];assert (a>=0.).all() and (a<=1.).all()
        trace.append(dict(scan=n,arm=label,role=TRIALS[label],n=len(a),mass=float(a.double().sum()),
            disabled=int((a*.86<1/255.).sum()),free=int((a==1).sum()),shrunk=int((a<1).sum()),
            slope_mass=float(a[diag['local']].double().sum()),**stats))
    table(d/'counts.csv',trace)
    for scale,v,k,e,h,b in cameras36(n,w):
        cam=calibration(k,e,h,b);G=query(cam,M);ref=read36(cam,G)
        for label in TRIALS:
            img=read36(cam,compose36(G,layer36(bank,label)))
            eff=effect36(ref,img)
            invalid=bool(eff['hit'] or eff['depth'] or max(eff['rgb'],eff['alpha'])>TOL35+2.e-4/.14+1.e-5)
            audit.append(dict(scan=n,arm=label,lattice=scale,view=v,strict=int(label in CERT),bad=int(invalid),**eff))
        table(d/'safety.csv',audit)
    decisions={label:bool(label not in CERT or not any(s['bad'] for s in audit if s['arm']==label)) for label in arms}
    violations=sum(int(not v) for v in decisions.values())
    print('CERT36',n,violations,decisions,round(time.monotonic()-tic,1),flush=True)
    finish36(n,tag,d,files,__file__,tic,arms=arms,lock=lock,mode=TRIALS,strict=CERT,accepted=decisions,
        stats=stats,seed=seed,type='extension',trunk=trunk36(ns),basis='Risk4',id_hash=check,
        violations=violations,source_error=err,projection=t1-tic,solve=t2-t1,guard=time.monotonic()-t2,
        proof=io.sha(Path(proof.__file__)),proposal=io.sha(Path(edgecode.__file__)),device=dev.sha)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
    assert set(a.scan)<=set(ns)
    lock=freeze36([trunk36(ns),past.source(ns[0],'34E')[0]],ns)
    for n in a.scan:construct36(n,ns,a.out,lock)
