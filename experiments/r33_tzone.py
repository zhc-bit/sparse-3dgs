"""R33T. Explain measured NVS failures without labeling unsupported pixels as hidden.
Uses sealed E2 predicted tensors only. No outputs may enter inference.
"""
from .r33_full import *
from .r32_sources import camera
from .r33_challenge import photos
import csv,itertools
ZONE=('outside','ambiguous','blocked','cropped','single','multi','unknown')
CASE=('void','faint','thin','early','late','mid','no_gt')
def attribution(w,n,k,e,y,sets):
    # Raw DTU camera z in mm. K/E from the same hashed calibration as the source.
    fg=sets['fg'][0];inner=sets['core'][0][fg]
    val=y[fg].double();yy,xx=torch.where(fg)
    uv=torch.stack([xx,yy,torch.ones_like(xx)],-1).double()
    mat=lambda a:T(a,torch.float64)
    X=((uv@torch.linalg.inv(mat(k)).T)*val[:,None]-1000*mat(e[:3,3]))@mat(e[:3,:3])
    a,b=camera(n,SOURCES)
    train=np.einsum('ij,vjk->vik',np.diag([1160/672,870/504,1]),w['K'])
    np.testing.assert_allclose(w['E'],b,atol=1.e-6,rtol=0)
    counts=torch.zeros((6,len(uv)),device=val.device,dtype=torch.int32);hashes={}
    for i,src in enumerate(SOURCES):
        ref,h=referee(n,src);hashes[str(src)]=h
        z=mat(ref);p=X@mat(b[i,:3,:3]).T+1000*mat(b[i,:3,3])
        u=(p@mat(a[i]).T)[:,:2]/p[:,2:].clamp_min(.001)
        r=(p@mat(train[i]).T)[:,:2]/p[:,2:].clamp_min(.001)
        ok=(p[:,2]>0)&(u[:,0]>=0)&(u[:,1]>=0)&(u[:,0]<1599)&(u[:,1]<1199)
        actual=ok&(r.min(1).values>=0)&(r[:,0]<1159)&(r[:,1]<869)
        x,v=u.round().long().T;x=x.clamp(0,1599);v=v.clamp(0,1199)
        t=z[v,x];hit=ok&(t>0)&((t-p[:,2]).abs()<=5)
        x,v=u.floor().long().T;x=x.clamp(0,1598);v=v.clamp(0,1198)
        ranges=torch.stack([z[v+y1,x+x1] for x1,y1 in itertools.product((0,1),repeat=2)])
        occ=ok&(ranges.min(0).values>0)&((p[:,2]-ranges.max(0).values)>5)
        strict=ok&(ranges.min(0).values>0)&((ranges-p[:,2]).abs().max(0).values<=5)
        edge=actual&((r.min(1).values<24)|(r[:,0]>=1135)|(r[:,1]>=845))
        counts+=torch.stack([ok,occ,hit,hit&actual,hit&actual&edge,strict&actual]).int()
    ok,occ,vis,seen,border,strong=counts
    status=torch.zeros_like(seen)
    status[ok>0]=1
    # Only three fully in-frame and consistently occluded raw views support this label.
    status[occ==3]=2;status[vis>0]=3;status[seen>0]=4;status[seen>=2]=5;status[val<=0]=6
    return dict(index=(2*status+inner).long(),z=val,edge=(border>0)&(border==seen)&(val>0),
        strict=(strong>0)&(val>0),hashes=hashes)
def compare_readout(n,label,v,aux,c,z,alpha,truth,ref):
    E=(c-truth).square().mean(1)
    norm=((c/alpha[:,None].clamp_min(.1)).clamp(0,1)-truth).square().mean(1)
    hit=z>.01;err=z.double()*1000.-aux['z'];known=aux['z']>0
    mid=err.abs()<=5.
    state=torch.full_like(aux['index'],6)
    state[mid&known]=5;state[(err< -5)&known]=3;state[(err>5)&known]=4
    state[alpha<.9]=2;state[~hit]=1;state[alpha<.001]=0
    se,sh,sm=ref
    cols=dict(n=torch.ones_like(E),sse=E,unit=norm,shared=se,net=E-se,harm=(E-se).clamp_min(0),help=(se-E).clamp_min(0),
        alpha=alpha,edge=aux['edge'],strict=aux['strict'],miss=~hit,refmiss=~sh,extra=(~hit)&sh,fill=hit&~sh,
        middle=mid&hit&known,refmid=sm,edge_loss=(E-se)*aux['edge'],strict_loss=(E-se)*aux['strict'])
    idx=aux['index']*len(CASE)+state
    m=len(ZONE)*len(CASE)*2
    val=torch.stack([torch.bincount(idx,weights=x.double(),minlength=m) for x in cols.values()],1).cpu().numpy()
    assert int(val[:,0].sum())==len(E)
    rows=[]
    for j,r in enumerate(val):
        if r[0]==0:continue
        g,t=divmod(j,len(CASE));i,u=divmod(g,2)
        rows.append(dict(scan=n,arm=label,camera=v,region='core' if u else 'outer',zone=ZONE[i],case=CASE[t],
           **dict(zip(cols,r.tolist()))))
    return rows
@torch.no_grad()
def analyze(n,tag,src,keys,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    root,receipt0,h=receipt(n,src);assert lock[str(n)]==h
    if (scene(n,tag)/'sealed.json').exists():
        assert receipt(n,tag)[1]['lock']==lock
        sealed(n,tag,'zone.csv');return
    d=out(n,tag);files={};rows=[]
    manifest=scoped(home()/'audit'/'transfermasks'/'source.json')
    io.verified(manifest,receipt0['manifest'])
    bank,proof=test_inputs(n,manifest);assert receipt0['proof']==proof
    repo=scoped(folder('R2')/'src/MAtCha-official')
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    w=get(n,source(n)[0],'full_std')
    with sealed(n,src,'fingerprint.csv').open() as f:
        fp={(a['arm'],int(a['view'])):a for a in csv.DictReader(f)}
    ref={};areas={}
    for v,k,e,im,y,sets in bank:
        areas[v]=attribution(w,n,k,e,y,sets)
    for label in keys:
        s,key=receipt0['arms'][label]
        assert receipt0['lock'][s][str(n)]==receipt(n,s)[2]
        if s.startswith('33MCheck'):
            info=origin33(n)[1];assert info==receipt(n,s)[1]['models']
            model=official_model(info,key,GaussianModel);func=photometric
        else:
            _,model,ids=predict(n,s,key);func=scaled
        for v,k,e,im,y,sets in bank:
            z,rgb,_,alpha,dt=func(k,e,1200,1600,model,1)
            p=fp[label,v]
            assert msha(z)==p['median'] and msha(alpha)==p['alpha'] and msha(rgb)==p['rgb'],(n,v,label)
            mask=sets['fg'][0];aux=areas[v]
            c=rgb[mask].clamp(0.,1.);z=z.squeeze()[mask];alpha=alpha.squeeze()[mask];truth=im[mask]
            if label=='shared':
                ref[v]=((c-truth).square().mean(1),z>.01,(z>.01)&(aux['z']>0)&((z.double()*1000.-aux['z']).abs()<=5))
            rows+=compare_readout(n,label,v,aux,c,z,alpha,truth,ref[v])
        del model
        table(d/'zone.csv',rows)
        a=[r for r in rows if r['arm']==label and r['region']=='core']
        print('TEST',n,label,*[round(sum(x[j] for x in a),3) for j in ('n','sse','unit','net','extra','fill')],
              round(time.monotonic()-tic,2),flush=True)
    finish(n,tag,d,files,__file__,parent=src,lock=lock,arms=keys,truth=areas[SIDES[0]]['hashes'],
       seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=TRANSFER)
    p.add_argument('--src',default='33TLightFull');p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+',default='shared native middle bothrgb plainrgb multirgb static forwrgb single simple noorgb centrgb forwrgbNear simpleNear noorgbNear'.split())
    a=p.parse_args();assert a.arms[0]=='shared'
    io.verified(home()/'33TSeal/frozen.json','21066040020f184eb71de658d8d913f5ca78d0fd6ff395f35b34ec192ceaace0')
    cv2.setNumThreads(1);torch.set_num_threads(1);lock=freeze(a.src,TRANSFER)
    for n in a.scan:analyze(n,a.out,a.src,a.arms,lock)
