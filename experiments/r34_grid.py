"""R34A. Two fixed calibrated common output grids. One mesh per field of view and model."""
from .r34_read import *
@torch.no_grad()
def collect34(n,dst,arms,lock,grid_type):
    precise();torch.cuda.reset_peak_memory_stats()
    for src,h in lock.items():assert receipt(n,src)[2]==h[str(n)]
    if (scene(n,dst)/'sealed.json').exists():
        d,q,h=receipt(n,dst);assert q['lock']==lock and q['pairs']==arms and q['grid']==grid_type
        for p,h in q['files'].items():io.verified(d/p,h)
        return
    d=out(n,dst);files={};tic=time.monotonic();rows=[];bank={}
    ref=(source(n) if grid_type=='full' else source(n,'34E') if grid_type=='resolved' else crop_source(n))[0]
    w=get(n,ref,'full_std');h,b=w['z'].shape[-2:]
    repo=scoped(folder('R2')/'src/MAtCha-official')
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    assert (h,b)==(504,672)
    for label,(s,k) in arms.items():
        if s.startswith(('33MCheck','34M')):
            if s.startswith('34M'):
                from .r34_matcha import identification
                info=identification(n,s)[1]
            else:info=origin33(n)[1]
            assert info==receipt(n,s)[1]['models']
            model=official_model(info,k,GaussianModel);func=photometric
        else:
            _,model,ids=predict(n,s,k);func=scaled
        pack=[]
        for i,(K,E) in enumerate(zip(w['K'],w['E'])):
            z,c,_,a,dt=func(K,E,h,b,model,1);pack.append(arr(z))
            refim=T(w['rgb'][i])/255.;err=(c.clamp(0,1)-refim).square().mean()
            rows.append(dict(scan=n,arm=label,source=SOURCES[i],grid=grid_type,hit=int((z>0).sum()),n=z.numel(),
                ms=1000.*dt,mse=float(err),psnr=float(-10*torch.log10(err)),mean_alpha=float(a.mean())))
        zz=np.stack(pack)
        assert zz.shape==w['z'].shape and np.min(zz)>=0 and np.isfinite(zz).all()
        if grid_type==('resolved' if s.startswith('34E') else 'full') and s.startswith('34') and receipt(n,s)[1].get('type') in ('photo','light','joint'):
            np.testing.assert_array_equal(zz,get(n,s,k)['z'])
        archive(d,files,label,z=zz)
        bank[label]=r7_mesh.write_mesh(d/(label+'.ply'),grid(w,zz));files[label+'.ply']=bank[label]['sha']
        if grid_type=='crop' and s.startswith('33MCheck'):
            assert bank[label]['sha']==receipt(n,s)[1]['bank']['gridN' if k=='native' else 'gridS']['sha']
        table(d/'source.csv',rows)
        print('GRID',n,label,bank[label]['faces'],round(time.monotonic()-tic,2),flush=True);del model
    finish(n,dst,d,files,__file__,lock=lock,pairs=arms,arms=list(arms),bank=bank,grid=grid_type,
        reference=receipt(n,ref)[2],seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(arms),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',type=int,nargs='+',choices=SPLIT,required=True)
    p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--grid',choices=['full','crop','resolved'],required=True)
    a=p.parse_args();arms,lock=args34(a)
    for n in a.scan:collect34(n,a.out,arms,lock,a.grid)