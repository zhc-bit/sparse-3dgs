"""R34A. Paired held-camera readout after sealing all predictions. 
Same full-sensor RGB and scene mask for both chart apertures. No score-time adaptation.
"""
from .r33_full import *
from .r33_eval import predict as previous_model
from .r34_light import *
import sys,subprocess,csv

def predict(n,tag,k):
    if tag.startswith('33'):return previous_model(n,tag,k)
    q=receipt(n,tag)[1]
    if q['type']=='sparse':
        a=get(n,tag,k)
        G=tuple(T(a[j]) for j in 'XQSCA')
        assert digest(G)==q['states'][k]['digest']
        return None,G,None
    if q['type']=='photo':
        w,a,G=full_payload(n,tag)
        if k=='raw':G=build(w,w['z'],T(w['rgb'])/255.)
        assert k in ['middle','raw'] and digest(G)==q['states'][k]['digest']
        return w,G,idmap(T(w['z']))
    if q['type']=='joint':return load_joint(n,tag,k)
    if q['type']=='light':return load_light(n,tag,k)
    from .r34_fusion import load_visibility
    return load_visibility(n,tag,k)
def access(ns):
    if ns==TRANSFER:
        q=io.read(home()/'34TSeal/frozen.json')
        assert q['scenes']==list(ns)
    else:assert ns==DEV
def args34(d):
    ns=DEV if set(d.scan)<=set(DEV) else TRANSFER;assert set(d.scan)<=set(ns);access(ns)
    arms={}
    for arm in d.arms:
        label,s,k=arm.split('/')
        assert all(u.replace('_','').isalnum() for u in (label,s,k)) and label not in arms
        arms[label]=[s,k]
    lock={s:freeze(s,ns) for s in sorted({x[0] for x in arms.values()})}
    torch.set_num_threads(1);cv2.setNumThreads(1)
    return arms,lock
@torch.no_grad()
def run(n,dst,arms,lock,manifest):
    precise();torch.cuda.reset_peak_memory_stats()
    for src,h in lock.items():assert receipt(n,src)[2]==h[str(n)]
    if (scene(n,dst)/'sealed.json').exists():
        d,q,h=receipt(n,dst);assert q['lock']==lock and q['arms']==arms
        for p,h in q['files'].items():io.verified(d/p,h)
        return
    d=out(n,dst);files={};tic=time.monotonic();rows=[];renders=[]
    repo=scoped(folder('R2')/'src/MAtCha-official')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    sanity=dict(raster=raster_self_check(torch),ssim=test_ssim())
    bank,proof=test_inputs(n,manifest)
    for vid,K,E,im,y,sets in bank:
        b=sets['fg'][0]&(~sets['inner'][0])
        valid=(fn.avg_pool2d(b.float()[None,None],11,stride=1)[0,0]>.9999)
        assert b.any() and valid.any(),(n,vid)
        sets['outer']=(b,valid)
    print('CALIBRATED',n,sanity,flush=True)
    for label,(source_tag,key) in arms.items():
        f=d/(label+'-stage.json')
        ident=dict(lock=lock,pair=[source_tag,key],code=io.sha(Path(__file__)),proof=proof)
        if f.exists():
            q=io.read(f);assert q['ident']==ident
            for name,h in q['files'].items():io.verified(d/name,h)
        else:
            photos={};results=[];hashes=[]
            if key in ('native','shared') and source_tag.startswith(('33MCheck','34M')):
                if source_tag.startswith('34M'):
                    from .r34_matcha import identification
                    info=identification(n,source_tag)[1]
                else:info=origin33(n)[1]
                assert info==receipt(n,source_tag)[1]['models']
                model=official_model(info,key,GaussianModel);func=photometric
            else:
                _,model,ids=predict(n,source_tag,key);func=scaled
            for v,k,e,im,y,sets in bank:
                z,rgb,area,alpha,dt=func(k,e,1200,1600,model,1)
                assert torch.equal(rgb,area)
                results+=measure(n,label,v,dt,rgb,z,alpha,im,y,sets)
                save_preview(d,label,v,rgb.clamp(0,1),photos)
                hashes.append(dict(scan=n,arm=label,view=v,alpha=msha(alpha),median=msha(z),rgb=msha(rgb)))
            del model
            q=dict(ident=ident,files=photos,rows=results,hashes=hashes)
            io.put(f,q)
        files.update(q['files']);files[f.name]=io.sha(f)
        rows+=q['rows'];renders+=q['hashes']
        table(d/'full.csv',rows);table(d/'fingerprint.csv',renders)
        a=[r for r in q['rows'] if r['part']=='fg']
        print('FULL',n,label,*[round(float(np.mean([i[x] for i in a])),5) for x in ('psnr','ssim','L5','L200')],
              round(time.monotonic()-tic,2),flush=True)
    finish(n,dst,d,files,__file__,lock=lock,arms=arms,manifest=io.sha(manifest),sanity=sanity,proof=proof,
         seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',type=int,nargs='+',choices=SPLIT,required=True)
    p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+',required=True)
    a=p.parse_args();arms,lock=args34(a)
    masks='masks' if set(a.scan)<=set(DEV) else 'transfermasks'
    manifest=scoped(folder('R33')/'audit'/masks/'source.json')
    for n in a.scan:run(n,a.out,arms,lock,manifest)
