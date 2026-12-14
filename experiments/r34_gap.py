"""R34Gap. Account for the extra-camera residual with one frozen shared reference.
Scoring-side isolation. Uses sensor truth only after all corresponding predictions have been locked.
"""
from .r34_zone import *
from .r34_fov import bank34
from .r34_span import SIDE,ALL,target,ready
import argparse
def geometry(w,n,item,proofs):
    v,k,e,im,y,sets=item
    if 'core' not in sets:
        yy,xx=np.ogrid[:1200,:1600];focal=.5*(k[0,0]+k[1,1])
        p=(xx-k[0,2])/k[0,0]*focal+580
        q=(yy-k[1,2])/k[1,1]*focal+435
        core=(p>=0)&(p<1160)&(q>=0)&(q<870)
        sets['core']=(sets['fg'][0]&T(core,torch.bool),None)
    a=attribution(w,n,k,e,y,sets)
    if proofs:assert proofs==a['hashes']
    else:proofs.update(a['hashes'])
    return a
@torch.no_grad()
def analyze_gap(n,ns,dst,prev,root,lock,arms):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    parent=receipt(n,prev);assert parent[2]==lock[prev][str(n)]
    if (scene(n,dst)/'sealed.json').exists():
        q=receipt(n,dst)[1];assert q['lock']==lock and q['arms']==arms
        for name in q['files']:sealed(n,dst,name)
        return
    d=out(n,dst);files={};rows=[];src=parent[1];proofs={}
    bank,proof,_,_=bank34(n,ns,root)
    assert proof==src['proof']
    repo=scoped(folder('R2')/'src/MAtCha-official')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    w=get(n,source(n,'34E')[0],'full_std')
    areas={a[0]:geometry(w,n,a,proofs) for a in bank}
    ref={};fps={(x['arm'],int(x['view'])):x for x in load_rows(n,prev,'view_hashes')}
    scores={(x['arm'],int(x['camera'])):x for x in load_rows(n,prev,'views') if x['part']=='fg'}
    identity=dict(code=io.sha(Path(__file__)),parent=parent[2],truth=proofs,lock=lock,arms=arms,program=io.sha(Path(sys.modules[attribution.__module__].__file__)))
    assert next(iter(arms))=='shared'
    for label,(s,key,original) in arms.items():
        assert receipt(n,s)[2]==lock[s][str(n)]
        assert [s,key,original]==src['arms'][label]
        f=d/(label+'-area.json')
        if f.exists() and label!='shared':
            obj=io.read(f);assert obj['identity']==identity
            sub=obj['rows']
        else:
            if s.startswith('34M'):
                info=identification(n,s)[1];assert info==receipt(n,s)[1]['models']
                model=official_model(info,key,GaussianModel);func=photometric
            else:_,model,ids=predict(n,s,key);func=scaled
            sub=[]
            for v,k,e,im,y,sets in bank:
                z,rgb,_,alpha,dt=func(k,e,1200,1600,model,1)
                p=fps[label,v];metric=scores[label,v]
                assert msha(z)==p['median'] and msha(alpha)==p['alpha'] and msha(rgb)==p['rgb'],(n,v,label)
                mask=sets['fg'][0];aux=areas[v];tr=im[mask];dnom=int(metric['n'])
                c=rgb[mask].clamp(0.,1.);z=z.squeeze()[mask];alpha=alpha.squeeze()[mask]
                pieces=summaries(n,label,v,aux,c,z,alpha,tr,ref,metric)
                for r in pieces:
                    r.update(subset='side' if v in SIDE else 'other',ratio=float(metric['ratio']),angle=float(metric['angle']),
                       den=dnom,share=r['valid']/dnom,dm=(r['missing']-r['sharedmiss'])/dnom,
                       dg=(r['within']-r['sharedwithin'])/dnom,conditional=r['L200_delta']-r['dL200_miss'])
                for x,k in [('psnr_delta','psnr'),('L5_delta','L5'),('L200_delta','L200'),('dm','miss_rate'),('dg','good_rate')]:
                    total=sum(r[x] for r in pieces)
                    assert abs(total-(float(metric[k])-float(scores['shared',v][k])))<.000002,(n,v,label,x,total)
                sub+=pieces
            del model
            if not f.exists():io.put(f,dict(identity=identity,rows=sub))
            else:
                t=io.read(f);assert t['identity']==identity
                assert len(t['rows'])==len(sub)
                sub=t['rows']
        files[f.name]=io.sha(f);rows+=sub
        assert set(int(r['camera']) for r in sub)==set(ALL)
        table(d/'gap.csv',rows)
        print('GAP',n,label,*[round(sum(x[j] for x in sub if x['subset']=='other')/21,6)
                for j in ('L5_delta','L200_delta','psnr_delta','dL200_miss','dg')],round(time.monotonic()-tic,2),flush=True)
    finish(n,dst,d,files,__file__,lock=lock,arms=arms,truth=proofs,zone=identity['program'],
         seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    p.add_argument('--out',choices=['34Gap','34TGap'],required=True)
    a=p.parse_args();ns,prev=(DEV,'34X') if a.out=='34Gap' else (TRANSFER,'34XT')
    assert set(a.scan)<=set(ns)
    root=target(ns);entry=ready(ns);assert entry==io.read(root/'eligibility.json')
    arms={k:entry['arms'][k] for k in ['shared',*(k for k in entry['arms'] if k!='shared')]}
    lock={prev:freeze(prev,ns),**entry['models']}
    torch.set_num_threads(1);cv2.setNumThreads(1)
    for n in a.scan:analyze_gap(n,ns,a.out,prev,root,lock,arms)