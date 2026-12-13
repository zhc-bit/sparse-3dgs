"""29E2. Paired whole-scene Gaussian images and first-hit geometry after a four-scene freeze."""
from .r29_layer import *
from .r29_evaluate import external,score_render,post
from .r28_tracks import verified28
KINDS=('median','expected','mesh')
def render_scene(n,d,tag,B,rec,R,sides,keep,files):
    assert digest(B)==rec['state'],tag
    rows,z,e=score_render(n,tag,B,sides,keep,d)
    files[tag+'.npz']=io.sha(d/(tag+'.npz'))
    v=rec['mesh']
    mesh,S=io.mesh_scene(io.verified(scoped(v['path']),v['sha']),2)
    a=io.cast(S,R,2)[0].astype(float)*1000.
    return rows,dict(median=z,expected=e,mesh=T(np.where(np.isfinite(a)&(a>0),a,np.inf),torch.float64))
@torch.no_grad()
def run(n,out,src,sign):
    precision();t=time.monotonic();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out29(n,out);p,q,h=b29(n,src);assert sign[str(n)]==h
    w,bases,par=original(n);assert par==q['parent']
    freeze=folder('R29')/('6F'+src)/'frozen.json'
    bank=io.read(freeze)[f'scan{n}'];assert bank=={k:a['mesh'] for k,a in q['states'].items()}
    R,A,Y,P,meta,sides,keep=external(n,d)
    oldpath=verified28(n,'28C7Eval','hits.npz')
    with np.load(oldpath) as f:
        old={(a,b):T(f[a+'_'+b],torch.float64) for a in KINDS for b in ['std',*BASES]}
    files={};cache={};rx=[];rows=[];hits={};checks=[]
    for parent in BASES:
        for arm in ARMS:
            tag=parent+'_'+arm;rec=q['states'][tag];alias=rec['canonical']
            assert rec['restore']==digest(bases[parent])
            if tag==alias:
                with np.load(verified29(n,src,tag+'.npz')) as f:
                    tail=tuple(T(f[k]) for k in 'XQSCA')
                assert len(tail[0])==rec['count']
                G=fuse([bases[parent],tail]) if rec['count'] else bases[parent]
                cache[tag]=render_scene(n,d,tag,G,rec,R,sides,keep,files)
                del G
            else:
                a=q['states'][alias]
                assert a['state']==rec['state'] and a['mesh']==rec['mesh']
            r,depths=cache[alias]
            rx.extend([dict(y,arm=tag,parent=parent,method=arm,canonical=alias) for y in r])
            sub={}
            for k,z in depths.items():
                if arm=='hold':
                    prev=old[k,parent]
                    same=torch.isfinite(z)&torch.isfinite(prev)
                    mm=float((z[same]-prev[same]).abs().max())
                    changed=int((z.isfinite()!=prev.isfinite()).sum())
                    checks.append(dict(scan=n,parent=parent,kind=k,mm=mm,changed=changed))
                    print('CHECK',n,parent,k,mm,changed,flush=True)
                    assert not changed and mm<.01
                sub[k,tag]=z
                if alias==tag:hits[k+'_'+tag]=z.cpu().numpy()
            for ref in ('parent','std'):
                refs=cache[parent+'_hold'][1] if ref=='parent' else {k:old[k,'std'] for k in KINDS}
                for v in post(n,sub,Y,P,refs):
                    v.update(parent=parent,method=arm,reference=ref,canonical=alias,gaussians=rec['count'],faces=rec['added_faces'],
                        gain=v['baseline']-v['L'] if v['m'] else None)
                    rows.append(v)
            print('EVAL',n,tag,alias,rec['count'],round(np.mean([x['psnr_db'] for x in r]),5),
                *(round(float((z-Y).abs().clamp_max(200).mean()),6) for z in depths.values()),round(time.monotonic()-t,2),flush=True)
            if arm in ('hold','stable2','clear'):
                table(d/'rgb.csv',rx);table(d/'pair.csv',rows);table(d/'repeat.csv',checks)
                io.put(d/'progress.json',dict(tag=tag,n=len(rows),elapsed=time.monotonic()-t))
    assert len(rx)==len(bank)*len(sides) and len(rows)==len(bank)*len(P)*len(KINDS)*2
    io.npz_atomic(d/'hits.npz',**hits)
    for f in ['pair.csv','rgb.csv','repeat.csv','hits.npz','knn-cost.json']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,files=files,reference=meta,source=sign,mesh=io.sha(freeze),baseline=io.sha(oldpath),
            code=io.sha(Path(__file__)),seconds=time.monotonic()-t,unique=len(cache)))
    print('DONE',n,len(rx),len(rows),len(cache),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    sig=lock29(a.src)
    for n in a.scan:run(n,a.out,a.src,sig)
