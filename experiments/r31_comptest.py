"""31C4/C5. Recompute actual geometric consequences of the entire frozen composition."""
from .r30_dtest import b29
from .r31_compose import *
from .r31_evaluate import external,post
from .r29_external import render_scene,KINDS
from .r29_truth import reference29,read_truth,read24,locks,lock28
from .r29_audit import classify
from .r30_outcome import zmm
from .r23_pool import TARGETS
from .r28_tracks import lens
from .r17_formal import evaluate as official
def physical30(n):
    depth,anchors,truth=read24(n,locks()) if n==24 else read_truth(n,lock28('28D3'))
    assert b29(n,'29C2')[1]['truth']==truth
    cams=[];Y=[];P=[]
    for v in TARGETS:
        K,E=lens(n,v,1.,256);y,h,o,f=reference29(n,v,depth[v],anchors)
        cams.append(calibration(K,E,256,256));Y.append(y);P.append((h,o))
    Y=np.stack(Y);h,o=np.array(P).transpose(1,0,2,3)
    return cams,Y,dict(all=Y>0,hidden=h,seen=o,other=~(h|o)),truth
@torch.no_grad()
def test(n,out,src,sign):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);p,q,h=b31(n,src);assert sign[str(n)]==h
    raw,bases,proof=cparents(n);assert all(q['proof'][k]==v for k,v in proof.items())
    freeze=folder('R31')/('6F'+src)/'frozen.json'
    bank=io.read(freeze)[f'scan{n}'];assert bank=={k:a['mesh'] for k,a in q['states'].items()}
    R,A,Y,P,meta,sides,keep=external(n,d)
    cams,Y8,M8,truth=physical30(n)
    M4={k:P[k].cpu().numpy().astype(bool) for k in ('all','weak','object','hidden')}
    files={};cache={};ph={};rx=[];rows=[];hits={};checks=[];events=[];cost={}
    for parent,stage in PARENTS.items():
        prev=verified31(n,stage+'Eval','hits.npz');cost[stage]=io.sha(prev)
        with np.load(prev) as f:old={(a,b):T(f[a+'_'+b],torch.float64) for a in KINDS for b in ['std',parent]}
        bs=digest(bases[parent])
        for arm in METHODS:
            tag=parent+'_'+arm;rec=q['states'][tag];alias=rec['canonical']
            assert rec['restore']==bs
            if tag==alias:
                with np.load(verified31(n,src,tag+'.npz')) as f:
                    tail=tuple(T(f[k]) for k in 'XQSCA')
                    assert len(tail[0])==rec['count'] and len(f['tri'])==rec['faces']
                G=fuse([bases[parent],tail]) if rec['count'] else bases[parent]
                cache[tag]=render_scene(n,d,tag,G,rec,R,sides,keep,files)
                ph[tag]=np.stack([zmm(cam,G) for cam in cams]);del G
                hits['pose_'+tag]=ph[tag]
            else:
                assert q['states'][alias]['mesh']==bank[tag] and rec['state']==q['states'][alias]['state']
            r,depths=cache[alias];rx.extend([dict(y,arm=tag,parent=parent,method=arm,canonical=alias) for y in r])
            sub={}
            for k,z in depths.items():
                if arm=='hold':
                    prev=old[k,parent];same=torch.isfinite(z)&torch.isfinite(prev)
                    mm=float((z[same]-prev[same]).abs().max());changed=int((torch.isfinite(z)!=torch.isfinite(prev)).sum())
                    checks.append(dict(scan=n,parent=parent,kind=k,mm=mm,changed=changed))
                    assert changed==0 and mm<.01,(n,parent,k,mm,changed)
                sub[k,tag]=z
                if alias==tag:hits[k+'_'+tag]=z.cpu().numpy()
            for ref in ('parent','std'):
                refs=cache[parent+'_hold'][1] if ref=='parent' else {k:old[k,'std'] for k in KINDS}
                for v in post(n,sub,Y,P,refs):
                    v.update(parent=parent,method=arm,reference=ref,canonical=alias,gaussians=rec['count'],faces=rec['faces'],
                             gain=(v['baseline']-v['L']) if v['m'] else None)
                    rows.append(v)
            for dom,base,cand,y,masks in [('external',cache[parent+'_hold'][1]['median'].cpu().numpy(),depths['median'].cpu().numpy(),Y.cpu().numpy(),M4),
                                         ('poses',ph[parent+'_hold'],ph[alias],Y8,M8)]:
                for a in classify(base,cand,y,masks):
                    events.append(dict(scan=n,parent=parent,method=arm,arm=tag,domain=dom,canonical=alias,**a))
            if alias==tag:
                table(d/'pair.csv',rows);table(d/'events.csv',events);table(d/'rgb.csv',rx);table(d/'repeat.csv',checks)
                io.put(d/'progress.json',dict(last=tag,files=files,elapsed=time.monotonic()-t))
                print('REPLAY',n,tag,rec['count'],round(float((Y-depths['median']).abs().clamp_max(200.).mean()),6),
                      round(time.monotonic()-t,1),flush=True)
    assert len(cache)==q['unique'] and len(rx)==len(bank)*len(sides)
    assert len(rows)==len(bank)*len(P)*len(KINDS)*2 and len(events)==len(bank)*40
    table(d/'pair.csv',rows);table(d/'events.csv',events);table(d/'rgb.csv',rx);table(d/'repeat.csv',checks)
    io.npz_atomic(d/'hits.npz',**hits)
    for f in ['pair.csv','rgb.csv','events.csv','repeat.csv','hits.npz','knn-cost.json']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),reference=meta,poses=truth,baseline=cost,
         locks=sign,mesh=io.sha(freeze),seconds=time.monotonic()-t,unique=len(cache)))
    print('DONE',n,len(rows),len(rx),len(events),len(cache),round(time.monotonic()-t,2),flush=True)
def formal(n,out,src):
    # Byte-identical meshes use the same seed-23 evaluation, including the parent if available.
    d=out31(n,out);t=time.monotonic();r=folder('R31');scan=f'scan{n}'
    path=r/('6F'+src)/'frozen.json';bank=io.read(path)[scan];rows=[];known={};runs=0
    for parent,stage in PARENTS.items():
        p=stage+'Mesh';a=r/p/'uncut'/parent/scan/'verified.json'
        if a.exists():
            old=io.read(a)['row'];assert old['arm']==parent and int(old['scan'])==n
            known[old['mesh']]=(p,parent)
    for parent in PARENTS:
        for method in METHODS:
            k=parent+'_'+method;sig=bank[k]['sha'];io.verified(scoped(bank[k]['path']),sig)
            if sig not in known:
                official(r,src,n,k,bank,23);known[sig]=(src,k);runs+=1
            p,a=known[sig];base=r/p;f=base/'uncut'/a/scan/'verified.json';raw=io.read(f)['row']
            src0=base/'dtu'/a/scan
            assert int((src0/'score.rc').read_text())==0
            trace=io.verified(src0/'output'/'dtueval-trace.json',raw['trace_sha'])
            z=io.read(trace)['inputs'];assert z['mesh']==sig==raw['mesh'] and int(z['seed'])==23 and int(z['scan'])==n
            values={b:raw[b] for b in 'keep mean cap20 F1 F5 F10 d2s_keep s2d_keep'.split()}
            rows.append(dict(scan=n,arm=k,method=method,parent=parent,source_stage=p,source_arm=a,
                  verified=io.sha(f),mesh=sig,seed=23,**values))
            table(d/'formal.csv',rows)
    io.put(d/'sealed.json',dict(scan=n,files={'formal.csv':io.sha(d/'formal.csv')},code=io.sha(Path(__file__)),mesh=io.sha(path),
              runs=runs,rows=len(rows),seconds=time.monotonic()-t))
    print('DONE',n,runs,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    p.add_argument('--src',default='31C3');p.add_argument('--out',required=True);p.add_argument('--formal',action='store_true')
    a=p.parse_args();sign=lock31(a.src)
    for n in a.scan:
        if a.formal:formal(n,a.out,a.src)
        else:test(n,a.out,a.src,sign)

