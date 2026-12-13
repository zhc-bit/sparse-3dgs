"""26C3. Privileged external evaluation after 26C2 commitments are locked for the full pool."""
from .r24_actions import *
from .r26_source import b26,verified26,out26,lock26
from .r23_evaluate import external,score_render
from .r21_bound import eval_pair
def endpoint(n,src):
    d,q,h=b26(n,src)
    signs={(int(x['cam']),x['arm']):x for x in rows(verified26(n,src,'states.csv'))}
    assert len(signs)==len(q['arms'])*len(TARGETS)+len(q['shared'])
    return signs,q,h
def current_states(n,src,q):
    w,z=scene(n)
    for v in (-1,*TARGETS):
        name='shared.npz' if v<0 else f'states{v}.npz'
        with np.load(verified26(n,src,name)) as p:
            expected=q['shared'] if v<0 else q['arms']
            assert set(p.files)==set(expected)
            for k in expected:yield v,k,build(w,T(p[k]))
def evaluate(n,d,src,prior,inputs,signs,it):
    t=time.monotonic()
    R,A,Y,m,metadata,sides,keep=external(n,d)
    P={k:m[k] for k in ('all','object','hidden','other')}
    path,old,base_h=bundle23(n,'23A2Eval')
    with np.load(io.verified(path/'hits.npz',old['files']['hits.npz'])) as z:
        ref={k:T(z[k+'_half'],torch.float64) for k in ('median','expected')}
    rows1=[];rgb=[];files={};seen=set()
    for v,k,G in it:
        x=signs[v,k]
        sig=digest(G)
        assert sig==x['state'] and len(G[0])==int(x['N'])
        key=(f'v{v}_' if v>=0 else 'ref_')+k
        assert key not in seen;seen.add(key)
        res,z,e=score_render(n,key,G,sides,keep,d)
        files[key+'.npz']=io.sha(d/(key+'.npz'))
        if k=='std':assert torch.equal(z,ref['median']) and torch.equal(e,ref['expected'])
        psnr=float(np.mean([r['psnr_db'] for r in res]));ssim=float(np.mean([r['ssim_rgb'] for r in res]))
        rgb.extend([dict(r,method=k,cam=v) for r in res])
        for kind,depth1 in [('median',z),('expected',e)]:
            for row in eval_pair(n,k,depth1,Y,ref[kind],P):
                mask=P[row['part']];assert row['m']>0
                row.update(cam=v,kind=kind,tag=key,origin=x['availability'],delta=row['baseline']-row['L'],
                   psnr=psnr,ssim=ssim,within=int((mask&((depth1-Y).abs()<=5)).sum()),miss=int((mask&~depth1.isfinite()).sum()))
                rows1.append(row)
        if v<0 or k==inputs['arms'][-1]:
            table(d/'rgb.csv',rgb);table(d/'pair.csv',rows1)
            io.put(d/'progress.json',dict(cam=v,last=k,prior=prior,files=files))
            print('EVAL',n,v,k,len(seen),round(time.monotonic()-t,2),flush=True)
    assert len(seen)==len(signs) and len(rgb)==len(seen)*4 and len(rows1)==len(seen)*8
    for f in ('rgb.csv','pair.csv','knn-cost.json'):files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),prior=prior,base=base_h,
            stage=src,ref=metadata,seconds=time.monotonic()-t))
    print('DONE',n,len(rgb),len(rows1),round(time.monotonic()-t,2),flush=True)
@torch.no_grad()
def run(n,out,src,prior):
    precision();torch.set_num_threads(2);d=out26(n,out)
    signs,q,h=endpoint(n,src);assert prior[str(n)]==h
    evaluate(n,d,src,prior,q,signs,current_states(n,src,q))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='26C3');p.add_argument('--src',default='26C2')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);a=p.parse_args();prior=lock26(a.src)
    for n in a.scan:run(n,a.out,a.src,prior)


