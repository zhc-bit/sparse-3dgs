"""Compare same-pixel point maps, confidence and camera transforms.
No refit, registration or quality credit. Units are metres before conversion.
"""
import argparse,json,csv,os,hashlib,math
from pathlib import Path
import numpy as np
ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
W=Path(os.environ['W']);assert ROOT in W.parents and W==W.resolve() and __debug__
def check(f):
    assert W in f.parents and f==f.resolve(strict=True)
    return f
def sha(f):
    return hashlib.sha256(check(f).read_bytes()).hexdigest()
def read(f):return json.loads(check(f).read_bytes())
def verified(d,n):
    r=read(d/'round2-sfm.json')
    f=r['fingerprint']
    assert f['scene'].endswith('/34M/scan%d/input'%n) and f['stage']=='sfm'
    p=r['artifacts']
    for name,h in p.items():assert sha(d/name)==h
    sub=[json.loads(x) for x in check(d/'round2-sfm.jsonl').read_text().splitlines() if '"subprocess"' in x]
    argv=sub[-1]['argv']
    assert float(argv[argv.index('--output_conf_thr')+1])==.1
    return f,p
def points(d,v):
    s=read(d/'pointmaps'/('%06d.json'%v))
    P=np.array(s['points'],dtype='f8').reshape(-1,3)
    w=np.array(s['confs'],dtype='f8').reshape(-1)
    assert len(P)==len(w)>0 and np.isfinite(w).all() and np.isfinite(P).all()
    return P,w
def summary(err):
    assert len(err) and np.isfinite(err).all() and err.min()>=0
    return dict(n=len(err),q50=float(np.median(err)),q95=float(np.quantile(err,.95)),q99=float(np.quantile(err,.99)),
         mean=float(err.mean()),peak=float(err.max()),over1=int((err>1).sum()),over5=int((err>5).sum()),
         over20=int((err>20).sum()),nonzero=int((err!=0).sum()))
def compare(a,b,n,label):
    f,x=verified(a,n);g,y=verified(b,n)
    assert f==g and x.keys()==y.keys()
    A=read(a/'cameras.json');B=read(b/'cameras.json')
    assert [Path(p).stem for p in A['filepaths']]==[Path(p).stem for p in B['filepaths']]==['000022','000025','000028']
    cam=np.array(A['cams2world']);cam2=np.array(B['cams2world'])
    fx=float(np.max(np.abs(np.array(A['focals'])-np.array(B['focals']))))
    T=float(np.max(np.linalg.norm(cam[:,:3,3]-cam2[:,:3,3],axis=-1))*1000)
    rot=float(abs(cam[:,:3,:3]-cam2[:,:3,:3]).max())
    rows=[];dist=[];over=[]
    for v in (22,25,28):
        key='images/%06d.png'%v;assert x[key]==y[key]
        p,c=points(a,v);q,h=points(b,v)
        assert p.shape==q.shape
        diff=np.linalg.norm(p-q,axis=1)*1000
        active=(c>=.1)&(h>=.1)
        dist.append(diff);over.append(diff[active])
        rows.append(dict(scan=n,pair=label,view=v,**summary(diff),both=int(active.sum()),
             add=int(((c<.1)&(h>=.1)).sum()),drop=int(((c>=.1)&(h<.1)).sum()),
             conf_l1=float(abs(c-h).mean()),confidence_changes=int((c!=h).sum())))
    print('DRIFT42',n,label,fx,T,rot,flush=True)
    out=[]
    for tag,a0 in [('all',dist),('shared',over)]:
        m=summary(np.concatenate(a0))
        top=dict(scan=n,pair=label,domain=tag,**m,focal=fx,T=T,rot=rot,
             add=sum(o['add'] for o in rows),drop=sum(o['drop'] for o in rows),
             h0=x['points.ply'],h1=y['points.ply'])
        out.append(top)
        print('ROW42',n,label,tag,m['n'],*(round(m[k],8) for k in ['mean','q50','q95','peak']),
              m['over1'],m['over5'],top['add'],top['drop'],flush=True)
    return rows,out
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--dest',required=True)
    args=arg.parse_args();assert args.dest.isalnum()
    D=W/'results/42D/sfm-diagnostic';folder=D/args.dest
    assert not folder.exists() and folder==folder.resolve()
    table=[];views=[]
    for n in (40,106):
        old=W/'results/42C'/f'scan{n}'/'shared'
        base=D/f'baseA/scan{n}/shared';two=D/f'twoA/scan{n}/shared'
        for a,b,label in [(old,base,'old-base'),(old,two,'old-two'),(base,two,'base-two')]:
            x,z=compare(a,b,n,label);views+=x;table+=z
    folder.mkdir();proof={}
    for name,q in [('pointmap.csv',views),('drift.csv',table)]:
        with (folder/name).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(q[0]),lineterminator='\n')
            w.writeheader();w.writerows(q)
        proof[name]=sha(folder/name)
    with (folder/'verified.json').open('x') as f:
        json.dump(dict(files=proof,program=sha(Path(__file__).resolve())),f,sort_keys=True,indent=2)
    print('PROOF42',sha(folder/'verified.json'),flush=True)
if __name__=='__main__':main()
