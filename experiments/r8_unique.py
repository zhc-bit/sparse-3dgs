"""Score one copy per distinct scene mesh SHA, retain all arm labels."""
from .r7_score import *
def evaluate(stage,n):
    root=folder('R7');k=f'scan{n}';f=root/('6F'+stage)/'frozen.json'
    bank=s.read(f)[k];d=root/stage/k/'eval'
    assert not (d/'complete.json').exists()
    d.mkdir(parents=True,exist_ok=True)
    for rec in bank.values():s.verified(scoped(rec['path']),rec['sha'])
    r,y,weak,valid,checks=rays(n)
    z={};rows=[];saved={};reuse=[]
    for arm in dict.fromkeys(['A0','clean',*bank]):
        src=bank[arm];time0=time.monotonic()
        sha=src['sha']
        if sha not in saved:
            mesh,scene=s.mesh_scene(Path(src['path']),2)
            depth,tri,_=s.cast(scene,r,2);del mesh,scene
            z[arm]=depth*1000.;saved[sha]=arm
        else:
            orig=saved[sha];z[arm]=z[orig];reuse.append([arm,orig])
            print('identity',arm,orig,flush=True)
        e=measures(y,z[arm]);ref=measures(y,z['clean'] if 'clean' in z else z['A0'])
        if arm=='A0':continue
        for a in (['A0',arm] if arm=='clean' else [arm]):
            e=measures(y,z[a])
            vals={f'L{cap}':float(np.minimum(e,cap).mean()) for cap in (5,20,50,100,200)}
            row=dict(scan=n,arm=a,sha=bank[a]['sha'],n=len(y),**vals,**compare(ref,e),miss=int((~np.isfinite(e)).sum()),
                hit2miss=int((np.isfinite(ref)&~np.isfinite(e)).sum()),miss2hit=int((~np.isfinite(ref)&np.isfinite(e)).sum()),
                before=int(((z[a]<y-20)&np.isfinite(e)).sum()),after=int(((z[a]>y+20)&np.isfinite(e)).sum()),
                within5=int((e<=5).sum()),weak_n=int(weak.sum()),weakL=float(np.minimum(e[weak],200).mean()) if weak.any() else None,
                H_raw=compare(measures(y,z['A0']),e)['H'],elapsed_s=time.monotonic()-time0)
            rows.append(row)
            print(n,a,round(row['L200'],5),round(100*row['H'],4),row['miss'],row['rescued'],flush=True)
            table(d/'metrics.csv',rows)
    s.npz_atomic(d/'all.npz',gt=y,weak=weak,valid=valid,**z)
    s.put(d/'complete.json',dict(code=s.sha(Path(__file__)),truth=checks,bank=s.sha(f),records=len(rows),
          reuse=reuse,scores=s.sha(d/'metrics.csv'),arrays=s.sha(d/'all.npz')))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['held','summary'])
    a.add_argument('--scan',type=int,choices=NS);a.add_argument('--stage',required=True)
    p=a.parse_args()
    if not p.stage.isalnum():raise ValueError()
    if p.mode=='held':evaluate(p.stage,p.scan)
    else:report(p.stage)

