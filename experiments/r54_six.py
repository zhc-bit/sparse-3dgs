"""R54E. One locked width-5 read extension on the previous mechanism six.
Only original photos, training cameras, and the common calibrated front.
No results from the six are loaded. One C trajectory, bounded U70 and
exact reuse of its width-7 cycle plus one width-5 read at the same depths.
"""
import sys,gc,torch,numpy as np
from pathlib import Path
import r52_msa as A,r54_small as G
from r53_diffuse import R,T,k,B,J,load,save,sha,read,size
P=sha(Path(__file__).resolve());N=A.N
BASE='aa7b3e0ab9b952dc4474b3adb9737bd34239c1fcae10487288ccde1b4aa6b3cf'
DEC='03482fe9ab7735fe6a3fac0bc610ef274301d88de163fca6a19b2cf5a5d05f4b'
PP='01d820c5f90a2f23d58bc28938b7df4c8a812a0b54e18e9c1beb38de12c033b4'
NS=[55,63,65,69,83,97];TAGS=['C','U70','Fine']
OUT=J/'results/R54E';LIMIT=3070000000
@torch.no_grad()
def extra(n,trip,w,u,origin):
    K,E,img,_=trip;im=T(np.stack(img))/255.;z=T(u['z'])
    d=T(origin['d']);m=T(origin['valid']).bool()
    tic=N.sync();pred=k.measure39(0,w,T(K),im,z,49,5)
    s=(pred['cycle'],pred['cycle_valid']);measure=N.sync()-tic
    # Fine depends only on (7,5). The 11x11 argument is used exclusively by Count.
    q=G.compare(n,(d,m),s,s)[0]['Fine']
    ok=m|s[1]
    assert torch.equal(ok,q['cycle_valid']) and torch.equal(torch.where(m,d,s[0]),q['cycle'])
    assert torch.equal(q['cycle'][m],d[m])
    t=N.sync();ans,meta=G.refine(n,w,u,origin,{'Fine':q});elapsed=N.sync()-t
    data,info=ans['Fine'];assert info['lost']==0 and info['change']==0
    return data,dict(record=meta,info=info,measurement_s=measure,solve_s=elapsed),q
def run(n,h):
    assert n in NS
    trip,w,front=B.inputs(n);root=OUT/f'scan{n}'
    req=dict(scan=n,front=front,spec=h,seed=601)
    if (root/'sealed.json').exists():
        y=read(root/'sealed.json')
        assert y['request']==req and set(y['cells'])==set(TAGS)
        for t in TAGS:
            d=root/t;R.match(d/'verified.json',y['cells'][t]);R.verify(d)
        for f,v in y['tables'].items():R.match(root/f,v)
        return
    R.put(root/'request.json',req)
    info=A.P.evidence(n,w)
    masks={'reliable':info['active'],'weak':(info['support']<2)&(info['parallax']>=1.)}
    assert not (masks['reliable']&masks['weak']).any()
    if not (root/'regions.npz').exists():save(root/'regions.npz',**{t:k.arr(a) for t,a in masks.items()})
    mask=load(root/'regions.npz');assert all(torch.equal(T(mask[t]).bool(),v) for t,v in masks.items())
    cells={};moves={};snap={};rows=[];files=['regions.npz','details.csv','extra.json','extra.npz']
    for tag in TAGS:
        gc.collect();torch.cuda.empty_cache()
        assert size(OUT)<LIMIT
        if tag!='Fine':
            m=root/('move-'+tag);a,proof=A.motion(n,w,tag,m,req)
            moves[tag]=sha(m/'verified.json');assert proof['output']==B.sig(a)
            if tag=='C':delta=T(a['delta'])
            else:assert torch.equal(T(a['delta']),delta*.70)
            s=root/('stereo-'+tag);upd,o=B.snapshot(trip,w,a,s,dict(req,step=tag))
            snap[tag]=sha(s/'verified.json')
            ts,ss,mv=o['measure_s'],o['solve_s'],proof['metrics']['train_s']
            nr=o['direct'];add=0
        else:
            origin=load(root/'stereo-U70'/'measurement.npz')
            upd,stats,q=extra(n,trip,w,a,origin)
            out=dict(**upd,d=k.arr(q['cycle']),valid=k.arr(q['cycle_valid']))
            f=root/'extra.npz'
            if not f.exists():save(f,**out)
            assert B.sig(load(f))==B.sig(out)
            if not (root/'extra.json').exists():R.put(root/'extra.json',stats)
            assert read(root/'extra.json')['record']==stats['record']
            snap[tag]=sha(f);moves[tag]=moves['U70']
            ts+=stats['measurement_s'];ss=stats['solve_s'];add=stats['info']['add'];nr=stats['info']['n']
        torch.cuda.empty_cache()
        res=B.field(trip,w,upd,root/tag,dict(req,tag=tag,motion=moves[tag],observation=snap[tag]))
        cells[tag]=sha(root/tag/'verified.json')
        rows.append(dict(scan=n,tag=tag,reads=nr,added=add,motion_s=mv,measure_s=ts,solve_s=ss,
                 field_s=res['time']['field'],mesh_s=res['time']['mesh'],peak=res['peak']))
        print('VERIFY',n,tag,nr,add,size(OUT),flush=True)
    R.table(root/'details.csv',rows)
    R.put(root/'sealed.json',dict(request=req,cells=cells,moves=moves,stereo=snap,tables={t:sha(root/t) for t in files}))
def main():
    assert __debug__ and sys.argv[1:]==['build'] and list(A.sets['six'])==NS
    old=read(B.BASE/'six-sealed.json',BASE)
    assert set(old)==set(map(str,NS));read(J/'results/R54C/dev-sealed.json',PP)
    d=J/'reports/54Compare/553cde21ff00/dev'
    R.match(d/'verified.json',DEC);R.verify(d)
    gate=read(d/'values.json')['pairs']
    def tag(x,y):return next(g for g in gate if (g['x'],g['y'])==(x,y))
    assert all(tag('Fine',t)['joint_numeric_only'] for t in ['U70','C','K5'])
    assert not tag('Span','Fine')['joint_numeric_only'] and tag('Fine','Small')['mean']>=0
    before=int((J/'logs/54limitE.log').read_text().split()[0]);assert before+LIMIT+620000000<=1024000000000
    assert (J/'logs/54limitE.rc').read_text().strip()=='0'
    A.init();k.precise();k.reset39()
    p=OUT/'six.json'
    R.put(p,dict(protocol='https://chatgpt.com/space/page_5238b82d9c508191abf7bd86553a7c71',program=P,selection=DEC,code=G.P,
          scans=NS,base=BASE,dev=PP,tags=TAGS,prior=before,limit=LIMIT,seed=601,score=23,controller=A.VERSION,backend=B.PROGRAM,
          inputs={str(n):sha(B.folder(n)/'verified.json') for n in NS}))
    for n in NS:run(n,sha(p));gc.collect();torch.cuda.empty_cache()
    q=OUT/'six-sealed.json';R.put(q,{str(n):sha(OUT/f'scan{n}/sealed.json') for n in NS})
    assert size(OUT)<LIMIT
    print('SEALED',OUT.name,18,sha(q),size(OUT),flush=True)
if __name__=='__main__':main()
