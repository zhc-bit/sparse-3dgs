"""Post-seal visibility key for the two previously fixed ETH3D review cameras.
Pure diagnostic. Never alters a model, a score, a mask used by the benchmark, or a camera choice.
"""
from r52_seal import *
import numpy as np, cv2
import r52_external as U
from r52_visible import DIR, image
from concurrent.futures import ThreadPoolExecutor
KEY=sha(Path(__file__))
OUT=DIR/'boundaries'
PALETTE=dict(multi=[33,151,137],solo=[99,152,235],singleBlocked=[88,80,169],
             singleUnknown=[102,189,224],outside=[216,85,69],blocked=[236,176,53],unknown=[127,131,132])
def labels(s):
    assert s in Z.NAMES
    req,trip,kv,ex,q,poses=U.verify_scene(s)
    name=req['names'];fixed=[3,len(name)-1];ref=U.OUT/s
    info=R.verify(ref)
    assert info['request']['gate']==gate()[1] and info['request']['program']==U.AUD
    audit={int(r['index']):r for r in U.P.rows(ref/'audit.csv')}
    regions={(int(r['index']),r['group']):int(r['n']) for r in U.P.rows(ref/'domain.csv') if r['arm']=='D7'}
    root=DIR/'ETH3D'/s/'D7'
    v={j:R.verify(root/f'v{j}') for j in fixed}
    d=OUT/s
    tag=dict(gate=gate()[1],scene=s,palette=PALETTE,program=KEY,views=fixed,scoring=sha(ref/'verified.json'),
             frames={str(j):sha(root/f'v{j}/verified.json') for j in fixed},units='metres',source='same laser-domain and sensor mapping as final score')
    if (d/'verified.json').exists():R.verify(d,tag);return
    def depth(i):
        a=name[i];m,h=U.Q.reference(s,a,q['raw'][a])
        assert audit[i]['name']==a and audit[i]['depth']==h
        return m
    with U.P.safe_cache(s), ThreadPoolExecutor(2) as pool:
        dep=list(pool.map(depth,[0,1,2]+fixed))
    rows=[];paths=[]
    for ix,j in enumerate(fixed):
        refpic=root/f'v{j}'
        spec=v[j]['request'];assert spec['truth']['depth']==audit[j]['depth'] and spec['gate']==tag['gate']
        x,y,m=U.C.mapgrid(q['camera'][name[j]],q['raw'][name[j]],672,504)
        g=U.P.S.sample(dep[3+ix],x,y,1,1,m).astype('f8')
        with np.load(refpic/'depths.npz',allow_pickle=False) as pack:
            np.testing.assert_equal(g.astype('f4'),pack['reference'])
        groups=dict(U.Q.groups(g,poses[name[j]],kv[j],dep[:3],name[:3],q,poses))
        assert set(groups)==set(PALETTE)
        data=np.zeros((*g.shape,3),'u1');color=np.zeros_like(data)
        for label,mask in groups.items():
            assert int(mask.sum())==regions[j,label]
            color[mask]=PALETTE[label]
        gray=cv2.imread(str(refpic/'reference.png'),cv2.IMREAD_GRAYSCALE).astype('f4')
        assert gray.shape==g.shape
        # Only an annotation. The score includes textured, untextured and unsupported rays.
        std=np.sqrt(np.maximum(0,cv2.blur(gray*gray,(9,9))-cv2.blur(gray,(9,9))**2))
        low=(std<5.)&np.isfinite(g)
        data[:]=np.rint(gray*.45).astype('u1')[:,:,None]
        data[~np.isfinite(g)]=0
        data[low]=[247,186,60]
        image(d,f'v{j}-support',color);image(d,f'v{j}-weak',data)
        paths += [d/f'v{j}-{a}.png' for a in ('weak','support')]
        r=dict(scene=s,view=j,name=name[j],overlap=float(audit[j]['overlap']),kind=audit[j]['kind'],
               valid=int(np.isfinite(g).sum()),low=int(low.sum()),**{k:int(mask.sum()) for k,mask in groups.items()})
        assert r['valid']==sum(r[k] for k in PALETTE)==int(audit[j]['valid'])
        rows.append(r)
        print('DOMAIN52',s,j,r['valid'],r['low'],r['blocked'],r['outside'],flush=True)
    R.table(d/'regions.csv',rows);R.put(d/'regions.json',rows)
    R.seal(d,tag,paths+[d/'regions.csv',d/'regions.json']);R.verify(d,tag)
if __name__=='__main__':
    gate();U.KX.init();U.KX.k.precise();U.KX.k.reset39()
    for s in sys.argv[1:] or Z.NAMES:labels(s)
