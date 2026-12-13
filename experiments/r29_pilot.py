"""29D0. Freeze a small engineering pilot by the joint ideal existence test.
The routes were seen during development. This is not a path-ranking benchmark.
"""
from .r29_control import *
import hashlib
ROUTES={40:(26,[2,4],(45,46)),106:(23,[0,8],(9,10))}
SEEDS=(290601,290607)
MODES=('ask','opposite','still','rotate')
def variants(C):
    M=C.copy();M[:,0:3,3]*=-1.
    A=np.tile(np.eye(4),(len(C),1,1))
    R=C.copy();R[:,:3,3]=0.
    V=np.stack([C,M,A,R])
    np.testing.assert_allclose(V[:,0],np.tile(np.eye(4),(4,1,1)))
    np.testing.assert_allclose(np.linalg.inv(C)[:,:3,3],-np.linalg.inv(M)[:,:3,3],atol=1.e-7)
    return V
def freeze(out):
    receipts={s:lock29(s) for s in ['29A1','29A2','29A3']}
    regs=[]
    for n,(i,js,ends) in ROUTES.items():
        R,V,J=sets(n);r=R[i];assert (int(r['a']),int(r['b']))==ends and set(js)<=set(ids(r))
        assert b29(n,'29A3')[1]['input']==receipts['29A2'][str(n)]
        A=readrows(verified29(n,'29A3','rules.csv'))
        T=readrows(verified29(n,'29A1','options.csv'))
        for j in js:
            a,=[x for x in A if int(x['route'])==i and x['rule']=='verified' and x['method']=='transfer' and int(x['task'])==j]
            v=V[i,j]
            x,=[z for z in T if int(z['task'])==j]
            assert int(x['independent']) and int(x['safe']) and x['parent']==x['restore']==r['parent']==r['restore']
            assert x['proposal']!=r['parent'] and a['jointstate']==r['composite']!=r['parent']
            assert int(a['allpos'])==int(a['strict'])==int(a['strong'])==1 and int(a['unsafe'])==0
            assert min(float(v[k]) for k in ['first_width','second_width'])>=4.
            assert min(int(v[k]) for k in ['first','second'])>=64
            regs.append(dict(scan=n,route=i,task=j,parent=r['parent'],with_all=r['composite'],without_one=a['bg'],
                    added=x['proposal'],calibrated=int(a['calibrated']),strict=int(a['strict']),strong=int(a['strong']),
                    two_endpoint_depth=int(a['depth']),eligible='existence'))
    assert len(regs)==4
    root=folder('R29')/out;root.mkdir(exist_ok=True)
    if (root/'pilot.json').exists():raise FileExistsError(root)
    files={}
    for n,(i,js,ends) in ROUTES.items():
        d=out29(n,out)
        with np.load(verified29(n,'29A1','camera.npz')) as q:
            K=q['K'];E=q['E'][i];C=q['command'][i]
        with np.load(verified28(n,'28A1','sources.npz')) as a:ref=a['rgb'][1].copy()
        assert ref.shape==(256,256,3) and ref.dtype==np.uint8
        k,e=lens(n,25,1.,256)
        np.testing.assert_allclose(e,E[0],atol=1.e-6)
        np.testing.assert_allclose(k,K,atol=1.e-6)
        V=variants(C);M=V@e
        np.testing.assert_allclose(M[0],E,atol=1.e-6)
        io.npz_atomic(d/'inputs.npz',reference=ref,K=K,command=V,E=M,modes=np.array(MODES),seeds=np.array(SEEDS))
        F=io.sha(d/'inputs.npz')
        io.put(d/'sealed.json',dict(scan=n,files={'inputs.npz':F},route=i,ends=ends,ids=js,receipt=receipts,code=io.sha(Path(__file__)),
            source=b28(n,'28A1')[2],reference=hashlib.sha256(ref.tobytes()).hexdigest()))
        files[str(n)]=F
        print('P1_EXISTENCE',n,ends,js,K.diagonal(),np.linalg.norm(V[0,-1,:3,3]),F,flush=True)
    table(root/'qualification.csv',regs)
    io.put(root/'pilot.json',dict(files=files,qualify=io.sha(root/'qualification.csv'),seeds=SEEDS,modes=MODES,maximum=16,
           scale=1.,inputs=receipts,readout='measured pose outside disputed region, 2 exposures, transfer, conditional abstention'))
    print('PILOT',io.sha(root/'pilot.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='29D0');a=p.parse_args()
    freeze(a.out)
