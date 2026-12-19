"""R46B3. Repeat the R44A ordinary gradient split and signed split under R46A1 inputs.
The only adaptation to fitting is to use the correct matched or full sensor source images.
"""
from . import r46_transfer as G,r44_trial as T,r46_moveseal as S
from .r46_transfer import P,R,B,rec,k,F,L,SIX,PARENTS,NS,patch,torch,np,cv2,gc,argparse,CAP,Path
from .r44_trial import B as vote
import time
METHODS=('Gradient','Signed')
PINS={'Krebuild':'8831d4b4dda60fa4f081804cd49e8d701705ebc85d0993bc7419e4eb542ce3c1','Native':'beb2954dd7a6894da3037c57514cdb177408d44997e4fa5775d5be96eb7a2328'}
def samples(X,arm):
    n=X.n;src,med,q,h=G.files(n,arm)
    if arm=='Native':
        name,trip,_=k.read_inputs(rec.match(src.parent/'triplet.json',q['files']['triplet.json']))
        prefix='sensor-'
    else:
        name,trip,_=F.read(n);prefix='matched-'
    assert name==f'scan{n}'
    cameras=[v for v in X.actual if v.key.startswith(prefix)]
    assert [v.source for v in cameras]==list(P.VIEW)
    for cam,K,E,img in zip(cameras,*trip[:3]):
        np.testing.assert_allclose(cam.k,K,atol=2.e-5,rtol=1.e-6)
        np.testing.assert_allclose(cam.e,E,atol=2.e-6,rtol=0.)
        assert img.shape==(cam.height,cam.width,3) and img.dtype==np.uint8
    return [*zip(X.work,X.rgb),*zip(cameras,trip[2])]
def source(n,arm):
    scene=S.verify(arm,'move1',PINS[arm])['scenes'][str(n)]
    rec.match(G.place(n,arm,'move1')/'verified.json',scene['source'])
    return scene
def replay(n,arm,tag,key,base):
    assert key in METHODS
    with G.scope(arm,'move1'):
        d=T.root(n,tag,CAP,key);a=rec.verify(d)
        assert a['request']['parent']['source']['aperture']==arm
        state,s=T.archive(n,tag,CAP,key,base)
        assert s['end']==state.fingerprint and 0<=s['net']<=CAP
        return state,s,d
def run(n,arm,tag):
    st=R.now();scene=source(n,arm)
    args=NS(tag=tag,action='vote',book=arm,key='Parent',parent='move1',seal=G.ROOT,arms=METHODS,budget=CAP,output=tag)
    print('SPLIT_START',n,arm,tag,flush=True)
    with G.scope(arm,'move1'),patch.object(T.F,'examples',lambda x:samples(x,arm)),patch.object(R,'meta',lambda *s:G.protocol(__file__,S.__file__,*s)):
        vote.run(n,args)
        gc.collect();torch.cuda.empty_cache()
        T.real(n,args)
        for key in METHODS:
            d=T.root(n,tag,CAP,key);v=rec.verify(d);q=v['request']
            assert v['net']<=CAP and q['parent']['parent']==scene['source']
            assert q['start']==scene['parent'] and q['parent']['source']['aperture']==arm
            print('SPLIT_DONE',n,arm,key,v['net'],rec.sha(d/'verified.json'),flush=True)
    print('SPLIT_SCENE',n,arm,round(R.now()-st,3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--scan',nargs='+',type=int,choices=SIX,required=True)
    p.add_argument('--aperture',nargs='+',choices=PARENTS,default=list(PARENTS))
    a=p.parse_args();R.setup();cv2.setNumThreads(1);R.renderer.check_id()
    for arm in a.aperture:
        for n in a.scan:run(n,arm,a.tag);gc.collect();torch.cuda.empty_cache()
