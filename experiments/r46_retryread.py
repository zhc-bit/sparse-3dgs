"""Isolate readout retry B. Bind R44 layer restoration to the six signed R46 scenes."""
from . import r46_rebuiltviews as V,r46_rebuiltreport as H
from .r46_rebuiltviews import rec,SIX,D,G,B,R,cv2,serve,torch,gc,patch,argparse
from contextlib import ExitStack
def main(k):
    assert k.tag=='cold2' and __debug__ and len(k.seal)==64 and tuple(SIX)==(55,63,65,69,83,97)
    book=D.locked(k.tag,k.seal)
    assert set(book)==set(map(str,SIX))
    original=D.root;decode=B.restore;bind=G.protocol
    def root(tag,stage='state'):
        d=original(tag,stage)
        return rec.checked(d/'v2') if stage=='read' else d
    def restore(src,*args,**kwargs):
        # The layer digest and per-run model are validated by V.load_k first.
        with patch.object(rec,'DEV',SIX):
            out=decode(src,*args,**kwargs)
        assert out['scan']==current and str(current) in book
        return out
    def provenance(*files):
        return bind(*files,__file__)
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(D,'root',root))
        ctx.enter_context(patch.object(B,'restore',restore))
        ctx.enter_context(patch.object(G,'protocol',provenance))
        if k.step=='summary':
            H.summary(k.tag,k.seal)
            return
        R.setup();cv2.setNumThreads(1);serve.check_id()
        for current in SIX:
            V.views(current,k.tag,k.seal)
            gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=['views','summary']);p.add_argument('--tag',required=True);p.add_argument('--seal',required=True)
    main(p.parse_args())
