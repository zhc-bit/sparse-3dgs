"""38E. Locked readout of opacity-complement probes, including screen-space controls."""
from .r38_display import *
from .r38_eval import score38
from . import r38_display as display
@torch.no_grad()
def test38e(n,ns,src,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    if saved38(n,tag,lock,keys38()):return
    q=receipt38(n,src)[1]
    assert q['code']==io.sha(Path(display.__file__)) and q['arms']==keys38()
    assert q['lock']==freeze38([trunk36(ns),held38(ns)],ns)
    w,model,stamp=model38d(n,ns);assert stamp==q['stamp']
    score38(n,ns,src,tag,lock,w,model,keys38(),{},display38,start,__file__,dict(code=q['code']))
if __name__=='__main__':
    a,ns=args37(['src']);lock=freeze38([a.src],ns)
    for n in a.scan:test38e(n,ns,a.src,a.out,lock)