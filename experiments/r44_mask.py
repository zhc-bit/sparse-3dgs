"""44A intermediate protection masks. Keep the exact float-to-double and
bitwise depth semantics. No approximate early exit or geometry tolerance.
The immutable CPU verifier remains the independent acceptance test.
"""
import torch,numpy as np

def move(ids,dev,dtype):
    return torch.as_tensor(np.asarray(ids).copy(),device=dev,dtype=dtype)

class Domain:
    def __init__(self,s,u,stable,dev):
        assert stable.dtype==bool and stable.shape==s.ids['uid'].shape
        self.before=move(s.ids['uid'],dev,torch.long)
        self.after=move(u.ids['uid'],dev,torch.long)
        self.stable=move(stable,dev,torch.bool)
    @torch.no_grad()
    def run(self,a,b,full):
        z,w=a['z'].contiguous(),b['z'].contiguous()
        assert z.ndim==2 and z.shape==w.shape and z.dtype==w.dtype and z.dtype in (torch.float32,torch.float64)
        tp=torch.int32 if z.dtype==torch.float32 else torch.int64
        dif=z.view(tp)!=w.view(tp)
        ids=[a['id'].long(),b['id'].long()]
        positive=[i>=0 for i in ids]
        guards=[]
        for x,t,h,uid in zip((a,b),ids,positive,(self.before,self.after)):
            assert t.shape==z.shape and x['alpha'].shape==z.shape and x['rgb'].shape==z.shape+(3,)
            guards.extend((t.min()>=-1,t.max()<len(uid),x['z'].isfinite().all(),
                           (h==((x['z']>.01)&(x['alpha']>=.5))).all()))
        h,g=positive
        old=self.before[ids[0]].masked_fill(~h,-1)
        new=self.after[ids[1]].masked_fill(~g,-1)
        ident=old!=new;hit=h!=g;lock=h&self.stable[ids[0]]
        dr=(a['rgb'].double()-b['rgb'].double()).abs().amax(-1)
        da=(a['alpha'].double()-b['alpha'].double()).abs()
        guards.extend((dr.isfinite().all(),da.isfinite().all(),lock.any()))
        change=dif|hit|(dr>.01)|(da>.01)
        bad=(change if full else (change&lock))|(ident&lock)
        nums=torch.stack([m.sum() for m in (lock,lock&hit,lock&dif,lock&ident,hit,dif,ident,h&~g,g&~h,h&g&ident)])
        peaks=torch.stack([dr.masked_fill(~lock,0.).max(),da.masked_fill(~lock,0.).max(),dr.max(),da.max()])
        assert torch.stack(guards).all()
        n,hp,zp,ip,ha,za,ia,lost,gained,swaps=nums.tolist()
        rp,ap,ra,aa=peaks.tolist()
        sta=dict(pixels=n,hit_flips=hp,z_changes=zp,identity_changes=ip,maxima=dict(rgb=rp,alpha=ap),
                 passed=not (hp or zp or ip or max(rp,ap)>.01))
        allpix=dict(pixels=z.numel(),hit_flips=ha,z_changes=za,identity_changes=ia,
                 maxima=dict(rgb=ra,alpha=aa),lost=lost,gained=gained,swaps=swaps,
                 passed=not (ha or za or max(ra,aa)>.01))
        ok=sta['passed'] and (not full or allpix['passed'])
        bad=bad.cpu().numpy()
        assert ok==bool(not bad.any())
        return bad,dict(stable=sta,whole=allpix,passed=ok,full=bool(full))
