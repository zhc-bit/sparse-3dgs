"""58A. In three views, distinguish re-using a stereo edge and borrowing
shape from the other two edges. Never move the final position reference or
replace observations accepted in the initial sweep. No scoring assets.
"""
from pathlib import Path
import sys,torch,numpy as np
from itertools import combinations,permutations
from r57_witness import stereo,G
from r53_diffuse import build,sha,J,R,read,load,B,T,k,solve
from r54_phase import refine
from r53_build import A,PIN
P=sha(Path(__file__).resolve());TAGS=['OtherPair','SamePair','BothPairs','MovedMap']
FINE='01d820c5f90a2f23d58bc28938b7df4c8a812a0b54e18e9c1beb38de12c033b4'
def extra(new,b):
    d=T(b['d']);m=T(b['valid']).bool()
    a=new['cycle_valid']&~m
    q=torch.where(a,new['cycle'],d)
    assert torch.equal(q[m],d[m]) and float(q.abs().max())<=12.00001
    return dict(cycle=q,cycle_valid=m|a)
def baseline(n,w,K,im,u,z,b):
    d={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    for i,j in d:G.cycle(z,d,i,j)
    obs=G.stack_33(w,d)
    values=dict(Fine=extra(obs,b),Small={t:obs[t] for t in ['cycle','cycle_valid']})
    out,_=refine(n,w,u,b,values)
    root=J/'results/R54C';p=root/f'scan{n}'
    proof=read(p/'sealed.json',read(root/'dev-sealed.json',FINE)[str(n)])
    for tag,(state,_) in out.items():
        f=tag+'-state.npz'
        obj=load(R.match(p/f,proof['tables'][f]))
        assert B.sig(state)==B.sig(obj),tag
    return values
def shape(w,u,v,b,bank):
    z=T(u['z']);dv=T(b['d']);m=T(b['valid']).bool()
    allstep,tr=solve(w,u,dv,m)
    assert torch.equal(z+.001*allstep,T(v['z']))
    each={};tracks=dict(combined=tr)
    # The legacy PCG reduces its dot products over every camera. Solve an
    # isolated RHS per directed pair to keep its Krylov coefficients separate.
    for i,j in permutations(range(3),2):
        a=torch.zeros_like(m);d=torch.zeros_like(dv)
        a[i]=bank[i,j]['cycle']
        d[i]=torch.where(a[i],bank[i,j]['d'],0.)
        step,history=solve(w,u,d,a)
        assert not any(step[r].any() for r in range(3) if r!=i)
        tracks[f'{i}{j}']=history
        each[i,j]=step[i]
    assert len(each)==6
    return each,allstep,tracks
def rescan(n,w,K,im,z,b,singles,allstep,tag):
    bank={};details=[]
    for i,j in combinations(range(3),2):
        third=3-i-j
        v=torch.zeros_like(z)
        for i0,j0 in [(i,j),(j,i)]:
            if tag=='BothPairs':inc=allstep[i0]
            elif tag=='SamePair':inc=singles[i0,j0]
            else:
                inc=singles[i0,third]
                if tag=='MovedMap':
                    inc=inc.roll((252,336),(0,1))
                    assert torch.equal(inc.roll((-252,-336),(0,1)),singles[i0,third])
            v[i0]=inc
        pos=z+.001*v
        if tag=='BothPairs':assert torch.equal(pos[i],(z+.001*allstep)[i])
        q={(a,c):G.sweep(0,w,K,im,pos,a,c,49,5) for a,c in [(i,j),(j,i)]}
        for a,c in q:G.cycle(pos,q,a,c)
        for (a,c),r in q.items():
            observed=pos[a].double()*1000.+r['d'].double()
            total=observed-z[a].double()*1000.
            step=total.float();keep=r['cycle']&(total.abs()<=12.)
            err=(z[a].double()*1000.+step.double()-observed).abs()
            assert float(err[keep].max())<1.e-5
            grad=[(v[a].diff(dim=axis)).abs().mean() for axis in (0,1)]
            details.append(dict(origin=a,other=c,third=third,shift=float(v[a].abs().mean()),
                gradient=float(sum(grad)*.5),raw=int(r['cycle'].sum()),outside=int((r['cycle']&~keep).sum()),
                final=int(keep.sum()),conversion=float(err[keep].max()),hash=k.rawsha(k.arr(v[a]))))
            bank[a,c]=dict(r,d=step,cycle=keep)
    data=G.stack_33(w,bank)
    return extra(data,b),details
def collect(n,trip,w,u,v,b):
    K,_,imgs,_=trip;K=T(K);im=T(np.stack(imgs))/255.;z=T(u['z'])
    t=A.N.sync();s=stereo(w,K,im,z,b);q=A.N.sync()
    singles,allstep,tracks=shape(w,u,v,b,s);r=A.N.sync()
    base=baseline(n,w,K,im,u,z,b);t1=A.N.sync()
    info=dict(first=q-t,solve_all=r-q,control=t1-r,traces=tracks,prior=FINE)
    ref=base['Fine']['cycle_valid']&~T(b['valid']).bool()
    data={}
    for tag in TAGS:
        t=A.N.sync();x,rows=rescan(n,w,K,im,z,b,singles,allstep,tag);data[tag]=x
        m=x['cycle_valid']&~T(b['valid']).bool();p=m&ref
        info[tag]=dict(added=int(m.sum()),common=int(p.sum()),gain=int((m&~ref).sum()),lost=int((ref&~m).sum()),
                       diff=float((x['cycle']-base['Fine']['cycle'])[p].abs().mean()),pairs=rows,seconds=A.N.sync()-t)
    return data,info,base
def maker(n,trip,w,src,u,v,b):
    obs,diag,_=collect(n,trip,w,u,v,b)
    out,trace=refine(n,w,u,b,obs)
    assert all(a['change']==0. and a['lost']==0 for _,a in out.values())
    trace.update(scans=diag,parent=sha(src/'stereo-U70/verified.json'))
    print('RESHAPE',n,[(t,diag[t]['added'],diag[t]['common']) for t in TAGS],flush=True)
    return out,trace
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R58A',P,TAGS,maker,'Use the two other directed stereo edges to reshape source patches for missing measurements. Original T and S rules. Same, pooled and cyclically displaced controls.','58limitA',2800000000)
