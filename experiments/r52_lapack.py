"""Read-only local and global sensitivity of R50P. No new model, score, or geometry edits.
The equality tangent is a conservative proxy, not a certificate for a nonlinear inequality.
"""
from pathlib import Path
import csv,sys,gc,math,json
from statistics import mean
import numpy as np
import torch
from scipy.sparse import csr_matrix
import r50_project as P,r50_feedback as G,r48_factor as B
from r48_front import R,J,k,init,load,read,sha
import r52_factor as reg
V=sha(Path(__file__).resolve())
DEST=J/'reports/52-rank-lapack'
STEPS=(1,30,60,90,120,150,180)
TOL=(.0001,.001,.01)
def policy():
    return dict(decomposition='symmetric float64 CPU LAPACK evd with finite, residual and orthogonality checks; no ridge or substitutions',program=V,previous=sha(P.OUT/'dev-sealed.json'),control=P.VERSION,stencil=G.PROG,scope=reg.verify(),
        snapshots=list(STEPS),sets=['all','violating'],views=[22,25,28],scans=list(reg.DEV),relative_singular_cutoffs=list(TOL),
        quantity='Derivatives at the previous accepted state after the original depth bounds. Exact boundary rows set aside. One block of 1008 parameters per source. All reliable vs only those violated at the next proposal.',
        retention='Fraction of squared weak-pixel Jacobian norm retained by the global numerical null projector. Also compare squared norms for the realized tangent step and the actual accepted step, normalized by raw proposal energy.',
        weak='Under two accepted edges and at least 1 pixel per 10 mm sensitivity to at least one. Only weak pixels sharing a nonzero control weight with selected constraint rows.',
        caveat='Equality tangent at previous state is not finite feasible projection, derivative rows can switch after the update. No inference about CD. The Adam proposal is conditional on earlier R50P accepted updates.')
def flat(g):return g.permute(0,2,3,1).reshape(3,-1).double()
def block(m,g,idx,weight,view):
    raw,bound=G.state(m,g)
    Y=G.expand(g)[view].tanh()
    interior=(raw[view]>m.bound[0][view])&(raw[view]<m.bound[1][view])
    slopes=(.5*m.modes[view]*(1-Y.square())*interior).flatten(1).T
    jc=(weight.T[:,:,None]*slopes[:,None,:]).reshape(-1,12)
    columns=(idx.T[:,:,None]*3+torch.arange(3,device=g.device)[None,None,:]).reshape(-1,12)
    f=csr_matrix((jc.cpu().numpy().flatten().astype(np.float64),columns.cpu().numpy().reshape(-1).astype(np.int32),
                  12*np.arange(len(jc)+1,dtype=np.int32)),shape=(len(jc),3*G.SIZE))
    f.eliminate_zeros()
    return f,slopes
def dense(A):
    return torch.as_tensor((A.T@A).toarray(),dtype=torch.float64,device='cuda')
def scalar(x):return float(x.detach().cpu())
def ratio(a,b):return scalar(a/b) if scalar(b)>1.e-24 else None
def energy(x,H):return torch.dot(x,H@x).clamp_min(0)
def inspect(scene):
    d=DEST/f'scan{scene}';src=P.OUT/f'scan{scene}'
    q=read(src/'sealed.json',read(P.OUT/'dev-sealed.json')[str(scene)])
    mov=src/'move-Project'
    R.match(mov/'verified.json',q['moves']['Project']);R.verify(mov)
    req=dict(scan=scene,contract=sha(DEST/'plan.json'),input=sha(mov/'verified.json'),membership=q['regions'])
    if (d/'verified.json').exists():R.verify(d,req);return
    _,w,_=B.inputs(scene);m=P.H.model(w)
    R.match(src/'membership.npz',q['regions'])
    info=load(src/'membership.npz')
    T=k.T;sel=T(info['active']).bool();weak=(T(info['support'])<2)&(T(info['parallax'])>=1.)
    lo,hi=[T(info[key]) for key in ('low','high')]
    assert (sel&weak).sum()==0 and sel.any() and weak.any()
    idx,weight,_=G.stencil('cuda')
    data=load(mov/'controls.npz')
    trial=T(data['trial']);accept=T(data['accepted'])
    assert tuple(accept.shape)==tuple(trial.shape)==(180,3,3,16,21)
    prior=torch.zeros_like(accept[0])
    with (mov/'projection.csv').open() as f:hist=list(csv.DictReader(f))
    assert len(hist)==180
    nt=3*G.SIZE
    rows=[];spectra={};marks=[]
    for t in STEPS:
        g=accept[t-2] if t>1 else prior
        trial_g=trial[t-1];after=accept[t-1]
        z0=G.state(m,g)[1];z1=G.state(m,trial_g)[1];z2=G.state(m,after)[1]
        assert float((z0-z0.clamp(lo,hi)).abs().max())<=P.EPS and float((z2-z2.clamp(lo,hi)).abs().max())<=P.EPS
        violated=sel&((z1-z1.clamp(lo,hi)).abs()>P.EPS)
        assert int(violated.sum())==int(hist[t-1]['violated'])
        proposal=flat(trial_g-g);accepted=flat(after-g)
        for i in range(3):
            M,slopes=block(m,g,idx,weight,i)
            physical=(G.expand(trial_g-g)[i].flatten(1).T*slopes).sum(-1)
            u=proposal[i];a=accepted[i]
            err=np.max(np.abs(M@u.cpu().numpy()-physical.cpu().numpy()))
            assert err<.0001,err
            marks.append(dict(step=t,source=i,maxerr_mm=float(err),shape=list(M.shape)))
            for key,selected in [('all',sel),('violating',violated)]:
                on=selected[i].flatten()
                nodes=G.pool(on.float()[None],(idx,weight))[0]
                touch=sum(nodes[j]*h for j,h in zip(idx,weight))>0
                weak_touch=touch&weak[i].flatten()
                ix=on.cpu().numpy();ixw=weak_touch.cpu().numpy()
                A=M[ix];W=M[ixw]
                H=dense(A);C=dense(W)
                a0=H.cpu().numpy()
                assert np.isfinite(a0).all() and torch.isfinite(C).all() and np.array_equal(a0,a0.T)
                import scipy.linalg as sla
                l,u0=sla.eigh(a0,driver='evd',check_finite=True,overwrite_a=False)
                vals=torch.from_numpy(l).cuda()
                U=torch.from_numpy(u0).cuda()
                assert torch.isfinite(U).all() and torch.isfinite(vals).all()
                residual=scalar((H@U-U*vals[None]).norm())/max(1.,scalar(H.norm()))
                orthog=scalar((U.T@U-torch.eye(nt,dtype=U.dtype,device=U.device)).abs().max())
                assert max(residual,orthog)<1.e-9,(residual,orthog)
                marks[-1][key+'_residual']=residual
                marks[-1][key+'_orthogonality']=orthog
                assert scalar(vals[0])>=-1.e-8*max(1.,scalar(vals[-1]))
                vals=vals.clamp_min(0.)
                en=torch.diag(U.T@C@U).clamp_min(0.)
                assert torch.allclose(en.sum(),C.trace(),rtol=1.e-7,atol=1.e-7)
                key0=f't{t}_v{i}_{key}';spectra[key0+'_singular']=vals.sqrt().cpu().numpy()
                spectra[key0+'_weak']=en.cpu().numpy()
                h=H.reshape(G.SIZE,3,G.SIZE,3);ii=torch.arange(G.SIZE,device='cuda')
                nn=torch.from_numpy(np.linalg.eigvalsh(h[ii,:,ii,:].cpu().numpy())).cuda().clamp_min(0)
                ss=nn[:,-1]>0
                band=weak_touch.reshape_as(weak[i])
                e0=(z1[i][band]-z0[i][band]).double().square().sum()
                e1=(z2[i][band]-z0[i][band]).double().square().sum()
                row=dict(scan=scene,step=t,source=i,arm=key,rows=A.shape[0],nonzero=int((np.diff(A.indptr)>0).sum()),
                   touched=int(weak_touch.sum()),weak=int(weak[i].sum()),controls=nt,nodes=int(ss.sum()),
                   raw_energy=scalar(energy(u,C)),weak_energy=scalar(en.sum()),accepted_ratio=ratio(energy(a,C),energy(u,C)),
                   nonlinear_ratio=ratio(e1,e0),max_fwd_error_mm=float(err))
                for tol in TOL:
                    hard=vals>tol*tol*vals[-1]
                    keep=~hard;basis=U[:,keep];v=basis@(basis.T@u)
                    full=(nn[:,0]>tol*tol*nn[:,-1])&ss
                    rows.append(dict(row,threshold=tol,rank=int(hard.sum()),available=int(keep.sum()),nodes_full=int(full.sum()),
                        retain=ratio(en[keep].sum(),en.sum()),tangent_ratio=ratio(energy(v,C),energy(u,C)),
                        retained_step=ratio(v.dot(v),u.dot(u)),linearized_cost=ratio(energy(v,H),energy(u,H))))
        print('RANKSTEP',scene,t,int(violated.sum()),round(max(x['maxerr_mm'] for x in marks),8),flush=True)
    R.table(d/'rank.csv',rows);R.put(d/'interpolation.json',marks)
    with R.produce(d/'spectrum.npz') as f:np.savez_compressed(f,**spectra)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
def reduce():
    rows=[];proof={}
    for n in reg.DEV:
        d=DEST/f'scan{n}';R.verify(d)
        proof[str(n)]=sha(d/'verified.json')
        with (d/'rank.csv').open() as f:rows+=list(csv.DictReader(f))
    assert len(rows)==len(reg.DEV)*len(STEPS)*3*2*len(TOL)
    out=[]
    for label in ('all','violating'):
        for tol in TOL:
            for n in reg.DEV:
                p=[x for x in rows if x['arm']==label and int(x['scan'])==n and float(x['threshold'])==tol]
                def avg(key):
                    a=[float(r[key]) for r in p if r[key]!=''];return mean(a) if a else None
                def sr(k,z):
                    den=sum(float(r[z]) for r in p)
                    return sum(float(r[k]) for r in p)/den if den>0 else None
                out.append(dict(scan=n,arm=label,threshold=tol,rank=avg('rank'),available=avg('available'),
                    constrain=avg('rows'),nonzero=avg('nonzero'),touch=sr('touched','weak'),localfull=sr('nodes_full','nodes'),retain=avg('retain'),
                    tangent=avg('tangent_ratio'),accepted=avg('accepted_ratio'),actual=avg('nonlinear_ratio'),kept=avg('retained_step'),
                    valid_blocks=sum(x['retain']!='' for x in p)))
            show=out[-len(reg.DEV):]
            keys=['rank','available','constrain','touch','localfull','retain','tangent','accepted','actual','kept']
            print('TANGENT',label,tol,*[round(mean(r[t] for r in show if r[t] is not None),6) for t in keys],flush=True)
    R.table(DEST/'scene.csv',out)
    R.seal(DEST,dict(proof=proof,program=V),[DEST/'plan.json',DEST/'scene.csv'])
    R.verify(DEST)
@torch.no_grad()
def main():
    init();k.precise()
    R.put(DEST/'plan.json',policy())
    for n in reg.DEV:inspect(n)
    reduce()
if __name__=='__main__':main()
