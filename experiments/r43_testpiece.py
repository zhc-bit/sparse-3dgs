"""R43C, deterministic CPU checks without any photographed data.
A small dense full-image solve and unrelated angular test directions.
"""
import numpy as np
import torch
from torch.nn.functional import normalize
from . import r43_piece as piece,r43_points as sh,r43_fitter as fit,r43_linear as la
from .r43_testfit import op

DIM=(3,4,8)
def fixture(dtype):
    torch.manual_seed(4492)
    a,h,w=DIM;n=a*h*w
    k=torch.arange(n);u=(k%w).to(dtype);v=(k//w%h).to(dtype)
    p=torch.stack((u,v,torch.ones(n,dtype=dtype)*1000.),1)*.001
    q=torch.zeros((n,4),dtype=dtype)
    angle=.025*torch.sin(u+.3*v)
    q[:,0]=torch.cos(angle);q[:,2]=torch.sin(angle)
    field=dict(xyz=p,scale=torch.full((n,2),.001,dtype=dtype),quat=q)
    c0=.4+torch.rand(n,3,dtype=dtype)*.12
    d=normalize(torch.tensor([[.3,.2,-1.],[-.3,.15,-1.],[.05,-.24,-1.]],dtype=dtype)[None]
          +.06*torch.randn(n,3,3,dtype=dtype),dim=-1)
    b=torch.randn(n,3,3,dtype=dtype)*.014
    views=[];h0=torch.zeros(n,dtype=dtype);bar=torch.zeros_like(c0)
    for j in range(6):
        W=.66*torch.eye(n,dtype=dtype)
        W[k,torch.randperm(n)]+=.21
        weight=.5
        y=W@(c0+((d[:,j%3,:,None])*b).sum(1))
        v=W.sum(0)*weight;h0+=v;bar+=v[:,None]*d[:,j%3]
        views.append(dict(d=d[:,j%3],v=v,W=W,y=y,weight=weight))
    return field,c0,(views,h0,bar/h0[:,None],0.)
def segmentation():
    field,c,S=fixture(torch.double)
    d,v=fit.source_mapping(S)
    f=piece.groups(field,d,v,DIM)
    assert f.num==6 and f.total==len(c)
    assert f.ids.tolist()[:4]==[0,1,2,3]
    # Break 3 separate 4x4 cells on different grounds.
    idx=torch.arange(32);left=(idx%8<4)&(idx%8>=2)
    field['xyz'][idx[left],2]+=.01
    v[32+idx[left],2]=v[32+idx[left],0]*.0001
    field['quat'][64+idx[left]]=torch.tensor([.8660254037844386,0.,.5,0.],dtype=torch.double)
    g=piece.groups(field,d,v,DIM)
    assert g.num==9 and (g.sizes==8).sum()==6 and (g.sizes==16).sum()==3
    cell=torch.full((len(d),),-1)
    cell[g.ids]=g.gid
    for start in [0,32,64]:assert cell[start]!=cell[start+2]
    only=torch.zeros_like(v);only[:,0]=1.
    e=piece.groups(field,d,only,DIM)
    assert e.total==0 and e.num==0
    _,_,S=fixture(torch.double)
    for w in S[0]:
        w['d']=S[0][0]['d'].clone()
    S=(S[0],S[1],S[0][0]['d'],S[3])
    p,a,b,meta=piece.prepare(field,S,3,DIM)
    assert meta['rank'].max()==0
    print('TOPOLOGY43',f.num,g.num,e.num,meta['rank'].max(),flush=True)

def dense(c0,S,m):
    v0=S[0];n=len(c0);A=[];rhs=[];g=m.seg
    assert (m.rank>=2).all()
    for j,v in enumerate(v0):
        W=v['W'];w=v['weight']**.5
        U=torch.cat([torch.ones_like(c0[:,:1]),v['d']-S[2]],1)
        D=(W[:,:,None]*U[None]).flatten(1)
        R=torch.zeros(n,g.num,3,dtype=c0.dtype)
        R[g.ids,g.gid]=m.X[:,j%3]
        A.append(w*torch.cat([D,W@R.flatten(1)],1))
        rhs.append(w*(v['y']-W@c0))
    A=torch.cat(A);rhs=torch.cat(rhs)
    reg=torch.ones(A.shape[-1],dtype=A.dtype);reg[:4*n]=.035
    target=torch.linalg.solve(A.T@A+torch.diag(reg),A.T@rhs)
    err=((A@target-rhs).square().sum()+(target.square()*reg[:,None]).sum())
    den=3*v0[0]['weight']*v0[0]['y'].numel()*2
    assert (c0+target[:4*n:4]).min()>.1 and (c0+target[:4*n:4]).max()<.9
    return float(err/den),target[4*n:].reshape(g.num,3,3)

def verify(dtype,L):
    field,c,S=fixture(dtype)
    p,a,b,data=piece.prepare(field,S,L,DIM)
    assert a.rank.sum()==b.rank.sum() and a.rank.sum()>=12
    d,v=fit.source_mapping(S)
    d=normalize(torch.randn(len(d),7,3,dtype=dtype),dim=-1)
    for m in (a,b):
        seg=m.seg;ids=seg.ids
        vloc=d[ids].double()@seg.frame
        local=torch.cat([sh.band(vloc,l)/piece.scale(l) for l in piece.scales(m.L)],2)
        err=((local@m.U[seg.gid])-(sh.design(d[ids],m.L)[:,:,m.start:]@m.P)).abs().max()
        assert err<(1.e-11 if dtype==torch.double else 1.e-5),err
        snap,hist,_,diag,coeff=piece.run(S,c,op,p,m,384,checkpoints=(24,96))
        row=hist[-1]
        assert diag['params']==12*len(c)+3*int(a.rank.sum())
        assert diag['shared_eff']>0
        loss=cdiff=0.
        if dtype==torch.double:
            value,w=dense(c,S,m)
            loss=abs(value-row['obj']);cdiff=float((w-coeff).abs().max())
            assert loss<1.e-13 and cdiff<2.e-6,(loss,cdiff)
        print('PATCH43',dtype,L,m.L,diag['patch2'],diag['patch3'],diag['params'],
             *(format(x,'.4g') for x in (float(err),row['recovery_error'],loss,cdiff)),flush=True)


def rank3_and_fallback(dtype):
    field,c,S=fixture(dtype)
    torch.manual_seed(43777)
    for role in ('full','empty','flat'):
        d=normalize(torch.randn(len(c),3,3,dtype=dtype),dim=-1)
        # Keep the observing cameras on the same side of the test plane.
        d[:,:,2]=-d[:,:,2].abs()-.13
        d=normalize(d,dim=-1)
        if role=='flat':d=d[:,:1].expand(-1,3,-1)
        vs,h,_,adj=S
        bar=torch.zeros_like(c)
        for i,a in enumerate(vs):
            a['d']=d[:,i%3].contiguous();bar+=a['v'][:,None]*a['d']
        S=(vs,h,bar/h[:,None],adj)
        field['scale'].fill_(.001)
        if role=='empty':field['xyz']*=1000.
        p,a,b,meta=piece.prepare(field,S,3,DIM)
        if role=='empty':
            assert a.seg.num==0
            field['xyz']/=1000.
        if role=='full':
            assert a.seg.num==6 and (a.rank==3).all(),(a.seg.num,meta['low'],meta['high'])
        else:assert not a.rank.count_nonzero()
        row=[]
        for mode in [a,b]:
            fields,hist,_,diag,co=piece.run(S,c,op,p,mode,96)
            if role!='full':
                assert not co.count_nonzero()
                fix=[]
                fit.run('SH1',S,c,op,lambda t,z,*rest:fix.append(z),steps=(96,))
                for cam in vs:
                    torch.testing.assert_close(sh.raw(fields,cam['d']),sh.raw(fix[0],cam['d']),rtol=1.e-6,atol=1.e-6)
            row.append(diag['params'])
        assert row[0]==row[1]
        print('STRESS43',dtype,role,a.seg.num,int(a.rank.sum()),row[0],flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);segmentation()
    for dtype in (torch.double,torch.float32):rank3_and_fallback(dtype)
    for L in (2,3):
        for dtype in (torch.double,torch.float32):verify(dtype,L)
