"""What changed when the median contributor ID changed? Fixed DTU fields, no fitting."""
import r52_paths as A
from r52_seal import *
import torch,numpy as np,gc
from statistics import mean
from r52_portable import pack,asc
SELF=sha(Path(__file__))
DEST=PAPER/'neighbor'/SELF[:12]
PAIRS=[v for v in A.PAIRS if v[0] in ('M','T','S','D3','repeat2')]
TAGS=tuple(sorted(set(t for label,x,y in PAIRS for t in [x,y])))
H,W=504,672
N=H*W
def trial(n):
    s=F.inputs(n)
    a=R.verify(s)
    with np.load(s/'evidence.npz',allow_pickle=False) as f:
        K0=torch.as_tensor(f['K'],dtype=torch.float64,device='cuda')
        E=torch.as_tensor(f['E'],dtype=torch.float64,device='cuda')
    spec=dict(scan=n,program=SELF,gate=gate()[1],prior=sha(A.ROOT/'total/verified.json'),pairs=[list(v) for v in PAIRS],
        inputs=sha(s/'verified.json'),reader=A.PROG,shape=[3,H,W],classes=['no depth in one field','same median id','same source 8-neighbor','same source further','different source'],
        scope='One ray at two frozen endpoints; absolute differences are in camera-axis mm. Index distance is measured on source work grids. Neither a new ID nor a large axial jump certifies a distinct surface.')
    d=DEST/f'scan{n}'
    if (d/'verified.json').exists():R.verify(d,spec);return
    counts=A.records(n);data,truth=A.V.bank(n)
    models={t:A.V.prediction(n,t,None) for t in TAGS}
    test={};allpasses=[]
    yy,xx=torch.meshgrid(torch.arange(H,device='cuda'),torch.arange(W,device='cuda'),indexing='ij')
    xy=torch.stack([xx,yy],2).reshape(1,N,2)
    for t,(_,obj) in models.items():
        x=obj.geo['xyz'].double().view(3,N,3)
        p=(x@E[:,:3,:3].transpose(1,2)+E[:,:3,3].unsqueeze(1))@K0[:,:3,:3].transpose(1,2)
        assert (p[:,:,2]>0).all()
        delta=(p[:,:,:2]/p[:,:,2:]-xy).abs()
        mx=float(delta.max());assert mx<.01,(n,t,mx,delta.mean().item())
        test[t]=mx
    # Reconcile every event with the previously verified 5-mm four-state transition table.
    prior=A.ROOT/f'scan{n}';R.verify(prior)
    orig={(int(r['camera']),r['part'],r['arm']):r for r in A.rows(prior/'transitions.csv')}
    for v,k,e,im,y,regions in data:
        p={};z={};correct={}
        for t in TAGS:
            r=models[t][0](v,k,e);h=counts[t][0][v]
            assert all(A.E.msha(r[key])==h[key] for key in ('id','z','alpha'))
            p[t]=r['id'].reshape_as(y)
            z[t]=A.E.depths(r['z']);correct[t]=(z[t]-y.double()).abs()<=5.
            assert torch.equal(z[t].isfinite(),p[t]>=0);del r
        for arm,u,w in PAIRS:
            idx=torch.where(((correct[u]^correct[w])&(y>0)).flatten())[0]
            aa=p[u].flatten()[idx].long();bb=p[w].flatten()[idx].long()
            valid=(aa>=0)&(bb>=0);same=(aa==bb)
            src=aa//N==bb//N
            adj=src&(((aa%W)-(bb%W)).abs()<=1)&((((aa%N)//W)-((bb%N)//W)).abs()<=1)
            label=torch.where(~valid,0,torch.where(same,1,torch.where(adj,2,torch.where(src,3,4)))).byte()
            jump=(z[u].flatten()[idx]-z[w].flatten()[idx]).abs()
            cat=(jump>1.).byte()+(jump>5.).byte()+(jump>20.).byte()
            xyz1=models[u][1].geo['xyz'][aa.clamp_min(0)]
            xyz2=models[w][1].geo['xyz'][bb.clamp_min(0)]
            gap=1000.*(xyz1.double()-xyz2.double()).norm(dim=-1)
            band=(gap>1.).byte()+(gap>5.).byte()+(gap>20.).byte()
            loss=correct[u].flatten()[idx].byte()
            code=((loss*5+label)*4+cat)*4+band
            assert not (same&~valid).any()
            for part,(mask,_) in regions.items():
                rec=orig[v,part,arm];ok=mask.flatten()[idx]
                h=np.bincount(code[ok].cpu().numpy(),minlength=160).reshape(2,5,4,4)
                for j,key in enumerate(('gain','loss')):
                    miss='from_miss' if j==0 else 'to_miss'
                    assert h[j].sum()==int(rec[key]) and h[j,0].sum()==int(rec[miss])
                    q=h[j,2:]
                    assert q.sum()==int(rec['changed_'+key])
                    row=dict(scan=n,camera=v,part=part,arm=arm,action=key,n=int(rec['n']),events=int(h[j].sum()),missing=int(h[j,0].sum()),
                        same=int(h[j,1].sum()),neighbor=int(h[j,2].sum()),farther=int(h[j,3].sum()),other=int(h[j,4].sum()),switched=int(q.sum()),
                        z1=int(q[:,:1].sum()),z5=int(q[:,:2].sum()),z20=int(q[:,:3].sum()),xyz1=int(q[:,:,:1].sum()),xyz5=int(q[:,:,:2].sum()),
                        xyz20=int(q[:,:,:3].sum()),other5=int(q[2,:2].sum()),neighbor5=int(q[0,:2].sum()))
                    assert row['switched']==row['events']-row['missing']-row['same']
                    allpasses.append(row)
    assert len(allpasses)==25*5*2*2
    R.table(d/'cameras.csv',allpasses);R.put(d/'checks.json',test)
    R.seal(d,spec,[d/'cameras.csv',d/'checks.json']);R.verify(d,spec)
    print('NEIGHBOR52',n,max(test.values()),len(allpasses),sha(d/'verified.json'),flush=True)
def combine():
    proof={};detail=[];pairs=[];roll=[]
    cols='events missing same neighbor farther other switched z1 z5 z20 xyz1 xyz5 xyz20 other5 neighbor5'.split()
    for n in ALL:
        d=DEST/f'scan{n}';R.verify(d);proof[str(n)]=sha(d/'verified.json')
        r=A.rows(d/'cameras.csv')
        for part in ('whole','fg'):
            for arm,u,w in PAIRS:
                out={}
                for key in ('gain','loss'):
                    sub=[a for a in r if a['part']==part and a['arm']==arm and a['action']==key]
                    assert len(sub)==25 and set(int(t['camera']) for t in sub)==set(HELD)
                    h={c:mean(A.shift(t,c) for t in sub) for c in cols}
                    assert h['switched']>0
                    pct={v+'_pct':100.*h[v]/h['switched'] for v in cols[3:] if v!='switched'}
                    detail.append(dict(scan=n,part=part,arm=arm,key=key,**h,**pct))
                    out[key]=h
                pairs.append(dict(scan=n,part=part,arm=arm,**{c:out['gain'][c]-out['loss'][c] for c in cols}))
    for part in ('whole','fg'):
        for arm,u,w in PAIRS:
            a=[t for t in pairs if t['part']==part and t['arm']==arm]
            h={c:mean(t[c] for t in a) for c in cols}
            assert abs(h['switched']-h['neighbor']-h['farther']-h['other'])<1e-8
            if arm=='T':assert h['same']==0.
            z=dict(part=part,arm=arm,**h)
            for key in ('gain','loss'):
                b=[t for t in detail if t['part']==part and t['arm']==arm and t['key']==key]
                for c in ['neighbor','farther','other','z1','z5','z20','xyz5']:
                    z[key+'_'+c]=mean(t[c+'_pct'] for t in b)
            roll.append(z)
            print('DELTA52',part,arm,*[round(h[c],6) for c in ('missing','same','neighbor','farther','other','z5','xyz5')],flush=True)
    out=DEST/'summary'
    for key,rows in [('detail',detail),('net',pairs),('mean',roll)]:R.table(out/(key+'.csv'),rows)
    R.put(out/'all.json',dict(detail=detail,net=pairs,summary=roll))
    R.seal(out,dict(program=SELF,scans=proof),[out/t for t in ('detail.csv','net.csv','mean.csv','all.json')]);R.verify(out)
    names='events missing same neighbor farther other z5 xyz5'.split()
    pack('neighbor',['part','arm','net','miss','same','adj','otherXY','camera','z5','xyz5'],[[r['part'],r['arm']]+asc(r,names,6) for r in roll])
    names='gain_neighbor gain_other gain_z1 gain_z5 gain_z20 gain_xyz5 loss_z5'.split()
    pack('jump',['part','arm','adj','cross','z1','z5','z20','xyz5','lost5'],[[r['part'],r['arm']]+asc(r,names,5) for r in roll])
    print('IDENTITY52',len(proof),len(TAGS)*25*15,sha(out/'verified.json'),flush=True)
@torch.no_grad()
def main():
    gate()
    assert R.verify(A.ROOT/'total')['request']['policy']==A.SPEC
    A.V.start('native')
    for n in ALL:trial(n);gc.collect();torch.cuda.empty_cache()
    combine()
if __name__=='__main__':main()
