"""Synthetic audit of R43D selection, scaling, partition sums and receipts.
No real RGB, depth or held-out measurements are loaded.
"""
import copy,tempfile,itertools,math,json,csv
from pathlib import Path
from unittest.mock import patch
from . import r43_decide as D,r43_collect as C,r43_record as rec
def row(n,k,y=0.,ss=0.,whole=0.,cost=10.,geom=False):
    a=dict(arm=k,scan=n,psnr=20.+y,ssim=.76+ss,whole=21.+whole,fit=float(cost),prep=.2,params=1.e6,
           source=23.,gap=3.-y,static=int(not geom),cd=1.,L200=5.,H20=0.,H5=0.,F1=70.,F5=93.)
    return a
def main():
    z=D.distribution([.1,.1,.1,.1]);assert z['positive']==4 and z['p_two']==.125
    assert D.distribution([0.,0.,0.,0.])['p_two']==1.
    assert D.distribution([-2.,2.,-1.,1.])['p_two']==1.
    A=[row(n,'Parent') for n in D.DEV]
    for i,n in enumerate(D.DEV):
        for a in (*D.PRIMARY,'Ridge2','Ridge3','Historical'):
            for t in D.STEPS:
                reward=.125 if (a,t)==('SH1',96) else .131 if (a,t)==('SH2',96) else 0.
                if (a,t)==('SH3',384):reward=.22 if i==0 else -.12
                # Cannot pass the SSIM or whole-image guards, despite high foreground gain.
                bad=(a,t)==('SH3',24);full=(a,t)==('SH2',24)
                A.append(row(n,f'{a}-{t}',.7 if bad or full else reward,-.003 if bad else 0.,
                             -.001 if full else .2,cost=t*(2 if a in ('SH2','SH3') else 1)))
        for k in ['SH1to3-24','SH3to1-24','SH1to3-384','SH3to1-384','PieceHigh2-96','PieceLow-96']:
            A.append(row(n,k,.04))
        # The fourth position arm has a single unsafe scene and cannot pass.
        for k in ('P180O48','P180O96','P360O48','P360O96'):
            r=row(n,k,.2 if k=='P360O96' else 0.,geom=True)
            if k=='P360O96' and i==1:r['H20']=.0051
            A.append(r)
    v=D.analyze(A)
    p=v['selection'];json.dumps(v,allow_nan=False)
    assert p['appearance']['promote']=='SH1-96' and p['appearance']['cv']['passed']
    assert p['high']['fixed']=='SH2-96'
    assert p['positions']['promote']=='Parent' and p['positions']['folds'][1]['choice']=='P360O96'
    assert len(v['matches'])==6 and p['proposed']['SH1_steps']==192
    assert len(v['cross'])>0 and len(v['geometry'])>0
    A2=copy.deepcopy(A)
    next(r for r in A2 if r['scan']==24 and r['arm']=='SH0-24')['psnr']+=7
    # Inject an extreme outcome in the outer scene. Its own fold cannot change.
    b=D.analyze(A2)['selection']['appearance']
    assert b['folds'][0]==p['appearance']['folds'][0] and b['folds'][1]!=p['appearance']['folds'][1]
    assert not b['cv']['passed']
    # Separate mean, max, loss and newly harmed pixel guards.
    M=D.index(A)
    q=M['P180O96']
    for attr,bad,ok in [('cd',1.051,1.05),('L200',5.0001,5.),('H20',.0051,.005)]:
        q[24][attr]=bad
        assert not D.quality(M,'P180O96',D.DEV,geometry=True)['ok']
        q[24][attr]=ok
        assert D.quality(M,'P180O96',D.DEV,geometry=True)['ok']
    for n in D.DEV:q[n]['cd']=1.021
    assert not D.quality(M,'P180O96',D.DEV,geometry=True)['ok']
    print('SELECTION43',p['high']['fixed'],p['appearance']['promote'],p['positions']['promote'],
        p['proposed']['SH1_steps'],z['p_two'],len(v['paired']),len(v['cross']),len(v['geometry']))
    tables=[]
    for n in D.DEV:
        fake=[];data={}
        for j in C.SIDES:
            data[j]={'fg':dict(pixels=100+j,mse=.5)}
            for label,size in [('a',100),('b',j),('c',0)]:
                fake.append(dict(scan=n,arm='SH1',camera=j,family='depth',label=label,pixels=size,sse=size*.5,
                    parent=size*.6,delta=-size*.1,sat=1 if size else 0,over=0,hurt=0,repair=0))
        with patch.object(rec,'path',return_value=Path('fixture')),patch.object(C,'read_csv',return_value=fake):
            summary=C.bin_summary(n,'SH1','demo',data)
        assert sum(x['supported'] for x in summary)==50
        assert math.isclose(sum(x['delta_weight'] for x in summary),-.1,abs_tol=1.e-10)
        tables+=summary
    rr=C.reduced(tables)
    assert rr[2]['covered']==0 and rr[2]['parent_mse'] is None and rr[2]['diff']==0
    assert math.isclose(rr[0]['area']+rr[1]['area'],1.)
    print('BINS43',len(tables),rr[2]['covered'],rr[0]['diff']+rr[1]['diff'])
if __name__=='__main__':main()
