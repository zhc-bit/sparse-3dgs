"""44G12-M Re-render locked, symmetric full-frame interventions, verify, then decode held images."""
from . import r44_mipcommon as D, r44_mipbandread as W, r44_mipholeread as U
from .r44_mipcommon import P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,METHODS
import statistics as st
BONSAI={"3":"f5c944ee8dbd97e0f6864e8b0d3640cc4368b3e0c4dd6c5655dddb12d892a0c6","5":"b3b698881490f5a7d07f0929401cd761319163da5f08847088d467d5c1011ba8"}
KBASE={"bonsai5":"98f1da94536f85f668d82c75206008158a1da02dc21c7a12f6deaefa1c533c53","garden5":"ded49e6ffc2c940408d3ec0036adace4d239c2b630197ed15a583f26fe6a330a","bonsai3":"59abbe5aae216d588568b42444542e2c817919ec9060a7e508a95e7ab2747f1c","garden3":"5ff29888e6a26558eac328de94fdca5941ad5868932f110f421c75daec9cad83"}
def evidence(sc,tag,h):
    d=P.root(sc,tag);rec.match(d/'verified.json',h);doc=rec.verify(d)
    q=doc['request'];assert q==D.proof(sc,q['m0'],tag)
    rows=H.U.table(d/'sealed.csv');assert len(rows)==10
    m0={}
    if sc=='bonsai':
        z=B.folder(sc,'full1');rec.match(z/'verified.json',BONSAI[str(N)])
        assert rec.verify(z)['request']['match']==q['m0']
        m0={int(r['index']):r for r in H.U.table(z/'per-view.csv') if r['method']=='M0'}
        assert len(m0)==10
    a=B.folder(sc,'band2');rec.match(a/'verified.json',KBASE[sc+str(N)])
    assert rec.verify(a)['request']['lock']==q['parent']
    ref={(int(r['index']),r['method']):float(r['psnr']) for r in H.U.table(a/'views.csv') if r['region']=='Full'}
    state=D.load(sc,q['m0']);src=P.dest(sc)/'test';test=rec.verify(src)['request']
    assert test['lock']==state[3]['lock']
    return state,rows,m0,ref,doc,src
def evaluate(sc,cam,j,now,obs,base,ref,pred,im,d):
    assert {k:str(v) for k,v in now.items()}==obs
    expected=torch.as_tensor(im,device='cuda').double()/255.
    target=expected.amax(-1)>10./255.;m,k=(torch.as_tensor(pred[t][1],device='cuda') for t in ('M0','K'))
    common=dict(Full=torch.ones_like(m),BothZero=m&k,Mzero=m&~k,Kzero=~m&k,BothHit=~m&~k)
    rows=[];files=[]
    for key,(arms,empty,cond,op) in pred.items():
        zero=torch.as_tensor(empty,device='cuda');low=torch.as_tensor(cond,device='cuda')
        raw=torch.as_tensor(arms['Raw'],device='cuda').double()
        root=(raw-expected).square().mean(-1)
        dark=raw.amax(-1)<=1./255.
        masks=dict(**common,Zero=zero,Dim=low,BrightMiss=dark&target,NoHit=zero|low)
        roi=torch.stack([t.flatten().double() for t in masks.values()])
        counts=roi.sum(1).cpu().tolist();assert sum(counts[1:5])==counts[0] and counts[5]+counts[6]==counts[-1]
        if key=='M0' and base:
            r=base[j]
            assert r['idx']==str(cam['idx']) and r['name']==cam['name'] and r['ref_sha']==B.sha(im)
            assert r['alpha_sha']==now['M0alpha'] and r['image_sha']==now['M0Raw']
        for name,a in arms.items():
            assert a.shape==im.shape
            z=torch.as_tensor(a,device='cuda').double()
            err=W.metric(z-expected);bright=z.amax(-1)>1./255.;better=(err[0]-root)< -1.e-14;worse=(err[0]-root)>1.e-14
            goal=dark&target
            extra=torch.stack([goal,goal&bright&better,goal&bright&worse,goal&~bright,worse,~target&worse,better])
            sumtable=(roi@torch.cat([err,extra.double()]).flatten(1).T).cpu().tolist()
            assert torch.equal(raw[(~low)&(~zero)],z[(~low)&(~zero)])
            ps=H.psnr(a,im);assert abs(U.stat(sumtable[0][0]/counts[0])-ps)<1.e-8
            if name=='Raw' and key=='M0' and base:assert abs(float(base[j]['psnr'])-ps)<1.e-8
            if key=='K' and now['sameCond'] and name in ('Cond','Both','Mean'):
                if name!='Both' or now['sameFill']:
                    assert abs(ref[j,'Low' if name=='Both' else name]-ps)<1.e-8
            if name in ('Raw','Both','Cond'):
                path=d/'frames'/f'v{j:02d}-{key}-{name}.png';U.write(path,a);files.append(path)
            if name=='Raw':rawscore=ps
            for region,count,v in zip(masks,counts,sumtable):
                rgb,high,grad,num,ok,bad,remain,worse0,off,better0=v
                rows.append(dict(index=j,idx=cam['idx'],part=cam['part'],model=key,method=name,region=region,
                   N=int(count),rgb=rgb,high=high,grad=grad,target=int(num),fixed=int(ok),wrong=int(bad),
                   still=int(remain),worse=int(worse0),off=int(off),better=int(better0),psnr=ps,delta=ps-rawscore))
    return rows,files
def summary(rows):
    data=[]
    for part in ('all','near','wide'):
        for model,k,region in dict.fromkeys((x['model'],x['method'],x['region']) for x in rows):
            a=[x for x in rows if x['method']==k and x['model']==model and x['region']==region and part in ('all',x['part'])]
            assert len(a)==(10 if part=='all' else 5)
            s={k0:sum(v[k0] for v in a) for k0 in 'N rgb high grad target fixed wrong still worse off better'.split()}
            data.append(dict(model=model,method=k,region=region,part=part,psnr=st.mean(x['psnr'] for x in a),
                        delta=st.mean(x['delta'] for x in a),win=sum(x['delta']>1.e-10 for x in a),**s))
    return data
@torch.no_grad()
def main(sc,h,t,out):
    T.setup();state,cert,base,ref,doc,src=evidence(sc,t,h);dest=B.folder(sc,out)
    req=dict(scene=sc,inputs=N,lock=h,ref=KBASE[sc+str(N)],origin=BONSAI[str(N)] if base else '',
        test=rec.sha(src/'verified.json'),out=out,code={Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,D.__file__,W.__file__,U.__file__)})
    if not (dest/'verified.json').exists():
        rec.put(dest/'request.json',req);files=[dest/'request.json'];rows=[];st0=time.monotonic();torch.cuda.reset_peak_memory_stats()
        for j,((cam,hw),r) in enumerate(zip(state[4],cert)):
            now,frames=D.draw(state,j);assert {k:str(v) for k,v in now.items()}==r
            im=B.imgread(src/cam['name']);assert im.shape[:2]==tuple(hw)
            y,s=evaluate(sc,cam,j,now,r,base,ref,frames,im,dest);rows+=y;files+=s
            print('COMMON_TEST',sc,N,j,*[round(k['psnr'],5) for k in y if k['region']=='Full'],flush=True)
            del im,frames;gc.collect()
        for label,tbl in [('views',rows),('report',summary(rows))]:
            f=dest/(label+'.csv');rec.table(f,tbl);files.append(f)
        rec.seal(dest,req,files,seconds=time.monotonic()-st0,peak=torch.cuda.max_memory_allocated(),
                fitPeak=doc['peak'],fitSeconds=doc['seconds'])
    rec.verify(dest,req);print('COMMON_SCORE',sc,N,rec.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',choices=SCENES);p.add_argument('lock')
    p.add_argument('--tag',default='common1');p.add_argument('--out',default='common1')
    a=p.parse_args();assert __debug__;main(a.scene,a.lock,a.tag,a.out)
