"""R35B. Refit the same two angular opacity coefficients and radiance at every action.
All branches start with fresh coefficients. No images except the three sources enter.
"""
from .r35_pair import ARMS35
from .r35_state import *
from . import r34_risk as risk

@torch.no_grad()
def fit35(n,tag,src,keys,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved35(n,tag,lock,keys):return
    info=receipt35(n,src)[1]
    assert info['type']=='actions' and info['arms']==ARMS35
    alt=info['alternative'];flags=get35(n,src,'masks')
    d=out35(n,tag);files={};states={}
    w,y,gt,A,B,_,counts=endpoints(n,alt)
    assert [digest(x[:3]) for x in (A,B)]==[info['first'],info['second']]
    views,hs=capture(n,w);assert hs==past.receipt(n,parents34(DEV)[0])[1]['pixels']
    c0=T(w['rgb']).reshape(-1,3)/255.
    prior=c0.new_full((len(c0),1),.86)
    x0=torch.stack([c0.new_full((len(c0),),p0) for p0 in (.24,.86)])
    e=Device(d,PROGRAM_W,('collect','pick','lines','solve','direct34'))
    tests=verify34(e);print('TEST',n,tests,flush=True)
    rows=[];checks=[];paint=[];sources=[];trace=[];probes=[]
    for key in keys:
        t=time.monotonic();path=d/(key+'-stage.json')
        flag=T(flags[key],torch.bool)
        H=(*hybrid35(A[:3],B[:3],flag),c0,prior)
        identity=dict(lock=lock,keys=keys,code=io.sha(Path(__file__)),pixels=hs,geometry=digest(H[:3]),
           old=io.sha(Path(risk.__file__)),src=src,action=digest([flag]))
        if not path.exists():
            F0=reference_cam(w,H);bank=collect34w(e,n,w,H,y,gt)
            mix_mats(w,H,F0,bank)
            torch.cuda.synchronize();setup=time.monotonic()-t;t=time.monotonic()
        if path.exists():
            q=io.read(path);assert q['identity']==identity
            io.verified(d/(key+'.npz'),q['state']['sha']);files[key+'.npz']=q['state']['sha']
        else:
            tr=[];pa=[];ch=[];so=[];ex=[]
            coef,r=fit_w(n,e,bank,x0,'Risk4',tr)
            for item in tr:item['arm']=key
            torch.cuda.synchronize();t1=time.monotonic()
            M=make(H,F0,coef,c0)
            scores=quality_w(e,bank,coef)
            for q0 in bank:ch.append(check_predictions(e,q0,w,query(q0['cam'],M),key,n))
            assert sum(int(z['invalid'])+int(z['error']) for z in ch)==0
            tk=time.monotonic()
            c,b,o,at=radiance(n,key,prepare_light(views,M,'both'),c0,24,.035,True,pa)
            rgb=light(M,c,b,o)
            torch.cuda.synchronize();t2=time.monotonic()
            so+=replay_cam(w,rgb,idmap(y),n,key)[0]
            rec=verify_export(n,key,d,files,rgb,w,ex)
            rate=dict(scan=n,arm=key,field=alt,changed=int(flag.sum()),setup=setup,geom=digest(H[:3]),optical=t1-t,emit=t2-tk,chosen=at,
                psnr=float(np.mean([zz['psnr'] for zz in so])),low=float(coef[0].mean()),high=float(coef[1].mean()),
                **r,**scores,**{j:sum(t0[j] for t0 in ch) for j in
                 ('on','possible','cert','strong','actual','before','new','harm','error','invalid','hit','lost')})
            q=dict(identity=identity,rate=rate,state=rec,trace=tr,paint=pa,checks=ch,source=so,export=ex)
            io.put(path,q)
        files[path.name]=io.sha(path);states[key]=q['state'];rows.append(q['rate'])
        checks+=q['checks'];sources+=q['source'];paint+=q['paint'];trace+=q['trace'];probes+=q['export']
        emit34(d,rows,checks,trace,paint,sources,probes)
        print('REFIT35',n,key,q['rate']['actual'],q['rate']['cert'],round(q['rate']['loss'],6),
               round(time.monotonic()-t,1),round(time.monotonic()-tic,1),flush=True)
        if 'bank' in locals():del bank
    finish35(n,tag,d,files,__file__,tic,type='packed',lock=lock,arms=keys,states=states,
       tests=tests,codec=io.sha(Path(pts.__file__)),violations=sum(v['error']+v['invalid'] for v in rows),
       geometry=alt,pixels=hs,counts=counts,source=src,scalar=io.sha(Path(ref.__file__)),
       order=io.sha(Path(constraints.__file__)),risk=io.sha(Path(risk.__file__)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,choices=DEV,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS35,default=ARMS35)
    p.add_argument('--out',required=True);p.add_argument('--source',required=True)
    a=p.parse_args();assert len(a.arms)==len(set(a.arms))
    lock=freeze35([a.source],DEV)
    for n in a.scan:fit35(n,a.out,a.source,a.arms,lock)
