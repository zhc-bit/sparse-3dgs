"""R39D. Fit complete, portable Gaussian fields without evaluation geometry or baseline data."""
from .r34_risk import *
from .r39_state import args39,receipt39,freeze39,get39,saved39,out39,finish39,sealed39
from .r39_measure import load39photos
def capture39(n,w,src):
    K,E,img,hs=load39photos(n,src)
    rgb=T(np.stack(img))/255.
    np.testing.assert_array_equal(w['E'],E)
    full=[(calibration(k,e,*rgb.shape[1:3]),im) for k,e,im in zip(arr(T(K)),E,rgb)]
    return dict(full=full,std=cameras(w))
def solve39(n,key,w,data,e,views,d,files,loss='Risk4'):
    tr=[];pa=[];ch=[];so=[];ex=[]
    z=T(data['z']);y=T(data['target']);gt=T(data['mask'],torch.bool)
    torch.cuda.synchronize();t=time.monotonic()
    H=build(w,z);F0=reference_cam(w,H);c0=T(w['rgb']).reshape(-1,3)/255.;assert torch.equal(c0,H[3])
    bank=collect34w(e,n,w,H,y,gt);mix_mats(w,H,F0,bank)
    x0=torch.stack([H[0].new_full((len(H[0]),),p0) for p0 in (.24,.86)])
    torch.cuda.synchronize();ta=time.monotonic()
    coef,r=fit_w(n,e,bank,x0,loss,tr);torch.cuda.synchronize();t1=time.monotonic()
    for v in tr:v.update(arm=key,loss_type=loss)
    M=make(H,F0,coef,c0);scores=quality_w(e,bank,coef)
    for q0 in bank:ch.append(check_predictions(e,q0,w,query(q0['cam'],M),key,n))
    assert sum(int(t0['invalid'])+int(t0['error']) for t0 in ch)==0
    del bank,q0
    torch.cuda.synchronize();tk=time.monotonic()
    c,b,o,at=radiance(n,key,prepare_light(views,M,'both'),c0,24,.035,True,pa)
    rgb=light(M,c,b,o);torch.cuda.synchronize();t2=time.monotonic()
    so+=replay_cam(w,rgb,idmap(z),n,key)[0]
    rec=verify_export(n,key,d,files,rgb,w,ex)
    rate=dict(scan=n,arm=key,objective=loss,geom=digest(H[:3]),graph=ta-t,optical=t1-ta,checks=tk-t1,emit=t2-tk,chosen=at,
            save=time.monotonic()-t2,psnr=float(np.mean([zz['psnr'] for zz in so])),low=float(coef[0].mean()),high=float(coef[1].mean()),
            **r,**scores,**{j:sum(t0[j] for t0 in ch) for j in
                 ('on','possible','cert','strong','actual','before','new','harm','error','invalid','hit','lost')})
    return dict(rate=rate,state=rec,trace=tr,paint=pa,checks=ch,source=so,export=ex)
@torch.no_grad()
def run39d(n,tag,src,parent,keys,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved39(n,tag,lock,keys):return
    d=out39(n,tag);files={};states={}
    w=get39(n,src,'evidence');views=capture39(n,w,src)
    e=Device(d,PROGRAM_W,('collect','pick','lines','solve','direct34'))
    tests=verify34(e);print('TEST',n,tests,flush=True)
    identity=dict(lock=lock,keys=keys,code=io.sha(Path(__file__)),solver='Risk4')
    rows=[];checks=[];paint=[];sources=[];trace=[];probes=[]
    for key in keys:
        t=time.monotonic();path=d/(key+'-stage.json')
        if path.exists():
            q=io.read(path);assert q['identity']==identity
            io.verified(d/(key+'.npz'),q['state']['sha']);files[key+'.npz']=q['state']['sha']
        else:
            q=solve39(n,key,w,get39(n,parent,key),e,views,d,files)
            q.update(identity=identity);io.put(path,q)
        files[path.name]=io.sha(path);states[key]=q['state'];rows.append(q['rate'])
        checks+=q['checks'];sources+=q['source'];paint+=q['paint'];trace+=q['trace'];probes+=q['export']
        emit34(d,rows,checks,trace,paint,sources,probes)
        print('FIT39',n,key,q['rate']['actual'],q['rate']['cert'],round(q['rate']['loss'],6),
               round(time.monotonic()-t,1),round(time.monotonic()-tic,1),flush=True)
    finish39(n,tag,d,files,__file__,tic,arms=keys,lock=lock,src=src,parent=parent,states=states,
        tests=tests,type='packed',loss='Risk4',video=0)
if __name__=='__main__':
    a,ns=args39(['parent','keys']);torch.set_num_threads(2)
    r=receipt39(ns[0],a.parent)[1];src=r['src']
    keys=r['arms'] if a.keys=='all' else a.keys.split(',')
    assert set(keys)<=set(r['arms']) and len(keys)==len(set(keys))
    lock=freeze39([src,a.parent],ns)
    for n in a.scan:run39d(n,a.out,src,a.parent,keys,lock)
