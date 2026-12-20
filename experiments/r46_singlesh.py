"""46H. Native K with a single SH3 fit. This module has no held-camera input."""
from . import r43_color as A,r39_field as F
from .r43_color import T,arr,torch,np,rec,sh,opt,light,Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from .r42_clock import k
def identity():
    return dict(sh_degree=3,traj=24,reg=.035,sources=[22,25,28],native=[1600,1200],
       solver=rec.sha(Path(__file__)),fit=rec.sha(Path(opt.__file__)),equations=rec.sha(Path(A.la.__file__)),
       branch='K',input='Native',extension=False)
def appearance(views,M,c0,callback):
    # The same six image operators used by R43C, constructed before serializing anything.
    S=light.prepare_light(views,M,'both');callback('appearance_input')
    assert [tuple(a['y'].shape) for a in S[0]]==[(1200,1600,3)]*3+[(504,672,3)]*3
    saved={}
    def output(step,photo,chosen,row,pairs,design):
        assert not saved and step==24 and sh.degree(photo)==3 and row['recovery_error']<.0005
        saved.update(photo)
    hist,obs,diag=opt.run('SH3',S,c0,A.op,output,light.prepare_preconditioner,steps=(24,),reg=.035)
    assert len(saved)==3 and hist[-1]['step']==24 and diag['degree']==3
    callback('colour')
    return saved,hist,obs,diag
def export(d,M,photo,w):
    X,Q,U=M['base'][:3]
    obj=dict(xyz=X,quat=Q,scale=U,reference=M['reference'],axis=M['a'].T.contiguous(),**photo)
    p=d/'field.npz'
    with rec.produce(p) as file:meta=sh.encode(file,obj)
    assert meta['count']==1016064 and meta['degree']==3 and not meta['separate']
    new=sh.read(p);assert set(new)==set(obj)
    assert all(np.array_equal(sh.numpy(x),new[k]) for k,x in obj.items())
    reload=sh.tensors(new);check=[]
    for j,(K,E) in enumerate(zip(w['K'],w['E'])):
        left=sh.rays(obj,K,E,504,672);right=sh.rays(reload,K,E,504,672)
        assert all(torch.equal(x,right[k]) and torch.isfinite(x).all() for k,x in left.items())
        check.append(dict(camera=j,rgb=A.hash_tensor(left['rgb']),z=A.hash_tensor(left['z']),alpha=A.hash_tensor(left['alpha'])))
    state=dict(count=len(X),nbytes=p.stat().st_size,raw=sum(x.nbytes for x in new.values()),
           geometry=meta['geometry'],degree=3,sha=rec.sha(p))
    return state,check
def solve(n,key,w,data,e,views,d,files,callback):
    # Same K39 geometry and risk minimisation up to obtaining the extinction;
    # retain the original reprojection checks and pass the result directly to SH3.
    assert n==0 and key=='field' and not files and len(views['full'])==3 and len(views['std'])==3
    trace=[];checks=[]
    z=T(data['z']);y=T(data['target']);gt=T(data['mask'],torch.bool)
    H=F.build(w,z);F0=F.reference_cam(w,H);c0=T(w['rgb']).reshape(-1,3)/255.;assert torch.equal(c0,H[3])
    bank=F.collect34w(e,n,w,H,y,gt);F.mix_mats(w,H,F0,bank)
    x0=torch.stack([H[0].new_full((len(H[0]),),p0) for p0 in (.24,.86)])
    callback('graph')
    coef,r=F.fit_w(n,e,bank,x0,'Risk4',trace)
    callback('extinction')
    for v in trace:v.update(arm=key,loss_type='Risk4')
    M=F.make(H,F0,coef,c0);scores=F.quality_w(e,bank,coef)
    for item in bank:checks.append(F.check_predictions(e,item,w,F.query(item['cam'],M),key,n))
    assert sum(int(x['invalid'])+int(x['error']) for x in checks)==0
    del item,bank
    callback('geometry_checks')
    photo,hist,obs,diag=appearance(views,M,c0,callback)
    state,replay=export(d,M,photo,w);files['field.npz']=state['sha']
    callback('field_verify')
    rec.table(d/'solver_diagnostic.csv',[diag])
    rec.put(d/'profile.json',identity())
    return dict(rate=dict(arm=key,degree=3,steps=24,objective='Risk4',geom=F.digest(H[:3]),
             meanlow=float(coef[0].mean()),meanhigh=float(coef[1].mean()),**r,**scores),
          state=state,trace=trace,paint=hist,checks=checks,source=obs,export=replay)
def trajectory(callback):
    def build(n,key,w,data,e,views,d,files):
        return solve(n,key,w,data,e,views,d,files,callback)
    return patch.object(k,'solve39',build)
def points():
    # k.export performs exactly the same uniform mesh extraction using the
    # independently decoded median depth from SH3.
    return patch.object(k,'points',NS(read=sh.read,cuda=sh.tensors,rays=sh.rays))
