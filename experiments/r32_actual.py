"""Physical re-render of previously frozen internal camera actions.
This diagnostics process never changes an action. Independent depth only enters here.
"""
from .r32_policy import *
from .r32_restore import truth_grid
def score32(k,old,new,gt,photo):
    a=depth32(old)*1000.;b=depth32(new)*1000.
    e=torch.where(a>0,abs(a-gt),200.);err=torch.where(b>0,abs(b-gt),200.)
    val=gt>0
    n=lambda s:int((s&val).sum())
    take=lambda s:float(s[val].double().sum())
    extra=(a<=0)&(b>0)
    acc=lambda x:n(extra&(err<=x))
    oldc=abs(old['rgb']-photo).mean(-1);newc=abs(new['rgb']-photo).mean(-1)
    s=take((e.clamp_max(20)-err.clamp_max(20))/20.)
    l=take((e.clamp_max(200)-err.clamp_max(200))/200.)
    u=take(oldc-newc)
    net=n(err<=5)-n(e<=5)
    return dict(m=int(val.sum()),extra=n(extra),new5=acc(5),new20=acc(20),hurt=n((e<=5)&(err>5)),
        bad=n((e<=5)&(err>20)),net5=net,short=s+.5*net,long=l,photo=u,total=s+.5*net+.15*l+.25*u,
        g20=s*20/int(val.sum()),g200=l*200/int(val.sum()))
@torch.no_grad()
def physical32(n,src,tag,lock):
    precise();t=time.monotonic();d=out(n,tag);rows=[];proof={}
    _,record,pred=receipt(n,src);assert pred==lock[str(n)]
    val=record['inputs'];meta=receipt(n,val);assert meta[2]==record['parent']
    panel=record['panels'];source=record['base']
    assert receipt(n,panel)[2]==meta[1]['source']
    for j,v in enumerate(SOURCES):
        w=get(n,source,f'p{v}_std');P=build(w)
        rig=get(n,panel,f'p{v}_rig');h,b=w['z'].shape[-2:]
        cam=calibration(rig['K'][0],rig['E'][0],h,b);old=draw(cam,*P)
        y,sha=truth_grid(n,v,rig['K'][0],rig['E'][0],h,b)
        photo=T(get(n,source,'full_std')['rgb'][j])/255.;proof[str(v)]=sha
        for i in [1,2]:
            key=f'p{v}_{i}';data=get(n,src,key);indices=T(data['idx'],torch.long)
            ex=get(n,val,key);np.testing.assert_array_equal(ex['idx'],data['idx'])
            p=get(n,panel,key);q=get(n,panel,key+'_resize')
            C=layer(p,T(p['copy']),indices);A=layer(p,T(q['z'][-1]),indices)
            for arm in record['arms']:
                take=T(data[arm],torch.bool)
                assert (take<=T(ex['valid'],torch.bool)).all()
                B=swap32(C,A,take)
                trial=draw(cam,*fuse([P,B]))
                score=score32(arm,old,trial,y,photo)
                rows.append(dict(scan=n,key=key,target=v,panel=i,arm=arm,used=len(indices),chosen=int(take.sum()),**score))
            table(d/'actual.csv',rows)
            print('TEST',n,key,len(rows),round(time.monotonic()-t,1),flush=True)
    finish(n,tag,d,{},__file__,inputs=src,lock=lock,truth=proof,count=len(rows),seconds=time.monotonic()-t)
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=DEV,required=True)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();lock=freeze(a.src,DEV)
    for n in a.scan:physical32(n,a.src,a.out,lock)
