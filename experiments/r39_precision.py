"""Post-hoc precision diagnosis on previously seen scenes. No state from this job is used for prediction."""
from .r39_input import *
from .r32_sources import _read
from .r34_photo import original34,source as historic,get as earlier,receipt as older
import hashlib
def ph(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def compare39(a,b,name):
    v=abs(a.astype('f8')-b.astype('f8'))*1000
    return {name+'_'+k:x for k,x in zip(('mean','median','p95','peak','different'),
        [float(v.mean()),float(np.median(v)),float(np.quantile(v,.95)),float(v.max()),int((v!=0.).sum())])}
def put39(n,r):
    return dict(torch=str(torch.__version__),cuda=str(torch.version.cuda),cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0),tf32=bool(torch.backends.cudnn.allow_tf32),
        matmul=bool(torch.backends.cuda.matmul.allow_tf32),benchmark=bool(torch.backends.cudnn.benchmark),
        deterministic=bool(torch.backends.cudnn.deterministic),seed=int(torch.initial_seed()),after=r)
@torch.no_grad()
def probe39(n,model,api,src,shared,has_raft,pool,rows,d):
    s=historic(n,'34E')[0];prev=earlier(n,s,'full_std')
    w=get39(n,src,'evidence');x=get39(n,shared,'evidence')
    raw3=raw(n,SOURCES)
    act=prepare39(raw3,'matched');equal=prepare39(raw3,'shared')
    (K,E,P,h),size,ref=original34(n,True)
    truth=(K,E,P,h);arrays=(K,E,equal[2],h)
    assert np.array_equal(E,equal[1]) and list(size)==[1164,1552]
    assert all(np.array_equal(_read(scoped(Path(p)),3),a) for p,a in zip(P,equal[2]))
    start=put39(n,has_raft)
    def run(name,trip,flag=None):
        if flag is not None:torch.backends.cudnn.allow_tf32=bool(flag)
        torch.manual_seed(601);np.random.seed(601)
        a,time0=apply(model,api,trip,672,source_hw=size)
        seq=len(rows);code=ph(a['z'])
        key=('post_' if has_raft else 'pre_')+name
        if seq==0:pool['first']=a['z']
        if name=='array0':pool['array0']=a['z']
        if name=='array1':pool['array1']=a['z']
        last=pool.get('last',a['z']);pool['last']=a['z']
        marks={'hist':prev['z'],'match':w['z'],'shared':x['z'],'first':pool['first'],'last':last,
            'off':pool.get('array0',a['z']),'on':pool.get('array1',a['z'])}
        values={}
        for tag,v in marks.items():values.update(compare39(a['z'],v,tag))
        assert np.array_equal(a['rgb'],prev['rgb'])
        rows.append(dict(scan=n,arm=key,order=seq,depth_hash=code,
            dK=float(abs(a['K']-prev['K']).max()),dE=float(abs(a['E']-prev['E']).max()),
            **put39(n,has_raft),**time0,**values))
        table(d/'precision.csv',rows)
        print('PRECISE39',n,key,round(values['hist_mean'],7),round(values['shared_mean'],7),code[:8],flush=True)
    if not has_raft:
        run('default',truth)
        run('array0',arrays,False);run('array0again',arrays)
        run('file0',truth);run('shared0',equal);run('matched0',act)
        run('array1',arrays,True);run('file1',truth)
        run('shared1',equal);run('matched1',act)
        for omit in range(3):
            ids=[j for j in range(3) if j!=omit]
            for ii in [ids,ids[::-1]]:
                apply(model,api,(K[ii],E[ii],[P[j] for j in ii],h),672,source_hw=size)
        run('history',truth);run('historyAgain',truth)
        torch.backends.cudnn.allow_tf32=start['tf32']
    else:
        run('sharedDefault',equal);run('matchedDefault',act)
        run('array0repeat',arrays,False);run('array1repeat',arrays,True)
        run('array1again',arrays);run('array0again',arrays,False)
        torch.backends.cudnn.allow_tf32=start['tf32']
    return start
def main():
    a,ns=args39(['src','shared']);torch.set_num_threads(2);cv2.setNumThreads(1)
    lock=freeze39([a.src,a.shared],ns);model,api,_=setup()
    todo=[];torch.cuda.reset_peak_memory_stats()
    for n in a.scan:
        if saved39(n,a.out,lock,['diagnosis']):continue
        d=out39(n,a.out);pool={};rows=[];t=time.monotonic()
        begin=probe39(n,model,api,a.src,a.shared,False,pool,rows,d)
        todo.append((n,d,begin,pool,rows,time.monotonic()-t))
    if not todo:return
    net=getnet()
    for n,d,begin,pool,rows,dur in todo:
        st=time.monotonic();end=probe39(n,model,api,a.src,a.shared,True,pool,rows,d)
        assert len(rows)==18
        s=historic(n,'34E')[0]
        finish39(n,a.out,d,{},__file__,st-dur,arms=['diagnosis'],lock=lock,src=a.src,shared=a.shared,
            historical=older(n,s)[2],before=begin,after=end,comparisons=len(rows),type='diagnosis')
if __name__=='__main__':main()
