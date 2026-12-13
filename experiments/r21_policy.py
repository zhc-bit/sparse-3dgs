"""21C2. Select a single width per edge using input-view events and trajectory demand only."""
from .r21_decisions import *
from .r21_events import load_events,GROUPS
from .r21_gpu import Device,projection,test_raster,store_mesh
from .r21_gpucheck import PHASES
from .r18_exact import camera_specs

def minv(seq):return torch.stack(seq).amin(0)
def maxv(seq):return torch.stack(seq).amax(0)
def clean(v):
    v=v.double().clamp(0.,4.)
    return torch.where(v>=.05,v,0.)
def permitted(b,maxval=4.):
    return clean((b.double()-.02).clamp_max(maxval))
def demand(lo,hi,cap):
    target=torch.minimum(cap,clean(hi.double()+.02))
    eligible=clean(torch.where(lo<=target,target,0.))
    return target,eligible
def test():
    b=to(np.array([5.,4.,.05,.0699,.0701,0.,.6]))
    z=permitted(b)
    assert torch.allclose(z,to(np.array([4.,3.98,0.,0.,.0501,0.,.58])))
    lo=to(np.array([5.,1.,0.,.01,.2,.4,.59]));hi=to(np.array([-1.,3.,1.,.01,1.,.8,.9]))
    a,r=demand(lo,hi,z)
    assert torch.allclose(r,to(np.array([0.,3.02,0.,0.,0.,0.,0.])))
    assert a[-1]>.57
def policies(k,tag,Q,p,rows,widths,audit,n):
    protect=GROUPS[:3];b=minv([Q[g][0] for g in protect])
    b20=minv([Q[g][1] for g in protect])
    assert torch.all(b<=b20)
    lim=permitted(b)
    def emit(name,val,area=False):
        key=k[0]+tag+'_'+name;v=clean(val)
        record(n,key,k,v,p,rows,widths)
        if area:
            w=to(p['length']).double()
            u=(w*v).sum()/w.sum()
            record(n,key+'area',k,u.expand_as(w),p,rows,widths)
            assert abs(rows[-1]['area']-rows[-2]['area'])<1.e-5
    emit('veto',4.*(b>4.).double())
    emit('cut',lim,True);emit('one',permitted(b,1.));emit('allow20',permitted(b20))
    for label,groups in [('real',protect),('path',protect+['path']),('all',GROUPS)]:
        lo=minv([Q[g][2] for g in groups]);hi=maxv([Q[g][3] for g in groups])
        a,r=demand(lo,hi,lim)
        assert bool((r<=a).all() and (a<=lim).all())
        emit(label,a);emit(label+'hit',r)
        for s in [-1,0,1,2]:
            m=to(p['source']==s) if s!=-1 else torch.ones_like(lo,dtype=torch.bool)
            length=to(p['length']).double()
            row=dict(scan=n,kind=k,profile=tag,group=label,source=s,n=int(m.sum()))
            for nm,mask in [('conflict',b<=4.),('request',lo<=4.),('remaining',lim>0.),('using',a>0.),('reached',r>0.)]:
                row[nm]=int((mask&m).sum())
            for nm,v in [('prefix_area',lim),('asked_area',a),('reached_area',r)]:row[nm]=float((v*length)[m].sum())
            audit.append(row)
def traces(gpu,n,X,F,p,d):
    specs=camera_specs(n);parent=store_mesh(X,F)
    lib={k:store_mesh(*strips(X,p,k,4.)) for k in KINDS}
    sets={k:{} for k in KINDS};files={}
    for group in ['work','native','shift','multi','path','plus','minus']:
        family='native' if group in ('shift','multi') else group
        shift=PHASES if group=='multi' else ([(.5,.5)] if group=='shift' else [(0.,0.)])
        cams=[(v,c) for g,v,c,z in specs if g==family];assert len(cams)==(3 if group in ['work','native','shift','multi'] else 10)
        h,w=(1200,1600) if family=='native' else (512,684)
        summary={}
        for _,cam in cams:
            m=projection(parent,cam);ext={k:projection(L,cam) for k,L in lib.items()}
            for u,v in shift:
                sh=(h-int(v>0),w-int(u>0));P,_=gpu.run(m,sh,(u,v))
                for k,M in ext.items():
                    _,q=gpu.run(M,sh,(u,v),P)
                    if k not in summary:summary[k]=q
                    else:
                        summary[k][:5]=torch.minimum(summary[k][:5],q[:5])
                        summary[k][5]=torch.maximum(summary[k][5],q[5])
        for k,q in summary.items():
            valid=q[1]<=4.
            sets[k][group]=[q[2],q[3],q[1],torch.where(valid,q[5],-1.)]
            f=k+'_'+group+'.npz'
            io.npz_atomic(d/f,first=q[:5].cpu().numpy(),last_empty=sets[k][group][3].cpu().numpy())
            files[f]=io.sha(d/f)
        io.put(d/'progress.json',files)
        print('GROUP',n,group,flush=True)
    io.put(d/'raster.json',dict(files=files,kernel=io.sha(Path(__file__).with_name('r21_gpu.py')),ptx=gpu.key,
        pose=io.sha(folder('R17')/'17B1'/d.name/'sealed.json'),phases=PHASES))
    return sets
@torch.no_grad()
def run(n,out,mode):
    torch.set_num_threads(2);test()
    d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True);t=time.monotonic()
    if (d/'sealed.json').exists():raise FileExistsError(d)
    (X,F),p,tag,h=load21(n);rows=[];widths={};audit=[]
    if mode=='reference':
        get,a,info=load_events(n);assert a['source']==h
        for k in KINDS:
            Q={}
            for g in GROUPS:
                v=get(k,g);Q[g]=[v['first'][3],v['first'][4],v['first'][1],v['last'][1]]
            policies(k,'r',Q,p,rows,widths,audit,n)
    else:
        gpu=Device(d);assert test_raster(gpu)
        sets=traces(gpu,n,X,F,p,d)
        for k,Q in sets.items():
            policies(k,'g',Q,p,rows,widths,audit,n)
            assert all(bool((Q['multi'][j]<=Q['native'][j]).all()) for j in range(3))
            policies(k,'m',dict(Q,native=Q['multi']),p,rows,widths,audit,n)
        info=io.sha(d/'raster.json')
    table(d/'reach.csv',audit)
    io.put(d/'input.json',dict(events=info,mode=mode,stats=io.sha(d/'reach.csv'),pool=h))
    seal_widths(n,d,io.sha(d/'input.json'),h,rows,widths,t,Path(__file__))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a.add_argument('--out',default='21C2');a.add_argument('--mode',choices=['reference','raster'],default='reference')
    v=a.parse_args()
    for n in v.scan:run(n,v.out,v.mode)
