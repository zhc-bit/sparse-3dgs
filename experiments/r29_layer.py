"""29E1. Render full scenes from a physical query field. Roll back contributing surfels
using a pre-color visibility derivative. No use of measured reference depths or held-out views.
"""
from .r29_field import *
from .r29_control import sets
from .r28_evaluate import scene28
from .r22_binding import reconstruct
from .r22_surfel import form
from .r25_options import crop
from .r7_mesh import grid_mesh,write_mesh
from .r28_fit import geom28
from .r20_close import rows as readCSV
from .heldout_mesh_first_hit import HELD

BASES=('simple','prioronly','rawpair')
ARMS=('hold','joint','cover','short','depth','direct2','stable1','stable2','stable3','stable4',
      'inside','outside','away','wrongcolor','clear')
def original(n):
    d,q,h=b28(n,'28C7')
    w=scene28(n,'28C7');G={}
    for k in BASES:
        desc=q['states']['full_'+k]
        G[k]=reconstruct(w,desc,d,{})
        assert digest(G[k])==desc['state']
    return w,G,h

def domain(n):
    assert not set(TARGETS)&set(HELD)
    src='29C1b'
    d={}
    for v in TARGETS:
        with np.load(verified29(n,src,f'view{v}.npz')) as z:
            d[v]={k:T(z[k]) for k in z if k not in ('K','E')}
            d[v].update(K=z['K'],E=z['E'])
        d[v]['roi']=torch.zeros((256,256),device='cuda',dtype=torch.bool)
    # The existing nomination footprint is predicted from the frozen visual hypotheses only.
    w,z0,G,Q=seed_scene(n)
    for j,B,X,r in tasks_d(n):
        for v in TARGETS:
            u=d[v];cam=calibration(u['K'],u['E'],256,256)
            u['roi']|=delta(render0(cam,G),render0(cam,fuse([G,B])))[0]
    R,V,J=sets(n)
    choices={r['rule']:[int(r['a']),int(r['b'])] for r in J}
    needed=set(tuple(x) for x in choices.values())
    for a,b in needed:
        for x,y in ((a,b),(b,a)):
            name=f'to{y}'
            if name in d[x]:continue
            u=d[x]
            with np.load(verified29(n,src,f'pair{x}_{y}.npz')) as z:
                depth=T(z['stable'])
            u[name]=depth
            u[name+'_hidden']=feasibility(w,z0,u['K'],u['E'],depth)['hidden']
    return d,choices

def proposed(d,choices,arm):
    seq=[];meta=[];Z=[];label=[]
    for i,v in enumerate(TARGETS):
        u=d[v];z=u['stable']
        if arm in choices:
            a,b=choices[arm]
            if v not in (a,b):mask=z<0.
            else:
                name='to'+str(b if v==a else a)
                z=u[name];mask=u[name+'_hidden']&(z>0)
        elif arm=='hold':mask=z<0.
        else:
            method='direct' if arm=='direct2' else 'stable'
            m=int(arm[-1]) if arm[-1].isnumeric() else 2
            z=u[method];mask=(z>0)&(u[method+'_count']>=m)
            if arm=='clear':
                mask&=~u[method+'_free'].bool()
                mask&=(u['before']<=0)|((z-u['before']).abs()>5.)
            else:mask&=u[method+'_hidden'].bool()
            if arm=='inside':mask&=u['roi']
            if arm=='outside':mask&=~u['roi']
        z=torch.where(mask,z+(30. if arm=='away' else 0.),0.)*.001
        Z.append(z)
        if not mask.any():continue
        shade=u['photo']/255.
        if arm=='wrongcolor':shade=shade.roll((43,71),(0,1))
        B,ok=form(z,u['K'],u['E'],shade)
        assert torch.equal(mask,ok)
        seq.append(B);label.append(torch.where(mask.ravel())[0]+i*256*256)
    allz=torch.stack(Z)
    if not seq:return None,allz,torch.empty(0,device='cuda',dtype=torch.long)
    return fuse(seq),allz,torch.cat(label)

def detect(parent,trial):
    a,b=parent,trial;ok=(a['alpha']>=.5)&(a['depth']>.01)
    live=(b['alpha']>=.5)&(b['depth']>.01)
    dz=(a['depth']-b['depth']).abs()*1000.
    dc=(a['rgb']-b['rgb']).abs().amax(-1)*255.
    da=(a['alpha']-b['alpha']).abs()
    fail=(ok!=live)|(ok&live&(dz>.2))|(dc>2.)|(ok&(da>.05))
    return fail,dict(nbad=int(fail.sum()),boundary=int((ok!=live).sum()),m02=int((ok&live&(dz>.2)).sum()),
        m5=int((ok&live&(dz>5.)).sum()),rgb2=int((dc>2.).sum()),alpha05=int((ok&(da>.05)).sum()),
        dmax=float((dz*ok*live).max()),rgbmax=float(dc.max()),alpha_max=float((da*ok).max()))
def adjoint(camera,parent,B,failed):
    with torch.enable_grad():
        pigment=B[3].detach().clone().requires_grad_(True)
        trial=fuse([parent,(*B[:3],pigment,B[4])])
        y=render0(camera,trial)['rgb']
        val=torch.autograd.grad(y,pigment,failed.float()[...,None].expand_as(y).contiguous())[0]
        assert torch.isfinite(val).all()
        return val.abs().amax(-1)>1.e-9
def protect(parent,src,B,meta):
    n=0 if B is None else len(B[0])
    keep=torch.arange(n,device='cuda');history=[]
    for k in range(5):
        part=crop(B,keep) if len(keep) else None
        G=fuse([parent,part]) if part is not None else parent
        rem=torch.zeros_like(keep,dtype=torch.bool);ok=True
        for v,cam,before in src:
            after=render0(cam,G)
            mask,record=detect(before,after)
            ok&=not mask.any().item()
            if mask.any() and k<4 and part is not None:
                rem|=adjoint(cam,parent,part,mask)
            history.append(dict(**meta,iteration=k,cam=int(v),remaining=len(keep),**record))
        if ok:break
        if not rem.any() or k==4:
            keep=keep[:0];G=parent;break
        keep=keep[~rem]
    assert digest(crop(G,slice(0,len(parent[0]))))==digest(parent)
    return G,keep,history,int(ok)
def chart29(d,tag,G,extra,orig,obs):
    blocks=[grid_mesh(dict(K=K,w2c=E),Z) for K,E,Z in zip(orig['K'],orig['E'],orig['Z'][G])]
    t0=sum(len(f) for x,f in blocks)
    for v,z in zip(TARGETS,extra):
        cam=obs[v]
        if np.count_nonzero(z)>2:blocks.append(grid_mesh(dict(K=cam['K'],w2c=cam['E']),z))
    mesh=write_mesh(d/(tag+'.ply'),blocks)
    return mesh,mesh['faces']-t0

@torch.no_grad()
def prepare29(n,out):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out29(n,out);w,G,par=original(n);D,J=domain(n);files={};states={};A=[];H=[];hist={}
    sources={k:frame_sources(w,g) for k,g in G.items()}
    for arm in ARMS:
        B,z,index=proposed(D,J,arm)
        for parent,base in G.items():
            tag=parent+'_'+arm;meta=dict(scan=n,parent=parent,arm=arm,tag=tag)
            trial,keep,U,ok=protect(base,sources[parent],B,meta)
            H.extend(U)
            selected=index[keep];entry=digest(trial);alias=hist.setdefault((parent,entry),tag)
            if alias==tag:
                extra=torch.zeros_like(z).ravel()
                extra[selected]=z.ravel()[selected]
                extra=extra.view_as(z).cpu().numpy()
                shift=len(base[0])
                tail=crop(trial,slice(shift,None))
                assert len(tail[0])==len(keep)==np.count_nonzero(extra)
                f=tag+'.npz'
                savedict(d,f,files,z=extra,indices=selected,**dict(zip('XQSCA',tail)))
                mesh,added=chart29(d,tag,parent,extra,w,D)
                files[tag+'.ply']=mesh['sha']
            else:
                mesh=states[alias]['mesh'];added=states[alias]['added_faces']
            states[tag]=dict(**meta,canonical=alias,mesh=mesh,state=entry,restore=digest(base),count=len(selected),added_faces=added)
            A.append(dict(**meta,canonical=alias,initial=len(index),final=len(keep),faces=added,before=sum(r['nbad'] for r in U[:3]),
                rejected=sum(r['nbad'] for r in U[-3:]),steps=len(U)//3,passed=ok,identity=entry))
            table(d/'states.csv',A);table(d/'protection.csv',H)
            io.put(d/'progress.json',dict(last=tag,files=files,states=states,seconds=time.monotonic()-t))
            print('LAYER',n,tag,len(index),len(keep),added,ok,len(U)//3,round(time.monotonic()-t,2),flush=True)
            del trial
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,files=files,states=states,parent=par,inputs={s:b29(n,s)[2] for s in ('29A2','29C1b')},
        code=io.sha(Path(__file__)),unique=len(hist),seconds=time.monotonic()-t))
    print('DONE',n,len(A),len(hist),len(H),round(time.monotonic()-t,2),flush=True)
def seal29(src):
    root=folder('R29');p=root/('6F'+src)/'frozen.json'
    if p.exists():raise FileExistsError(p)
    signature=lock29(src);bank={}
    for n in NS:
        d,q,h=b29(n,src);assert signature[str(n)]==h
        assert q['parent']==b28(n,'28C7')[2] and len(q['states'])==len(BASES)*len(ARMS)
        bank[f'scan{n}']={tag:g['mesh'] for tag,g in q['states'].items() }
        for k in ('hold','stable2','inside','outside','clear'):assert 'prioronly_'+k in q['states']
    io.put(p,bank)
    print('SEALED',src,signature,io.sha(p),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS)
    p.add_argument('--out',required=True);p.add_argument('--seal',action='store_true');a=p.parse_args()
    if a.seal:seal29(a.out)
    else:
        for n in a.scan:prepare29(n,a.out)
