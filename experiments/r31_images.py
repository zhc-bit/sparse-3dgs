"""31D3. Replay the image branch as a full Gaussian action.
Independently compare sampling, geometric mediation and color under common support.
"""
from .r31_budget import *
def treatments31():
    tags=['raw','fill','resize','paintresize']
    return tags+[k+str(s)+'_'+m for s in [310601,310607] for k in ('near','self','misalign','paint') for m in ('full','masked')]
def dfields31(n,i,k,stage,w,a,use):
    if k in ('raw','fill'):z=a['z_'+k];rgb=a[k]
    else:
        with np.load(verified31(n,stage,f'{k}_{i}.npz')) as f:
            z=T(f['z'][3]);rgb=T(f['rgb'],torch.uint8)
            torch.testing.assert_close(a['K'],T(f['K'][3]),rtol=1.e-6,atol=.0003)
            torch.testing.assert_close(a['E'][:3],T(f['E'][3,:3]),rtol=1.e-6,atol=1.e-6)
    a=dict(a,z_branch=z,branch=rgb)
    live=geom31(w,a,'z_branch')['clear']
    if k=='raw':assert torch.equal(live,a['raw_clear'])
    mask=a['raw_clear'] if use else live
    g,ix=build31(a,mask,'branch','fill',0,{})
    if not len(ix):return None
    return g,rgb.reshape(-1,3)[ix].float()/255.,ix+i*H*W,live.flatten()[ix]
def assemble31(n,v,key,stage,w,inputs,use):
    parts=[dfields31(n,i,key,stage,w,inputs[i],use) for i in v]
    parts=[p for p in parts if p is not None]
    if not parts:raise ValueError(('No candidates',n,key,v))
    fields,col,ix,eligible=zip(*parts)
    B=fuse(fields);index=torch.cat(ix);ok=torch.cat(eligible)
    return B,torch.cat(col),index,ok
def selection31(n,a,cap):
    return torch.randperm(len(a),device='cuda',generator=torch.Generator(device='cuda').manual_seed(31811+n))[:cap].sort().values
@torch.no_grad()
def images31(n,out,src,sign):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);p,u,h=b31(n,src);assert h==sign[str(n)]
    w,P,hg=parent31(n);assert u['prior']==hg
    base=P['prior'];restore=digest(base);sources=frame_sources(w,base)
    cap=budget31(n);assert cap==len(base[0])//20==50803
    inputs={i:load31(n,'31B1',i) for i in u['views']}
    reference=b31(n,'31B8')[1]
    assert b31(n,'31B1')[1]['prior']==hg and reference['parent']==hg
    seen={};states={};files={};records=[];effect=[];hist=[];common=[];extra=[]
    def add(tag,v,B,ix,total,variant,mode='raw',force=None):
        assert tag not in states and len(ix)<=cap
        meta=dict(scan=n,arm=tag,shots=len(v),views=','.join(map(str,v)),domain='clear',style=mode,policy=variant,cap=cap)
        active,keep,H0,ok=protect(base,sources,B if len(ix) else None,meta)
        assert ok or not len(keep)
        hist.extend(H0);actual=ix[keep]
        if force is not None:
            assert ok and torch.equal(force,actual)
        state=digest(active) if len(actual) else restore;key=seen.setdefault(state,tag)
        if key==tag:
            tail=crop(active,slice(len(base[0]),None));assert len(tail[0])==len(actual)
            archive31(d,tag+'.npz',files,index=actual,**dict(zip('XQSCA',tail)))
        r=dict(**meta,eligible=total,initial=len(ix),count=len(actual),passed=int(ok),before=sum(x['nbad'] for x in H0[:3]),
            rejected=sum(x['nbad'] for x in H0[-3:]),retries=len(H0)//3-1,state=state,canonical=key,
            indices=hashlib.sha256(actual.cpu().numpy().tobytes()).hexdigest())
        records.append(r);states[tag]=r
        return actual
    for group in ('expected','coverage'):
        v=u['choices'][group]
        assert tuple(sorted(v))==designs31(n)[group]
        true,old,ids,valid=assemble31(n,v,'raw',src,w,inputs,False)
        initial=selection31(n,ids,cap);M=crop(true,initial);X=ids[initial]
        for k in treatments31():
            stem=group+'_'+k
            g,r,ix,ok=assemble31(n,v,k,src,w,inputs,False)
            assert ok.all()
            take=selection31(n,ix,cap);B=crop(g,take);C=r[take];index=ix[take]
            add(stem+'_depth',v,B,index,len(ix),group,k)
            add(stem+'_both',v,tint(B,C),index,len(ix),group,k)
            if k=='raw':
                assert states[stem+'_depth']['state']==reference['states'][group+'_uniform']['state']
            if k in ('fill','resize','paintresize') or k.startswith(('near','paint','self','misalign')):
                q,j,ix0,accept=assemble31(n,v,k,src,w,inputs,True)
                assert torch.equal(ix0,ids)
                # Keep the nominal pixel identity. Only permit locations plausible under both variants.
                agree=accept[initial];I=X[agree];L=crop(M,agree);T0=crop(q,initial[agree]);J=j[initial[agree]]
                pool={'base':L,'color':tint(L,J),'depth':T0,'joint':tint(T0,J)}
                if len(I):
                    sel,y,pass0=common31(base,sources,pool,dict(scan=n,arm=stem))
                    common.extend(y)
                else:sel=I
                extra.append(dict(scan=n,arm=stem,requested=len(X),agree=len(I),joint=len(sel),joint_ok=pass0 if len(I) else 0))
                for key,field in pool.items():
                    add(stem+'_same_'+key,v,crop(field,sel),I[sel],len(X),group,k,I[sel])
                assert len(set(states[stem+'_same_'+key]['indices'] for key in pool))==1
                for a,b in [('base','color'),('depth','joint')]:
                    assert all(torch.equal(pool[a][j],pool[b][j]) for j in (0,1,2,4))
            for name,z in [('states',records),('protection',hist),('common',common),('allocation',extra)]:
                if z:table(d/(name+'.csv'),z)
            io.put(d/'progress.json',dict(scan=n,last=stem,states=states,files=files,seconds=time.monotonic()-t))
            print('ACTIONS',n,stem,len(ix),len(states),len(seen),round(time.monotonic()-t,2),flush=True)
    assert digest(base)==restore and len(states)==232
    files.update({f.name:io.sha(f) for f in d.glob('*.csv')})
    io.put(d/'sealed.json',dict(scan=n,source=sign,source_stage=src,parent=hg,restore=restore,states=states,unique=len(seen),cap=cap,
        files=files,code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(states),len(seen),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31D3');p.add_argument('--src',default='31D2')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args();sign=lock31(a.src)
    for n in a.scan:images31(n,a.out,a.src,sign)