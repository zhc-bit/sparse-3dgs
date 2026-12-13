"""31B4. One shared feasibility set for appearance interventions.
Extremal black and white endpoints bound all possible RGB values for a fixed ordered geometry.
The bound is followed by an exact replay and full input checks of every tested state.
"""
from .r31_single import *
from .r29_layer import detect,adjoint
from scipy.spatial import cKDTree
import hashlib
PAINT=('raw','fill','shift','nearest','tangent')
FAMILY={'strict':PAINT,'inside':PAINT,'depth':('nominal','away')}
def tint(B,c):return B[:3]+(c,B[4])
def normal31(q):
    w,x,y,z=q.unbind(-1)
    return torch.stack((2.*(x*z+w*y),2.*(y*z-w*x),1.-2.*(x*x+y*y)),-1)
def palette31(base):
    return [cKDTree(q.double().cpu().numpy()) for q in base[0].split(H*W)]
def transfer31(B,base,trees):
    X=B[0];n=normal31(B[1]);rgb=[];near=[];dmin=[];height=[]
    for start in range(0,len(X),4096):
        x=X[start:start+4096];u=x.double().cpu().numpy()
        rows=[r.query(u,k=16,workers=1)[1]+i*H*W for i,r in enumerate(trees)]
        ix=T(np.hstack(rows),torch.long);v=base[0][ix];c=base[3][ix]
        norm=normal31(base[1][ix])
        r=(v-x[:,None,:])*1000.
        dist=r.norm(dim=-1);t=(norm*r).sum(-1).abs()
        alignment=(norm*n[start:start+4096,None]).sum(-1).abs()
        y=torch.arange(len(x),device=x.device);j=dist.argmin(-1)
        near.append(c[y,j]);dmin.append(dist[y,j])
        # Allow slanted continuation. Rank by source tangent residual, distance and common normal.
        weight=torch.softmax(-dist/16.-t/3.+(alignment-1.)*3.,dim=1)
        rgb.append((c*weight[...,None]).sum(1).clamp(0.,1.));height.append((t*weight).sum(-1))
    return torch.cat(near),torch.cat(rgb),torch.cat(dmin),torch.cat(height)
def common31(parent,src,fields,meta):
    m=len(next(iter(fields.values()))[0])
    idx=torch.arange(m,device='cuda');history=[]
    for step in range(5):
        bad=torch.zeros_like(idx,dtype=torch.bool);ok=True
        for name,g in fields.items():
            B=crop(g,idx)
            for c,cam,o in src:
                y=render0(cam,fuse([parent,B])) if len(idx) else o
                fail,v=detect(o,y)
                history.append(dict(**meta,step=step,key=name,cam=int(c),count=len(idx),**v))
                if v['nbad']:
                    ok=False
                    if step<4:bad|=adjoint(cam,parent,B,fail)
        if ok:return idx,history,1
        if not bool(bad.any()) or step==4:break
        idx=idx[~bad]
    return idx[:0],history,0
def packworld31(a,ms,cache,base,trees,depth):
    B,ix=build31(a,ms,'raw','fill',0,cache)
    if B is None:return {},{},ix,{}
    if depth:
        wrong,k=build31(a,ms,'raw','fill',30,cache)
        assert torch.equal(ix,k)
        fields={'nominal':B,'away':wrong}
        return fields,fields,ix,{}
    near,pigment,dist,height=transfer31(B,base,trees)
    cols={k:a[k].reshape(-1,3)[ix].float()/255. for k in MODES}
    cols.update(nearest=near,tangent=pigment)
    assert all(c.isfinite().all() and c.min()>=0 and c.max()<=1. for c in cols.values())
    tests={'low':tint(B,torch.zeros_like(pigment)),'high':tint(B,torch.ones_like(pigment))}
    return {k:tint(B,c) for k,c in cols.items()},tests,ix,dict(dist=dist,height=height)
@torch.no_grad()
def runcommon(n,out,src,sign):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);w,P,h=parent31(n,arms=('prior',));p,u,q=b31(n,src)
    assert u['prior']==h and sign[str(n)]==q
    G=P['prior'];p0=digest(G);srcs=frame_sources(w,G);trees=palette31(G)
    observations=[];his=[];files={};states={};saved={};valid=[];support=[]
    for i in range(16):
        a=load31(n,src,i);M=masks31(a);cache={}
        for family,colors in FAMILY.items():
            spec=dict(scan=n,view=i,family=family)
            m=M['inside' if family=='inside' else 'raw']
            palette,tests,ix,helper=packworld31(a,m,cache,G,trees,family=='depth')
            if len(ix):
                keep,history,ok=common31(G,srcs,tests,spec);his.extend(history)
            else:keep=ix;ok=1
            select=ix[keep];ident=hashlib.sha256(select.cpu().numpy().tobytes()).hexdigest()
            details={k:float(v[keep].median()) if len(keep) and k in helper else None for k,v in helper.items()}
            support.append(dict(**spec,initial=len(ix),count=len(keep),common=ident,passed=ok,
                 d50=details.get('dist'),h50=details.get('height')))
            same=set()
            for k in colors:
                tag=f'{family}_{k}_{i}'
                if len(keep):
                    B=crop(palette[k],keep);full=fuse([G,B]);sig=digest(full)
                    geosig=digest((B[0],B[1],B[2],B[4]))
                else:full=G;sig=p0;geosig='none'
                same.add(geosig);canon=saved.setdefault(sig,tag)
                meta=dict(**spec,arm=tag,paint=k,count=len(keep),initial=len(ix),common=ident,geometry=geosig,
                     state=sig,canonical=canon,passed=ok)
                for v,c,base in srcs:
                    after=render0(c,full) if len(keep) else base
                    mask,r=detect(base,after)
                    assert not r['nbad'],(meta,v,r)
                    valid.append(dict(**spec,arm=tag,cam=int(v),**r))
                if tag==canon:
                    tail=crop(full,slice(len(G[0]),None))
                    archive31(d,tag+'.npz',files,index=select,**dict(zip('XQSCA',tail)))
                observations.append(meta);states[tag]=meta
            assert len(same)==1 or family=='depth'
        for f,b in [('states.csv',observations),('checks.csv',valid),('support.csv',support),('history.csv',his)]:
            if b:table(d/f,b)
        io.put(d/'progress.json',dict(last=i,files=files,states=states,seconds=time.monotonic()-t))
        print('SHARED',n,i,len(observations),len(saved),[v['count'] for v in support[-3:]],round(time.monotonic()-t,1),flush=True)
    assert len(observations)==192 and len(valid)==576 and digest(G)==p0
    files.update({x.name:io.sha(x) for x in d.glob('*.csv')})
    io.put(d/'sealed.json',dict(scan=n,files=files,states=states,unique=len(saved),source=sign,parent=h,restore=p0,
          code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(saved),len(valid),len(his),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31B4');p.add_argument('--src',default='31B1')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args();sign=lock31(a.src)
    for n in a.scan:runcommon(n,a.out,a.src,sign)