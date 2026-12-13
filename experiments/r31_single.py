"""31B2. End to end single-query actions with immutable input-trained Gaussians.
Joint visibility checks for each state. No extra-camera information.
"""
from .r31_fields import *
from .r29_layer import protect
from .r25_options import crop,frame_sources,render0
# mask, depth, color, axial offset in mm
ARMS={'raw':('raw','raw','raw',0),'paint':('raw','raw','fill',0),'wrongpaint':('raw','raw','shift',0),
      'fill':('fill','fill','fill',0),'geometry':('fill','fill','raw',0),'wrong':('shift','shift','fill',0),
      'away':('raw','raw','fill',30),'both':('both','raw','fill',0),'invariant':('invariant','raw','fill',0),
      'other':('other','raw','fill',0),'inside':('inside','raw','fill',0),'clear':('clear','raw','fill',0),
      'inner':('inner','raw','fill',0),'partial':('partial','raw','fill',0)}
def build31(a,mask,depth,col,dp,cache):
    if depth not in cache:
        g,valid=form(a['z_'+depth],a['K'],a['E'],a[col].float()/255.)
        assert bool(valid.all())
        cache[depth]=g
    ix=torch.where(mask.flatten())[0]
    if not len(ix):return None,ix
    X,Q,S,C,A=crop(cache[depth],ix)
    C=a[col].reshape(-1,3)[ix].float()/255.
    if dp:
        origin=-a['E'][:3,3]@a['E'][:3,:3]
        fac=(1.+dp*.001/a['z_'+depth].flatten()[ix])[:,None]
        X=origin+(X-origin)*fac;S=S*fac
    return (X,Q,S,C,A),ix
def materialize(d,files,key,G,keep,ix,base):
    tail=crop(G,slice(len(base[0]),None))
    assert len(tail[0])==len(keep)
    archive31(d,key+'.npz',files,index=ix[keep],**dict(zip('XQSCA',tail)))
    return digest((tail[0],tail[1],tail[2],tail[4]))
def action31(n,out,src,sign):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);w,par,h=parent31(n,arms=('prior',));p,q,u=b31(n,src)
    assert sign[str(n)]==u and q['prior']==h
    base=par['prior'];sources=frame_sources(w,base)
    rows0=[];history=[];files={};ids={};stats={};geom=[];p0=digest(base)
    tables=read31(n,'31A1','cameras.csv')
    for i in range(16):
        a=load31(n,src,i);ms=masks31(a);cache={};band=tables[i]['band'];assert int(tables[i]['view'])==i
        for rule,(label,depth,col,dp) in ARMS.items():
            tag=f'{rule}_{i}'
            meta=dict(scan=n,arm=tag,view=i,band=band,rule=rule,mask=label,depth=depth,color=col,shift=dp)
            B,ix=build31(a,ms[label],depth,col,dp,cache)
            G,keep,H0,ok=protect(base,sources,B,meta)
            assert ok or not len(keep)
            history.extend(H0);state=digest(G) if len(keep) else p0
            canon=ids.setdefault(state,tag)
            if canon==tag:
                gs=materialize(d,files,tag,G,keep,ix,base)
            else:gs=stats[canon]['geometry']
            actual=ix[keep];p=a['before'].ravel()[actual]
            record=dict(**meta,initial=len(ix),count=len(keep),empty=int((p<=0).sum()),nonempty=int((p>0).sum()),
                before=sum(x['nbad'] for x in H0[:3]),rejected=sum(x['nbad'] for x in H0[-3:]),passed=ok,
                retries=len(H0)//3-1,state=state,canonical=canon,geometry=gs)
            stats[tag]=record;rows0.append(record)
        for left,right in [('raw','paint'),('raw','wrongpaint'),('fill','geometry')]:
            l,r=stats[left+'_'+str(i)],stats[right+'_'+str(i)]
            geom.append(dict(scan=n,view=i,left=left,right=right,geometry=int(l['geometry']==r['geometry']),
                 identical=int(l['state']==r['state']),l=l['count'],r=r['count']))
        for f,b in [('states.csv',rows0),('guard.csv',history),('pairs.csv',geom)]:table(d/f,b)
        io.put(d/'progress.json',dict(last=i,scan=n,files=files,states=stats,seconds=time.monotonic()-t))
        print('GUARD',n,i,len(rows0),len(ids),*[stats[j+'_'+str(i)]['count'] for j in ('raw','paint','inside','clear')],
               round(time.monotonic()-t,1),flush=True)
    assert len(rows0)==16*len(ARMS) and len(geom)==48 and p0==digest(base)
    files.update({z.name:io.sha(z) for z in d.glob('*.csv')})
    io.put(d/'sealed.json',dict(scan=n,files=files,states=stats,source=sign,stage=src,parent=h,restore=p0,
        unique=len(ids),code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(stats),len(ids),len(history),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31B2');p.add_argument('--src',default='31B1')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args();sign=lock31(a.src)
    with torch.no_grad():
        for n in a.scan:action31(n,a.out,a.src,sign)