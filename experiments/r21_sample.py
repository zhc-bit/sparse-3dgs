"""21A1. Held camera sampling audit on immutable meshes only. Never imported for proposals."""
from .r20_contrast import saved,folder,io,NS,cast,to,np,torch,table,Path,time,argparse,rays,cleanref
from .r17_direct import tri
from .heldout_mesh_first_hit import camera,pfm_source,HELD,SIZE
from scipy.ndimage import maximum_filter,minimum_filter
OLD=[('R20','20B','x_pair_mix'),('R20','20C2','both'),('R19','19E1','allthree_phase'),('R20','20D2','both_buffer')]
def grids(n,cid):
    r=folder('R1');folder0=folder('R2')/'data/frozen-surface-truth'
    small,h=pfm_source(r,folder0,n,cid)
    p=io.verified(folder0/f'scan{n}'/f'depth_map_{cid:04d}.pfm',h)
    with p.open('rb') as f:
        assert f.readline().strip()==b'Pf' and f.readline().split()==[b'1600',b'1200'] and float(f.readline())==-1.
        Y=np.fromfile(f,'<f4').reshape(1200,1600)[::-1].astype(float)
    Y=np.where(np.isfinite(Y)&(Y>0),Y,0.)
    lo=minimum_filter(Y,size=3,mode='constant',cval=0)
    hi=maximum_filter(Y,size=3,mode='constant',cval=0)
    edges=np.where(lo==0.,1,np.where(hi-lo>20.,2,0))
    cam=camera(r/'data'/f'scan{n}'/'cameras.npz',n,cid)
    # inverse ROI and inverse scale give exact locations of native pixels.
    def at(uv):return io.raw_rays(cam,(uv+.5)*SIZE/1200.-.5)
    uv=np.indices((SIZE,SIZE))[::-1].reshape(2,-1).T;xy=np.floor((uv+.5)*1200./SIZE).astype('i8')
    good=(small.ravel()>0)&np.isfinite(small.ravel())
    x,y=xy[good].T
    target=Y[y,x+200];np.testing.assert_array_equal(target,small.ravel()[good])
    r0=io.raw_rays(cam,uv[good]);r1=at(xy[good]);e=edges[y,x+200]
    raw=Y[:,200:1400];j,i=np.nonzero(raw>0);r2=at(np.stack([i,j],1))
    t2=raw[j,i];e2=edges[j,i+200]
    idx=np.searchsorted(j*1200+i,y*1200+x)
    np.testing.assert_array_equal(t2[idx],target);np.testing.assert_array_equal(r2[idx],r1)
    return dict(old=(r0,target,e),exact=(r1,target,e),dense=(r2,t2,e2)),idx,h
def metrics(n,cid,key,name,y,e,z):
    Y=to(y);Z=to(z);tag=to(e);N=len(y)
    finite=Z.isfinite();E=(Z-Y).abs();L=E.clamp_max(200.)
    rows=[]
    for label,m in [('all',tag>=0),('inner',tag==0),('invalid',tag==1),('jump',tag==2)]:
        q=dict(scan=n,cam=cid,arm=key,sample=name,part=label,n=N,m=int(m.sum()))
        for k,sel in dict(miss=~finite,late=finite&(Z>Y+20),early=Z<Y-20,mid=(E>5)&(E<=20),fine=E<=5).items():
            u=m&sel;q[k]=int(u.sum());q[k+'sum']=float(L[u].sum())
        for cap in [5,20,200]:q['sum'+str(cap)]=float(L[m].clamp_max(cap).sum())
        assert sum(q[k] for k in ['miss','late','early','mid','fine'])==q['m'];rows.append(q)
    assert rows[0]['m']==sum(a['m'] for a in rows[1:])
    return rows
def run(n,out,env='R21',choices=OLD):
    torch.set_num_threads(2);t=time.monotonic();d=folder(env)/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    R,Y,_,_,h0=rays(n);ref,sha=cleanref(n,None)
    scenes={};src={};banks={};hist={};truth={};rows=[];audit=[];start=0
    for source,stage,key in choices:
        p=folder(source)/('6F'+stage)/'frozen.json';b=io.read(p)[d.name][key]
        data,src[stage]=saved(n,source,stage)
        hist[key]=ref[key] if key=='x_pair_mix' else data[key].cpu().numpy()
        scenes[key]=tri(b)[1];banks[key]=[io.sha(p),b['sha']]
    for cid in HELD:
        g,idx,truth[cid]=grids(n,cid);r,y,e=g['old'];end=start+len(r)
        np.testing.assert_array_equal(r,R[start:end]);np.testing.assert_array_equal(y,Y[start:end])
        for k,S in scenes.items():
            Z={name:cast(S,v[0]) for name,v in g.items()}
            np.testing.assert_array_equal(Z['old'],hist[k][start:end])
            a=Z['dense'][idx];b=Z['exact'];ok=np.isfinite(a)&np.isfinite(b)
            E0=abs(Z['old']-y);E1=abs(b-y)
            audit.append(dict(scan=n,arm=k,cam=cid,n=len(y),status=int((np.isfinite(a)!=np.isfinite(b)).sum()),
                wrong=int((abs(a[ok]-b[ok])>.1).sum()),maxdiff=float(abs(a[ok]-b[ok]).max()),
                change=float((E0.clip(0,200)-E1.clip(0,200)).sum()),hurt=int(((E0<=20)&(E1>20)).sum()),
                save=int(((E0>20)&(E1<=20)).sum())))
            for name,(_,v,tag) in g.items():rows.extend(metrics(n,cid,k,name,v,tag,Z[name]))
            table(d/'sample.csv',rows);table(d/'paired.csv',audit)
            print('RAY',n,cid,k,len(y),len(Z['dense']),*[round(float(np.minimum(abs(Z[u]-g[u][1]),200).mean()),5) for u in g],round(time.monotonic()-t,1),flush=True)
        start=end;del g
    assert start==len(Y)
    io.put(d/'sealed.json',dict(scan=n,banks=banks,source=src,reference=sha,held=h0,truth=truth,
         files={k:io.sha(d/k) for k in ['sample.csv','paired.csv']},code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),len(audit),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='21A1');p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.out)
