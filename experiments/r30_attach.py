"""30D1. Reapply input-only local decisions to three complete trained scenes, with rollback.
No depth labels, query photographs, or previous selection metrics.
"""
from .r30_policy import read30,SEEDS30
from .r30_movies import *
from .r30_whole import inputs30
from .r30_axis import b30,verified30,lock30
from .r22_binding import reconstruct
from .r29_layer import protect
from .r7_mesh import grid_mesh,write_mesh
from .r20_close import rows as csv30
from .r25_options import verified25
import collections

PARENTS={'simple':'30C1','prior':'30C2','bothparts':'30C2'}
POLICIES={'ask1':('ask',0),'ask7':('ask',1),'still1':('still',0),'still7':('still',1),
        'sub1':('askstill',0),'sub7':('askstill',1),'cheap':('flicker',0),'wrong1':('opposite',0),'wrong7':('opposite',1)}
METHODS=('hold','pilot','joint','cover','short','depth','allroutes','admit','safe',*POLICIES)
def parents(n):
    raw={};base={};proof={}
    for par,stage in PARENTS.items():
        if stage not in raw:
            raw[stage]=inputs30(n,stage);proof[stage]=raw[stage][3]
        w,d,q,h=raw[stage];rule=q['states']['full_'+par]
        G=reconstruct(w,rule,d,{})
        assert digest(G)==rule['state'] and len(G[0])==3*504*672
        base[par]=G
    return raw,base,proof
def program(n):
    meta=b30(n,'30B0')[1];props=meta['routes']
    dec=read30(n,'30B4','choice.csv') if meta['tasks'] else []
    assert b30(n,'30B4')[1]['input']==b30(n,'30B0')[2]
    p25=b25(n,'25A2')[1];allrows=csv30(verified25(n,'25A2','tasks.csv')) if 'tasks.csv' in p25['files'] else []
    inp=read30(n,'30B0','tasks.csv') if dec else []
    assert len(dec)==meta['tasks']*20==20*len(inp)
    R,V,J=sets(n);pilot=int(props['pilot']);potential=set()
    acts={m:{} for m in METHODS}
    for label,i in props.items():
        ii=int(i)
        if label not in acts:raise KeyError(label)
        for j in ids(R[ii]):
            acts[label][j]='add';potential.add(j)
    assert potential=={int(r['task']) for r in inp}
    for j in potential:acts['allroutes'][j]='add'
    pool={}
    for r in allrows:
        if int(r['safe']):
            j=int(r['task']);acts['safe'][j]='add'
            if int(r['admit']):acts['admit'][j]='add'
            pool[j]=r
    assert set(acts['allroutes'])<=set(acts['admit'])<=set(acts['safe'])
    for m,(alg,a) in POLICIES.items():
        l=[p for p in dec if int(p['route'])==pilot and p['rule']==alg and int(p['seed'])==SEEDS30[a]]
        assert {int(x['task']) for x in l}==set(acts['pilot'])
        acts[m]={int(x['task']):x['case'] for x in l if x['case']!='empty'}
    assert list(acts)==list(METHODS)
    _,_,G,Q=seed_scene(n);assert digest(G)==meta['parent']
    store={}
    for j,r in pool.items():
        with np.load(verified25(n,'25A2',r['source'])) as f:
            B=tuple(T(f[k]) for k in 'XQSCA')
            F=f['tri'].astype(np.int32)
        assert digest(fuse([G,B]))==r['action']
        s=Q[int(r['cam'])][-1]
        for case,dp in [('add',0.),('near',-30.),('far',30.)]:
            layer=B if not dp else move27(B,s,dp)
            store[j,case]=(layer,F)
    return acts,store
def objects(tuples,store):
    if not tuples:return None,np.empty((0,3),np.int32),np.empty(0,np.int32)
    segments=[];tri=[];p=0;regions=[]
    for item in tuples:
        A,Q=store[item];segments.append(A);tri.append(Q+p);p+=len(A[0])
        regions.append(np.full(len(A[0]),item[0],dtype=np.int32))
    return fuse(segments),np.concatenate(tri),np.concatenate(regions)
def reduced(F,ids,size,X):
    if not len(F) or not len(ids):return np.empty((0,3),np.int32)
    r=np.full(size,-1,np.int32);r[ids]=np.arange(len(ids))
    f=r[F];f=f[(f>=0).all(1)]
    step=np.linalg.norm(X[f]-X[f[:,[1,2,0]]],axis=-1)
    return f[(step<=.008).all(1)]
def export30(d,tag,blocks,X,f):
    if not len(f):return write_mesh(d/(tag+'.ply'),blocks)
    used,rev=np.unique(f.ravel(),return_inverse=True)
    return write_mesh(d/(tag+'.ply'),blocks+[(X[used],rev.reshape(-1,3).astype(np.int32))])
@torch.no_grad()
def attach(n,out):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out30(n,out);acts,store=program(n);raw,bases,proof=parents(n)
    states={};files={};P=[];A=[];history=[];ids={};cache={};pixel=[]
    proof.update({'30B4':b30(n,'30B4')[2],'30B0':b30(n,'30B0')[2],'25A2':b25(n,'25A2')[2]})
    for par,base in bases.items():
        w=raw[PARENTS[par]][0]
        blocks=[grid_mesh(dict(K=k,w2c=e),z) for k,e,z in zip(w['K'],w['E'],w['Z'][par])]
        src=frame_sources(w,base);base_sig=digest(base)
        for m in METHODS:
            tag=par+'_'+m;spec=dict(scan=n,parent=par,method=m,tag=tag);pairs=tuple(sorted(acts[m].items()))
            P.append(dict(**spec,choices=','.join(str(i)+'='+k for i,k in pairs),actions=len(pairs)))
            if (par,pairs) in cache:
                orig=cache[par,pairs];rec=dict(states[orig],**spec,reuse=orig)
            else:
                B,F,r=objects(pairs,store)
                trial,keep,H,ok=protect(base,src,B,spec)
                history.extend(H);ix=keep.cpu().numpy()
                assert ok or not len(keep)
                state=digest(trial);alias=ids.setdefault((par,state),tag);cache[par,pairs]=tag
                tail=crop(trial,slice(len(base[0]),None))
                assert len(tail[0])==len(ix)
                X=tail[0].cpu().numpy();f=reduced(F,ix,len(r),X)
                for j,k in pairs:pixel.append(dict(**spec,task=j,case=k,requested=int((r==j).sum()),retained=int((r[ix]==j).sum())))
                if alias==tag:
                    save30(d,tag+'.npz',files,index=ix,tri=f,task=r[ix],**dict(zip('XQSCA',[x.cpu().numpy() for x in tail])))
                    mesh=export30(d,tag,blocks,X,f);files[tag+'.ply']=mesh['sha']
                else:
                    mesh=states[alias]['mesh'];assert states[alias]['faces']==len(f)
                rec=dict(**spec,canonical=alias,mesh=mesh,state=state,restore=base_sig,initial=len(r),count=len(ix),faces=len(f),
                    before=sum(r['nbad'] for r in H[:3]),rejected=sum(r['nbad'] for r in H[-3:]),turns=len(H)//3,passed=ok,reuse='')
            states[tag]=rec
            A.append({k:v for k,v in rec.items() if k!='mesh'})
            table(d/'states.csv',A);table(d/'protection.csv',history);table(d/'program.csv',P)
            if pixel:table(d/'retained.csv',pixel)
            io.put(d/'progress.json',dict(last=tag,files=files,states=states,seconds=time.monotonic()-t))
            print('CANDIDATE',n,tag,rec['initial'],rec['count'],rec['faces'],rec['before'],rec['passed'],rec['canonical'],flush=True)
    files.update({f.name:io.sha(f) for f in d.glob('*.csv')})
    io.put(d/'sealed.json',dict(scan=n,states=states,files=files,proof=proof,code=io.sha(Path(__file__)),
        unique=len(ids),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(A),len(ids),round(time.monotonic()-t,1),flush=True)
def freeze(src):
    r=folder('R30');dest=r/('6F'+src)/'frozen.json';assert not dest.exists()
    locks=lock30(src);bank={}
    for n in NS:
        d,q,h=b30(n,src);assert h==locks[str(n)]
        bank[f'scan{n}']={k:v['mesh'] for k,v in q['states'].items()}
        assert len(q['states'])==len(PARENTS)*len(METHODS)
        for p in q['states'].values():
            assert p['passed'] or p['count']==0
            assert p['state']==q['states'][p['canonical']]['state']
    io.put(dest,bank)
    print('FROZEN',src,io.sha(dest),len(bank),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='30D1')
    p.add_argument('--scan',type=int,nargs='+',choices=NS);p.add_argument('--seal',action='store_true');a=p.parse_args()
    if a.seal:freeze(a.out)
    else:
        for n in a.scan:attach(n,a.out)
