"""30B6. Cross complete calibrated Gaussian geometries and colour, then choose a camera path.
Use the same surfel identities for each swap. Never import external scoring data.
"""
from .r30_movies import *
from .r30_axis import b30,verified30
from .r22_binding import reconstruct

STRUCT=('std','paintonly','softmove','simple','prior','bothparts')
COLOR=('paintonly','prior')
def inputs30(n,stage):
    d,q,h=b30(n,stage)
    with np.load(verified30(n,stage,'full.npz')) as a:
        w=dict(K=a['K'],E=a['E'],rgb=a['rgb'],ids=a['ids'],Z={k[2:]:a[k] for k in a if k.startswith('z_')})
    return w,d,q,h
def states30(n):
    S={};proof={};ids=[];run=None
    for s in ('30C1','30C2'):
        w,d,q,h=inputs30(n,s);proof[s]=h
        if run is None:run=w
        else:
            for k in ('K','E','rgb','ids'):np.testing.assert_array_equal(w[k],run[k])
            np.testing.assert_array_equal(w['Z']['init'],run['Z']['init'])
        for k in STRUCT:
            if (k=='simple')!=(s=='30C1'):continue
            u=q['states']['full_'+k]
            g=reconstruct(w,u,d,{})
            assert digest(g)==u['state'] and len(g[0])==3*504*672 and g[3].shape==g[0].shape
            S[k]=g
            ids.append(dict(scan=n,stage=s,field=k,n=len(g[0]),native=u['state']))
        if s=='30C2':np.testing.assert_array_equal(w['Z']['paintonly'],w['Z']['init'])
    assert set(S)==set(STRUCT)
    cross={k+str(i):(S[k][0],S[k][1],S[k][2],S[c][3],S[k][4]) for k in STRUCT for i,c in enumerate(COLOR)}
    return run,cross,ids,proof
def measure(cam,F):
    a,b,c,d=[render0(cam,F[k]) for k in ('paintonly0','paintonly1','prior0','prior1')]
    za,zb=a['depth'],c['depth']
    ok=(a['alpha']>=.5)&(c['alpha']>=.5)&(za>.01)&(zb>.01)
    hit=ok&((za-zb).abs()>=.003)
    gap=lambda x,y:(x['rgb']-y['rgb']).abs().mean(-1)*255.
    signal=torch.minimum(gap(a,c),gap(b,d))
    colour=torch.maximum(gap(a,b),gap(c,d))
    return dict(support=int(ok.sum()),matched=int(hit.sum()),area=int((hit&(signal>colour)).sum()),
        diag=float(((signal-colour).relu()*hit).mean()),rgb=float((signal*hit).mean()),nuisance=float((colour*hit).mean()))
def observe(n,w,F):
    rows=[]
    for i,(K,E,im) in enumerate(zip(w['K'],w['E'],w['rgb'])):
        cam=calibration(K,E,*im.shape[:2]);r=render0(cam,F['prior1']);Y=T(im)/255.
        for k,u in F.items():
            o=render0(cam,u)
            a=r['alpha']>=.5;b=o['alpha']>=.5
            diff=o['rgb']-Y
            rows.append(dict(scan=n,view=int(w['ids'][i]),field=k,psnr=float(-10.*torch.log10(diff.square().mean())),
                 l1=float(diff.abs().mean()*255.),valid=int(b.sum()),lost=int((a&~b).sum()),added=int((b&~a).sum()),
                 front=int((a&b&(o['depth']+.005<r['depth'])).sum()),back=int((a&b&(o['depth']>r['depth']+.005)).sum()),
                 over20=int((a&b&((o['depth']-r['depth']).abs()>.020)).sum())))
    return rows
@torch.no_grad()
def prepare(n,out):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    t=time.monotonic();d=out30(n,out);w,F,ids,proof=states30(n);K,E=specs(n);R,V,J=sets(n)
    proof.update({s:b29(n,s)[2] for s in ('29A1','29A2')})
    meta=b30(n,'30B0');proof['30B0']=meta[2]
    with np.load(verified28(n,'28A1','sources.npz')) as f:ref=f['rgb'][1].copy()
    assert hashlib.sha256(ref.tobytes()).hexdigest()==meta[1]['reference']
    table(d/'native.csv',ids)
    table(d/'inputs.csv',observe(n,w,F));rs=[];snap=[];files={};clips=[]
    for i,path in enumerate(E):
        a=[]
        for j in (5,10,15):
            x=measure(calibration(K,path[j],256,256),F)
            a.append(x);snap.append(dict(scan=n,route=i,frame=j,**x))
        rs.append(dict(scan=n,route=i,length=float(R[i]['length']),baseline=float(R[i]['baseline']),
            **{k:float(np.mean([z[k] for z in a])) for k in a[0]}))
        if i%7==6:
            table(d/'probes.csv',snap);table(d/'routes.csv',rs)
            print('PROBE',n,i,len(snap),round(time.monotonic()-t,2),flush=True)
    assert len(rs)==28
    best=lambda k:max(rs,key=lambda x:(x[k],-x['length'],-x['route']))['route']
    picks=dict(contrast=best('diag'),coverage=best('support'),short=min(rs,key=lambda x:(x['length'],x['route']))['route'],
               pilot=int(meta[1]['routes']['pilot']))
    table(d/'chosen.csv',[dict(rule=k,**rs[i]) for k,i in picks.items()])
    for i in dict.fromkeys(picks.values()):
        movies={};Z={};M={}
        for key,field in F.items():
            v,z,m=sequence(K,E[i],field,ref)
            movies['v_'+key]=v
            clips.append(dict(scan=n,route=i,field=key,**stats(v)))
            k=key[:-1]
            if k in Z:
                np.testing.assert_array_equal(Z[k],z);np.testing.assert_array_equal(M[k],m)
            else:Z[k]=z;M[k]=m
        active=M['paintonly']&M['prior']&(np.abs(Z['paintonly']-Z['prior'])>=.003)
        active[0]=False;assert active.sum()>0
        cmd=family30(E[i]);np.testing.assert_allclose(cmd['ask']@E[i,0],E[i],atol=1.e-6)
        save30(d,f'route{i}.npz',files,mask=active,reference=ref,K=K,E=E[i],
            **movies,**{'C_'+k:v for k,v in cmd.items()},**{'z_'+k:x for k,x in Z.items()},**{'m_'+k:x for k,x in M.items()})
        table(d/'movies.csv',clips);io.put(d/'progress.json',dict(scan=n,route=i,files=files,seconds=time.monotonic()-t))
        print('CHOICE',n,i,[k for k,r in picks.items() if r==i],int(active.sum()),round(time.monotonic()-t,2),flush=True)
    files.update({p.name:io.sha(p) for p in d.glob('*.csv')})
    io.put(d/'sealed.json',dict(scan=n,files=files,geometry=STRUCT,colours=COLOR,routes=picks,proof=proof,
        reference=meta[1]['reference'],code=io.sha(Path(__file__)),states={k:digest(v) for k,v in F.items()},
        peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(clips),picks,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    p.add_argument('--out',default='30B6');a=p.parse_args()
    for n in a.scan:prepare(n,a.out)
