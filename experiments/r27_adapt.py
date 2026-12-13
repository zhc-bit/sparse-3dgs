"""27A3/A4. Adjust the range to the two views' shared frustum.
Only the three input priors and projections define the prompt planes. No target or scanner labels.
"""
from .r27_edges import *
def centers(w):
    z=T(w['Z']['std']);K=T(w['K']);E=T(w['E']);bounds={};info=[]
    for i in range(3):
        for j in range(3):
            if i==j:continue
            P=transform(K[i],E[i],K[j],E[j],H,W)
            q,dep=warp(P,z[i]);ok=inside(q,H,W,8)&(dep>.15)
            x=z[i][ok] if ok.sum()>500 else z[i].reshape(-1)
            val=torch.quantile(x,T([.2,.5,.8])).cpu().numpy()
            # Minimum separation prevents duplicating an intervention on a flat image.
            L,M,U=map(float,val);a=min(L,M-.020);b=max(U,M+.020)
            assert .15<a<M<b<2.5
            bounds[i,j]=(a,M,b)
            info.append(dict(i=i,j=j,N=int(ok.sum()),q20=L,q50=M,q80=U,low=a,mid=M,high=b))
    return bounds,info
@torch.inference_mode()
def measure(n,out,net):
    d=out27(n,out);t=time.monotonic();w=charts23(n,'full','23A2');K=T(w['K']);E=T(w['E'])
    planes,info=centers(w);table(d/'planes.csv',info);files={'planes.csv':io.sha(d/'planes.csv')};rows=[]
    raw=images27(n);source=b27(n,'27A1')[1]
    assert source['model']==SHA and source['charts']==bundle23(n,'23A2')[2]
    for s in LEVELS:
        grid=xy(H*s,W*s)/(s*SCALE);imgs=[colorat(v,grid) for v in raw]
        for (i,j),zs in planes.items():
            P=transform(K[i],E[i],K[j],E[j],H,W)
            for slot,z in zip(DEPTHS[1:],zs):
                start=time.monotonic();torch.cuda.reset_peak_memory_stats()
                M=induced(K[i],E[i],K[j],E[j],z)
                q,u=pair27(net,imgs[i],imgs[j],M,s)
                Z,err,sens,phys=line27(P,q);ok=u&phys&(sens>=.035)
                torch.cuda.synchronize();duration=time.monotonic()-start
                f=fname(i,j,s,slot);io.npz_atomic(d/f,q=q.cpu().numpy(),inframe=u.cpu().numpy(),plane=z,
                    z=Z.cpu().numpy(),epi=err.cpu().numpy(),sens=sens.cpu().numpy(),ok=ok.cpu().numpy())
                files[f]=io.sha(d/f)
                rows.append(dict(scan=n,origin=int(IDS[i]),dest=int(IDS[j]),scale=s,slot=slot,plane=z,total=H*W,
                    valid=int(ok.sum()),ep1=int((ok&(err<1)).sum()),epi=float(err[ok].median()) if ok.any() else -1.,
                    seconds=duration,peak=torch.cuda.max_memory_allocated()))
                table(d/'pairs.csv',rows);io.put(d/'progress.json',dict(files=files,last=rows[-1]))
            print('PAIRS',n,s,i,j,'planes',*[round(v,4) for v in zs],'epi1',*[r['ep1'] for r in rows[-3:]],round(time.monotonic()-t,1),flush=True)
    assert len(rows)==36
    files['pairs.csv']=io.sha(d/'pairs.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,model=SHA,source=b27(n,'27A1')[2],code=io.sha(Path(__file__)),planes=info,seconds=time.monotonic()-t))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
@torch.inference_mode()
def run(n,out,src):
    torch.set_num_threads(2);d=out27(n,out);st=time.monotonic();w=charts23(n,'full','23A2')
    K=T(w['K']);E=T(w['E']);q=b27(n,src)[1];assert q['source']==b27(n,'27A1')[2] and q['model']==SHA
    bounds={(v['i'],v['j']):(v['low'],v['mid'],v['high']) for v in q['planes']}
    files={};allrows=[]
    for s in LEVELS:
        base={i:{} for i in range(3)}
        for i in range(3):
            for j in range(3):
                if i==j:continue
                raw={h:loadedge(n,src if h else '27A1',i,j,s,h) for h in DEPTHS}
                tmp=compressed(raw);base[i][j]=dict(raw,mean=tmp['mean'],paired=tmp['paired'])
        for i in range(3):
            for j,a,rows in stages(n,i,s,K,E,base,bounds):
                name=f'm{i}{j}_x{s}.npz'
                io.npz_atomic(d/name,**{k:x.cpu().numpy() for k,x in a.items()})
                files[name]=io.sha(d/name);allrows.extend(rows)
                table(d/'audit.csv',allrows)
                io.put(d/'progress.json',dict(scan=n,files=files,src=src))
                print('PAIR',n,s,i,j,'CYCLE',*[p['N'] for p in rows if p['part']=='cycle'],round(time.monotonic()-st,1),flush=True)
    assert len(allrows)==288 and len(files)==12
    files['audit.csv']=io.sha(d/'audit.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,source=b27(n,src)[2],code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,len(allrows),round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    p.add_argument('--out',required=True);p.add_argument('--src',default='27A3');p.add_argument('--edges',action='store_true')
    u=p.parse_args();precision();cv2.setNumThreads(1);torch.set_num_threads(2)
    if u.edges:
        for n in u.scan:run(n,u.out,u.src)
    else:
        net=getnet()
        for n in u.scan:measure(n,u.out,net)
