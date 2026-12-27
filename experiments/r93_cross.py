"""93A. Cross-camera corroboration and free-space contradictions. Fixed endpoints, change only coefficients at readout. Post-fit evaluation only."""
from pathlib import Path
import math,gc,sys,torch,numpy as np
from types import SimpleNamespace as NS
from r52_ms_rays import S,E,M,B,R,D,eng,V,sha,read,J,audit
from r48_depth import Q
P=sha(Path(__file__).resolve());OUT=J/'reports/93Swap'/P[:12]
def field(n,task,name):
    d=J/f'results/{task}/scan{n}';q=read(d/'sealed.json',read(d.parent/'dev-sealed.json')[str(n)])
    p=d/name;key=q['cells'][name];R.match(p/'verified.json',key);t=R.verify(p)
    return M.fetched(p,t['field']['sha']),key
def cross93(w,z,target,mask):
    # Axial camera depths in mm. Use only the two *other* source cameras.
    K,E=[torch.as_tensor(w[t],device=z.device,dtype=torch.float64) for t in ['K','E']]
    H,W=z.shape[-2:];assert (H,W)==(504,672) and z.shape==mask.shape==target.shape
    assert 50.<target[mask].double().median()<5000.
    u=torch.arange(H*W,device=z.device)
    uv=torch.stack([u%W,u//W,torch.ones_like(u)],1).double()
    rows=[]
    for i in range(3):
        x=(uv@torch.linalg.inv(K[i]).T*z[i].double().reshape(-1,1)-E[i,:3,3])@E[i,:3,:3]
        def project(j):
            a=x@E[j,:3,:3].T+E[j,:3,3];depth=a[:,2]
            pos=(a@K[j].T)[:,:2]/depth[:,None].clamp_min(1.e-5)
            u,v=pos.round().long().T
            good=(depth>0)&(u>=0)&(u<W)&(v>=0)&(v<H)
            u=u.clamp(0,W-1);v=v.clamp(0,H-1)
            valid=good&mask[j,v,u]
            return valid,1000.*depth-target[j,v,u],pos
        m,err,xy=project(i)
        assert (xy-uv[:,:2]).abs().max()<.02 and torch.equal(m,mask[i].flatten())
        peer=[];front=[]
        for j in range(3):
            if i!=j:
                keep,err,_=project(j)
                peer.append(keep&(err.abs()<=2.5))
                front.append(keep&(err< -2.5))
        good=torch.stack(peer).any(0);early=torch.stack(front).any(0)
        # A nearer-than-measured crossing is actionable only absent corroboration.
        rows.append(torch.where(good,0,torch.where(early,2,1)).long())
    return torch.cat(rows)

def run(n,task,tag):
    ref,fa=field(n,'R54C','Fine');new,fb=field(n,task,tag)
    d=OUT/tag/f'scan{n}';req=dict(n=n,tag=tag,program=P,baseline=fa,candidate=fb)
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    for key in ref.geo:
        if key!='axis':assert torch.equal(ref.geo[key],new.geo[key])
    a=ref.geo['axis'];b=new.geo['axis'];assert a.shape==b.shape==(1016064,2)
    hashes,metrics=audit(n,{'A':('R54C','Fine'),'B':(task,tag)})
    bank,_=E.A.E.bank(n);assert len(bank)==25
    # same color for every axis combination within either branch
    rows=[];stage=[]
    trip,w,h=B.inputs(n);base=J/f'results/R54C/scan{n}'
    proof=read(base/'sealed.json',read(base.parent/'dev-sealed.json')[str(n)])
    data=D.load(R.match(base/'Fine-state.npz',proof['tables']['Fine-state.npz']))
    assert proof['cells']['Fine']==fa and B.sig(data)==R.verify(base/'Fine')['request']['data']
    z,y,m=[D.k.T(data[key]) for key in ('z','target','mask')]
    zone=cross93(w,z,y,m.bool())
    code=zone[:,None]*2+(b<a).long()
    assert code.shape==a.shape
    R.table(d/'split.csv',[dict(endpoint=i,key=j,total=int((code[:,i]==j).sum()),l1=float((a[:,i]-b[:,i]).abs()[code[:,i]==j].double().sum())) for i in range(2) for j in range(6)])
    unit=1<<code
    for v,kv,e,im,y,s in bank:
        view=eng.P.View('score',kv,e,1200,1600,'readout',-1)
        idx=(y>0).reshape(-1).nonzero().flatten()
        truth=y.reshape(-1)[idx].double()
        fg=s['fg'][0].reshape(-1).bool()
        c=Q.center(view)
        with M.strict():
            colors=[ref.run(c),new.run(c)]
            for arm in range(128):
                m=arm&63
                axis=torch.where((unit&m).bool(),b,a).reshape_as(a).contiguous()
                geo=dict(ref.geo,axis=axis)
                r=eng.render(Q.uniform(geo,colors[arm>>6]),view)
                if arm in (0,127):
                    key='A' if arm==0 else 'B'
                    assert all(V.msha(r[t])==hashes[key][v][t] for t in ('id','alpha','z','rgb'))
                depth=D.states(r,idx);err=(depth-truth).abs()
                rgb=r['rgb'];assert rgb.shape==im.shape and rgb.shape[-1]==3
                mse=(rgb.clamp(0,1)-im).double().square().mean(-1).flatten()
                rec=dict(scan=n,tag=tag,camera=int(v),arm=arm,L200=float(err.clamp_max(200.).mean()),L20=float(err.clamp_max(20.).mean()),
                    miss=float((~depth.isfinite()).double().mean()*100.),h1=float((err<=1.).double().mean()*100.),h5=float((err<=5.).double().mean()*100.),
                    fg=float(-10.*torch.log10(mse[fg].mean())),whole=float(-10.*torch.log10(mse.mean())))
                if arm in (0,127):
                    for reg in ['whole','fg']:
                        diff=abs(rec[reg]-float(metrics[key][v,reg]['psnr']))
                        assert diff<1.e-4,(reg,diff)
                    assert abs(rec['L200']-float(metrics[key][v,'whole']['L200']))<1.e-5
                    stage.append(dict(name=key,camera=v,rgb=V.msha(rgb),z=V.msha(r['z'])))
                if arm>=64:
                    assert all(rec[t]==rows[-64][t] for t in ('L200','miss','h1'))
                rows.append(rec)
        print('SWAP',n,tag,v,len(rows),flush=True)
    assert len(rows)==3200 and len(stage)==50
    R.table(d/'intervention.csv',rows);R.table(d/'endpoints.csv',stage)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
    print('SEALED',n,tag,sha(d/'verified.json'),flush=True)
def summary():
    stem='93';pin=P
    assert __debug__ and stem.isdigit() and len(pin)==64
    root=J/('reports/'+stem+'Swap')/pin[:12]
    tags=[q[1] for q in [('R75C','PointMean'),('R76A','Loose'),('R80A','Conditional'),('R83A','NativeOnly'),('R91A','Sensor')]]
    rows=[];assoc=[];facts={};anchor=[];names=['L200','L20','miss','h1','h5','fg','whole']
    for tag in tags:
        for n in S.DEV:
            d=root/tag/f'scan{n}';proof=R.verify(d);assert proof['request']['program']==pin
            facts[tag+str(n)]=sha(d/'verified.json')
            raw=S.A.table(d/'intervention.csv');assert len(raw)==3200
            u=np.array([[float(t[k]) for k in names] for t in raw]).reshape(25,128,7)
            assert np.isfinite(u).all()
            for j in range(25):
                sl=raw[j*128:(j+1)*128];assert len(set(x['camera'] for x in sl))==1 and all(int(t['arm'])==i for i,t in enumerate(sl))
            rises=[0,1,4,5,16,17,20,21]
            assert (u[:,rises,2]-u[:,0:1,2]).max()<=1.e-8
            assert (u[:,[2,8,10,32,34,40,42],2]-u[:,0:1,2]).min()>=-1.e-8
            values=u.mean(0);diff=values-values[:1];diff[:,:3]*=-1
            for ix in [0,1,2,4,8,16,32,21,42,63,64,85,106,127]:
                anchor.append(dict(scan=n,tag=tag,arm=ix,**dict(zip(names,diff[ix].tolist()))))
            for basis in ['cell','region','sign']:
                blocks={'cell':[1,2,4,8,16,32,64],'region':[3,12,48,64],'sign':[21,42,64]}[basis]
                labels={'cell':['PeerUp','PeerDown','OtherUp','OtherDown','FrontUp','FrontDown','RGB'],'region':['Peer','Other','Front','RGB'],'sign':['Up','Down','RGB']}[basis]
                estimates=[];b=len(blocks)
                for i,part in enumerate(blocks):
                    phi=np.zeros(7)
                    for m in range(2**b):
                        if (m>>i)&1:continue
                        selected=sum(code for j,code in enumerate(blocks) if (m>>j)&1)
                        phi+=(diff[selected|part]-diff[selected])/(b*math.comb(b-1,bin(m).count('1')))
                    estimates.append(phi);rows.append(dict(scan=n,tag=tag,basis=basis,factor=labels[i],**dict(zip(names,phi.tolist()))))
                assert abs(sum(estimates)-diff[127]).max()<1.e-8
            for c,row in enumerate(u):
                z=row[127]-row[0];z[:3]*=-1;assoc.append(dict(scan=n,tag=tag,cam=int(raw[128*c]['camera']),**dict(zip(names,z.tolist()))))
    means=S.summaries(rows,['tag','basis','factor'],names);inter=S.summaries(anchor,['tag','arm'],names)
    dest=root/'summary';tables=dict(means=means,inter=inter,detail=rows,anchor=anchor,percam=assoc)
    for q,t in tables.items():S.compact(dest/'short',q,list(t[0]),t,7)
    S.record(dest,dict(endpoints=facts,program=P),tables)

@torch.no_grad()
def main(part):
    if part=='summary':return summary()
    assert __debug__ and part in ['even','odd']
    assert int((J/'logs/91duA.log').read_text().split()[0])+190000000+560000000<=1024000000000
    eng.setup();torch.set_num_threads(2)
    for n in list(S.DEV)[int(part=='odd')::2]:
        for task,tag in [('R75C','PointMean'),('R76A','Loose'),('R80A','Conditional'),('R83A','NativeOnly'),('R91A','Sensor')]:
            run(n,task,tag);gc.collect();torch.cuda.empty_cache()
    print('SWAPS_OK',part,flush=True)
if __name__=='__main__':main(sys.argv[1])
