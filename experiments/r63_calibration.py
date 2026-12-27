"""R63C. Perturb raw-to-working image registration, never any eval images."""
import sys,torch,numpy as np,gc
from pathlib import Path
from itertools import permutations
import r63_sensor as H
from r63_sensor import A,B,J,R,k,T,sha,read,parent,load,PIN,G
P=sha(Path(__file__).resolve())
OUT=J/'reports/63Calibration'/P[:12]
def test(n,ax,tag,req,d):
    if (d/'verified.json').exists():R.verify(d,req);return
    trip,w,front=B.inputs(n);src,u,c,v=parent(n,w,front)
    R.put(d/'request.json',req)
    mask=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    rel=T(mask['reliable']).bool();weak=T(mask['weak']).bool()
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.;lum=im@T([.299,.587,.114]);z=T(u['z'])
    entries=[];stamps={};rows=[]
    for t in ('Surface','Fine'):
        fixed={}
        for delta in [0.,-.25,.25]:
            ks=K.clone();ks[1,ax,2]+=delta
            pair=[]
            for width in ((17,11) if t=='Surface' else (7,5)):
                bank={};clock=A.N.sync()
                for i,j in permutations(range(3),2):
                    key=(i,j,width)
                    if key not in fixed:
                        if t=='Surface':a=H.sweep(w,ks,lum,z,i,j,width,t)[0]
                        else:a=G.sweep(0,w,ks,im,z,i,j,49,width)
                        if 1 not in (i,j):fixed[key]=a
                    else:a=fixed[key]
                    bank[i,j]=a
                for i,j in bank:G.cycle(z,bank,i,j)
                a=G.stack_33(w,bank);pair.append((a['cycle'],a['cycle_valid']))
                entries.append(dict(n=n,tag=t,axis=tag,delta=delta,width=width,sec=A.N.sync()-clock,count=int(a['cycle_valid'].sum())))
                print('SWEEP',entries[-1],flush=True)
            (v0,m0),(v1,m1)=pair
            step=torch.where(m0,v0,v1);use=m0|m1
            p=dict(cycle=step,cycle_valid=use);state,y,m,count=k.refine39(0,w,u,p,[])
            stamps[t+str(delta)]={a:k.rawsha(k.arr(b)) for a,b in dict(z=state,shift=step,keep=use).items()}
            if delta==0.:
                if t=='Surface':
                    path=H.ROOT/t/f'scan{n}';R.match(path/'verified.json',read(H.ROOT/t/'sealed.json',req['origin'])[str(n)])
                    sig=R.verify(path);f=load(path/'bank.npz')
                    assert sig['hashes']==B.sig(f)
                    for (v2,m2),width in zip(pair,['17','11']):
                        assert torch.equal(v2,T(f['d'+width])) and torch.equal(m2,T(f['m'+width]).bool())
                else:
                    p0=load(src/'stereo-U70/measurement.npz')
                    assert torch.equal(v0,T(p0['d'])) and torch.equal(m0,T(p0['valid']).bool())
                old=state;oldstep=step;orig=use
                continue
            same=orig&use;absd=(step-oldstep).abs()
            inc=(state.double()-old.double()).abs()*1000.
            row=dict(scan=n,tag=t,axis=tag,delta=delta,base=int(orig.sum()),same=int(same.sum()),
                 gain=int((use&~orig).sum()),lost=int((orig&~use).sum()),move=float(absd[same].double().mean()),
                 solver=float(inc.mean()),reliable=float(inc[rel].mean()),weak=float(inc[weak].mean()),
                 neither=float(inc[~(orig|use)].mean()),above1=float((inc>1.).double().mean()*100.),peak=float(inc.max()))
            assert row['base']==row['lost']+row['same']
            rows.append(row);print('CALIBRATE',row,flush=True)
    R.table(d/'pairs.csv',entries);R.table(d/'effect.csv',rows);R.put(d/'hashes.json',stamps)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def run(tag):
    assert __debug__ and tag in ['X','Y'] and H.P=='ef637432d3f31dacb5fe6c3359c44f9f4a90b1c26779af9aed12e03881b1bb0f'
    path=J/'logs/63limitC.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+400000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    lock=sha(H.ROOT/'Surface'/'sealed.json');out=OUT/tag
    for n in A.DEV:
        test(n,int(tag=='Y'),tag,dict(program=P,sensor=H.P,axis=tag,scan=n,pin=PIN,origin=lock),out/f'scan{n}')
        gc.collect();torch.cuda.empty_cache()
    q=out/'sealed.json';R.put(q,{str(n):sha(out/f'scan{n}/verified.json') for n in A.DEV})
    print('SEALED',tag,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
