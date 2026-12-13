"""15C. Audit a frozen 14B1 point-pair grid against scans without publishing voxel labels."""
from .r15_support import *
from .r14_field import inputs
from .r6_weak_fast import domain
@torch.no_grad()
def run(n):
    t=time.monotonic();torch.set_num_threads(2)
    d=folder('R15')/'15C2'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    src=folder('R14')/'14B1'/f'scan{n}';s=io.read(src/'sealed.json')
    views,obs0,box,V,origin=inputs(n)
    assert v.clean(origin)==s['origin']
    obs,plane,cloud,refs,sig=loadref(n);engine=Engine('cuda',d)
    rows=[];err=[]
    for c in IDS:
        p=src/f'cam{c}';h=io.read(io.verified(p/'verified.json',s['files'][str(c)]))
        with np.load(io.verified(p/'field.npz',h['field'])) as a:
            rec=a['records'];planes=a['depth']
        ray=io.raw_rays(views[c],np.indices((256,256))[::-1].reshape(2,-1).T)
        pix=rec[:,0]%65536;l=rec[:,0]//65536
        P=ray[pix,:3]+ray[pix,3:]*planes[l,None]
        Q=(np.stack([P,P+.020*ray[pix,3:]])*1000.).reshape(-1,3)
        z=engine.fit(cloud).kneighbors(Q,1,True)[0][:,0]
        if c==IDS[0]:
            sub=np.linspace(0,len(z)-1,min(4096,len(z)),dtype=int)
            err.append(float(abs(cKDTree(cloud).query(Q[sub])[0]-z[sub]).max()))
            assert err[-1]<1.e-7
        blocks=[]
        for j in range(0,len(Q),262144):
            x=Q[j:j+262144];valid=np.logical_and(*domain(x,obs,plane))
            a=strata(T(x),refs)
            blocks.append(np.stack([valid,a['robust'].cpu().numpy(),a['hidden'].cpu().numpy(),a['front'].cpu().numpy(),a['seen'].cpu().numpy()],0))
        ok,rob,hid,front,seen=np.concatenate(blocks,1).reshape(5,2,-1)
        z=z.reshape(2,-1)
        assert len(pix)==h['counts']['mesh_motion']
        old=rec[:,1]>0;agree=old&(rec[:,3]>=3);motion=old&(rec[:,3]==4)
        levels=dict(mesh=rec[:,3]>=2,parents=old,both=agree,motion=motion,all3=motion&(rec[:,2]>0))
        assert int(motion.sum())==h['counts']['discriminate']
        for gate,g in levels.items():
            match=ok&(z<=5)
            markers=dict(all=np.ones(len(g),bool),either=ok.any(0),both=ok.all(0),E5=match[0],B5=match[1],
              near=match.any(0),supported=(match&hid).any(0),robust=(match&rob).any(0),front=front.any(0),measured=seen.any(0),
              dual_hidden=ok.all(0)&hid.all(0),exclusive=ok.all(0)&rob.all(0)&(match.sum(0)==1),
              exclusive10=ok.all(0)&rob.all(0)&(z.min(0)<=5)&(z.max(0)>10),
              robustE=match[0]&rob[0],robustB=match[1]&rob[1],covered3=rob.all(0))
            lines={}
            for label,take in markers.items():
                keep=g&take
                lines[label]=int(keep.sum())
                lines[label+'_px']=int(np.count_nonzero(np.bincount(pix[keep],minlength=65536)))
            rows.append(dict(scan=n,view=c,gate=gate,**lines))
        table(d/'cells.csv',rows)
        print('CAM',n,c,len(pix),int(motion.sum()),rows[-1]['robust'],round(time.monotonic()-t,1),flush=True)
    for gate in levels:
        print('GRID',n,gate,*[sum(q[k] for q in rows if q['gate']==gate) for k in ['all','either','both','near','robust','robust_px','exclusive','exclusive10','exclusive10_px']],flush=True)
    v.write(d/'sealed.json',dict(scan=n,source=io.sha(src/'sealed.json'),truth=sig,cpu=err,files={k:io.sha(d/k) for k in ['cells.csv','knn-cost.json']},
       code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    for n in parser.parse_args().scan:run(n)
