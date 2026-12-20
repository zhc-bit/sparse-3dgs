"""44G12-M. Both pipelines use the same post-render operator. Only the model and source files are read."""
from . import r44_mipband as D, r44_mipmatch as M
from .r44_mipband import P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES
import sys
KMODEL={"bonsai5":"b7923d7297ead2f423f580e018cfa3d7d2af57f2d6aafbb207a25f21161c2abd","garden5":"276c6725e7cbdb28763aae3a761da1780ec3faf9aaf5b4a606702bff7393693b","bonsai3":"4a1eb8a8a8edf47c8a508fe27259b4d429d930f1bd0722be015c27b58c16b848","garden3":"80d5c7603c77f71b5988f461aa59cbeba5e24fbe5f10c347c2aed2e50ecc7da1"}
PARENT={"bonsai5":"5304ececed999e61def8e7981848c1cc8ed9ae6550f49c549de15b29044cd0de","garden5":"7541c3aa87d2a6192a14dd5190485b00567dd0a7432e96a2d767a11ec7775e47","bonsai3":"58d461eb8e8a1e4eef5bc48cc8f57c3e4cd2c550c3667bccbc01ae2bc0fe7995","garden3":"35e9d702f1cdaeb25440adc8d13d384318d831d52147a2305aae416a5654fe27"}
METHODS=('Raw','Cond','Only','Mean','Both')
def load(sc,h):
    root=M.path(sc);rec.match(root/'verified.json',h)
    doc=rec.verify(root)
    pin,meta,geo,draw=P.model(sc,KMODEL[sc+str(N)])
    m=doc['request'];assert m['upstream']==M.up.OFFICIAL_SHA and m['lock']==pin and m['scene']==sc
    src=P.base()/'input'/sc;rec.match(src/'verified.json',m['source'])
    assert rec.verify(src)['request']['train']==meta['train']
    sys.path.insert(0,str(M.REPO/'2d-gaussian-splatting'))
    import gaussian_renderer
    assert M.REPO in Path(gaussian_renderer.__file__).resolve().parents
    cfg=B.model_config(root/'model/cfg_args')
    assert cfg.sh_degree==3 and not cfg.white_background
    pc=gaussian_renderer.GaussianModel(3);pc.load_ply(str(root/'model'/M.PLY))
    assert len(pc.get_xyz)==doc['vertices'] and pc.active_sh_degree==3 and pc.use_mip_filter
    a=P.root(sc,'band2');rec.match(a/'verified.json',PARENT[sc+str(N)])
    r=rec.verify(a)['request'];f=D.previous(sc,r['prior'],r['pin'])
    assert rec.verify(f[3])['request']['source']==pin
    old=f[-1];cert=H.U.table(a/'sealed.csv')
    mu=D.X.color_prior(sc,pin)
    assert np.array_equal(mu,np.array(f[1]['mu'],'f4'))
    return pc,geo,draw,meta,P.record(sc,pin),old,cert,mu
def options(raw,a,mu):
    assert raw.ndim==3 and raw.shape[:2]==a.shape and raw.shape[-1]==3
    assert torch.isfinite(raw).all() and torch.isfinite(a).all() and a.min()>=0 and a.max()<=1.00001
    zero=a==0.;cond=(a>0.)&(a<.5);orig=raw.clamp(0.,1.).contiguous()
    assert (orig[zero]==0.).all()
    x=orig.clone()
    x[cond]=(raw[cond]/a[cond][:,None].clamp_min(1.e-8)).clamp(0.,1.)
    z=sh.numpy(zero);y=sh.numpy(x);v=sh.numpy(orig);avg=y.copy();avg[z]=mu
    l=D.low(v,z,mu)['smooth'];b=D.low(y,z,mu)['smooth']
    one=v.copy();one[z]=l
    both=y.copy();both[z]=b
    arm=dict(Raw=v,Cond=y,Only=one,Mean=avg,Both=both)
    assert tuple(arm)==METHODS
    assert np.array_equal(one[~z],v[~z]) and np.array_equal(both[~z],y[~z])
    assert torch.equal(x[a>=.5],orig[a>=.5])
    assert all(np.isfinite(t).all() and t.dtype==np.float32 for t in arm.values())
    return arm,z,sh.numpy(cond),sh.numpy(a)
def draw(state,j):
    pc,geo,run,meta,cams,old,cert,mu=state
    cam,hw=cams[j];h,w=hw;k,e=B.camera(cam,w,h)
    raw,a=B.draw('M0',pc,k,e,w,h);m=options(raw,a,mu)
    _,b=H.direct(geo,run,k,Q.invert_unit(e,meta['unit']),h,w)
    data=options(b['rgb'],b['alpha'],mu)
    assert cam['idx']==int(old[j]['idx'])==int(cert[j]['idx'])
    assert B.sha(data[0]['Raw'])==old[j]['rgb'] and B.sha(data[3])==old[j]['attenuation']
    assert int(data[1].sum())==int(old[j]['zero'])
    # MAtCha and K each use their own alpha, and exactly the same thresholds.
    pred={'M0':m,'K':data}
    row=dict(index=j,idx=cam['idx'],H=h,W=w,shared=int((m[1]&data[1]).sum()),
         lowDelta=int(data[2].sum())-int(old[j]['countCond']),pc=len(pc.get_xyz),gs=len(geo['xyz']))
    for label,(arms,z,c,opacity) in pred.items():
        row[label+'zero']=int(z.sum());row[label+'query']=int(c.sum())
        row[label+'alpha']=B.sha(opacity)
        row.update({label+key:B.sha(x) for key,x in arms.items()})
    row['sameCond']=int(row['KCond']==old[j]['shaCond'])
    row['sameFill']=int(B.sha(data[0]['Both'][data[1]])==cert[j]['Low'])
    return row,pred
def proof(sc,h,tag):
    return dict(scene=sc,inputs=N,tag=tag,m0=h,k=KMODEL[sc+str(N)],parent=PARENT[sc+str(N)],modes=list(METHODS),
                code={Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,B.__file__,P.__file__,M.__file__,D.__file__,H.__file__)})
@torch.no_grad()
def main(sc,h,tag):
    T.setup();d=P.root(sc,tag);req=proof(sc,h,tag)
    if not (d/'verified.json').exists():
        rec.put(d/'request.json',req);state=load(sc,h);st=time.monotonic();torch.cuda.reset_peak_memory_stats();rows=[]
        for j in range(10):
            row,pred=draw(state,j);rows.append(row)
            print('COMMON',sc,N,j,row['M0zero'],row['Kzero'],row['lowDelta'],row['sameCond'],row['sameFill'],flush=True)
            del pred;gc.collect()
        rec.table(d/'sealed.csv',rows)
        rec.seal(d,req,[d/'request.json',d/'sealed.csv'],seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('COMMON_PIN',sc,N,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',choices=SCENES);p.add_argument('lock')
    p.add_argument('--tag',default='common1')
    a=p.parse_args();assert __debug__;main(a.scene,a.lock,a.tag)
