"""30B10. Camera-conditioned scoring of the geometry x colour challenge, without any sampling."""
from .r30_score import *
from . import r30_score as engine
def load30(src,n,kind):
    assert kind=='whole'
    q=read(src/'sealed.json');groups=[]
    cols=[k+str(i) for k in q['geometry'] for i in range(len(q['colours']))]
    assert set(cols)==set(q['states']) and len(cols)==12
    for i in dict.fromkeys(q['routes'].values()):
        if not i:continue
        a=data(src,q,f'route{i}.npz')
        assert digest(a['reference'])==q['reference']
        rgb={k:a['v_'+k] for k in cols}
        groups.append(dict(id='r'+str(i),data=a,movies=cols,conds=('ask','opposite','still'),rgb=rgb,
                   route=i,task=-2,mask=a['mask']))
    return groups
def run(n,out,kind):
    start=time.monotonic();root=scoped(Path(os.environ['R30']));r1=scoped(Path(os.environ['R1']))
    assert Path.cwd().resolve().is_relative_to(root) and out.isalnum()
    src=root/'30B9'/f'scan{n}';d=root/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    samples=load30(src,n,kind)
    a=samples[0]['data'];info=dict(scan=n,kind=kind,code=sha(Path(__file__)),engine=sha(Path(engine.__file__)),input=sha(src/'sealed.json'),adapter=sha(Path(cami.__file__)),
               commit=cami.COMMIT,text=cami.PROMPT,seeds=SEEDS,steps=STEPS)
    repo=scoped(r1/'external/CamI2V');ckpt=scoped(r1/'models/256_cami2v.pt')
    meta={};cami._verify(repo,ckpt,meta)
    info['checkpoint']=meta['checkpoint_sha256']
    info['implementation']={k:sha(repo/k) for k in ['lvdm/models/ddpm3d.py','lvdm/models/samplers/ddim.py','CameraControl/base/base.py','CameraControl/CamI2V/cami2v.py']}
    print('BEGIN',n,kind,len(samples),info['commit'],info['checkpoint'],flush=True)
    put(d/'intent.json',info)
    def task(torch,model,batch,scale,output):
        return curriculum(torch,model,batch,scale,output,d,samples,n,info,kind)
    with patch.object(cami,'_sample',task):
        summary=cami._infer(repo,ckpt,a['reference'],a['K'],a['C_ask'],SEEDS[0],1.,d,meta)
    put(d/'sealed.json',dict(**info,**summary,elapsed=time.monotonic()-start,execution=meta))
    print('DONE',n,kind,summary['rows'],round(time.monotonic()-start,1),meta['peak_allocated_bytes'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=[24,37,40,106],required=True)
    p.add_argument('--out',required=True);p.add_argument('--kind',choices=['whole'],required=True);a=p.parse_args()
    for n in a.scan:run(n,a.out,a.kind)
