"""30B3. Finish all other pre-frozen combinations while retaining the paired scorer.
One input-derived 3D task may occur on several routes, never count such repeats as independent.
"""
from .r30_score import *
from . import r30_score as engine
def load30(src,n,kind):
    assert kind=='local' and n in (37,40,106)
    q=read(src/'sealed.json');assert sha(src/'tasks.csv')==q['files']['tasks.csv']
    items=[x for x in csv.DictReader(open(src/'tasks.csv')) if x['focus']=='0']
    assert len(items)=={37:3,40:12,106:4}[n]
    z=[];seen=set();routes={}
    for x in items:
        i,j=int(x['route']),int(x['task'])
        assert (i,j) not in seen;seen.add((i,j))
        if i not in routes:routes[i]=data(src,q,f'route{i}.npz')
        a=routes[i]
        assert digest(a['reference'])==q['reference']
        b=data(src,q,f'task{i}_{j}.npz')
        keys=('empty','add','near','far','texture','texnear','texfar','paint','blink')
        rgb={k:b['v_'+('texadd' if k=='texture' else k)] for k in keys}
        z.append(dict(id='r'+str(i)+'j'+str(j),route=i,task=j,data=a,movies=keys,conds=('ask','opposite','still'),
            rgb=rgb,mask=b['mask']))
    return z
def run(n,out,kind):
    start=time.monotonic();root=scoped(Path(os.environ['R30']));r1=scoped(Path(os.environ['R1']))
    assert Path.cwd().resolve().is_relative_to(root) and out.isalnum()
    src=root/'30B0'/f'scan{n}';d=root/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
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
    p.add_argument('--out',required=True);p.add_argument('--kind',choices=['motion','local'],required=True);a=p.parse_args()
    for n in a.scan:run(n,a.out,a.kind)
