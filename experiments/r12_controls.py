"""R12D2. Image controls. Reuse an identical path and frame pair with the same parent/geometry."""
from .r12_reader import *
from .r12_reader import build_record
POLICIES=['score','left','area','cover','common','baseline','usable_baseline','oldscore']
def run(n,stage):
    start=time.monotonic()
    d=folder('R12')/'12D2'/stage/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    pool,paths,h=eligible(n,stage)
    files={}
    if pool:
        u=trunk if stage=='long' else stub
        s=(load if stage=='long' else load_short)(n,d)
        name='flat' if stage=='long' else 'flat_short'
        ref=u.prior10(n,'10B',['direct',name]);ref['flat']=ref[name]
        lab=u.end_table(n,ref,s.mesh,s.maps)
        keys={(w,int(k[0])):k for w,L in u.SIZES for k in u.chunks(lab,w)}
    for task,checks,pp in pool:
        ix=task['ix'];where=d/f'task{ix}';where.mkdir(exist_ok=True)
        k=keys[task['w'],task['first']];z=u.item(lab,k,task['L'],s.verts,s.maps)
        z['faces']=u.topology(task['w'],task['L'],task['direction'])
        selection,possible=paths[ix];cache={};links={}
        for policy in POLICIES:
            r=selection[policy];key=tuple(r[k] for k in ('name','start','first','last'))
            if key not in cache:
                if policy=='score':
                    base=folder('R12')/'12D'/stage/f'scan{n}'
                    item=base/f'task{ix}'
                    ref=io.read(base/'sealed.json')['files'][str(ix)]
                    io.verified(item/'verified.json',ref)
                else:
                    item=where/policy;item.mkdir(exist_ok=True)
                    build_record(n,s,task,checks,pp,z,item,{'score':r},possible)
                rec=io.read(item/'verified.json')
                io.verified(item/'results.csv',rec['scores'])
                io.verified(item/'images.npz',rec['images'])
                assert rec['name']==r['name'] and rec['frames']==list(map(lambda x:int(float(x)),key[-2:]))
                cache[key]=dict(path=str(item),sha=io.sha(item/'verified.json'),original=policy)
            links[policy]=cache[key]
        v.write(where/'verified.json',dict(links=links,policies=selection,possible=possible))
        print('DISTINCT',stage,n,ix,len(cache),flush=True)
        files[str(ix)]=io.sha(where/'verified.json')
    v.write(d/'sealed.json',dict(scan=n,stage=stage,files=files,source=h,code=io.sha(Path(__file__)),
        peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start))
    print('DONE',n,stage,len(pool),time.monotonic()-start,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    a.add_argument('--parent',choices=['short','long'],required=True)
    cv2.setNumThreads(1);torch.set_num_threads(2)
    p=a.parse_args()
    for n in p.scan:run(n,p.parent)

