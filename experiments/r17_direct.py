"""R17 direct scoring. Rebuild precisely the selected triangle set before casting."""
from .r17_evaluate import *
from .r7_mesh import merge
from .r9_connect import compact
from .r11_layers import hits

def new_scene(src,tag,mask):
    cursor=0;blocks=[]
    for rec in tag['splits']:
        sel=mask[cursor:cursor+rec['faces']];cursor+=rec['faces']
        if not sel.any():continue
        file=rec['name']+'.npz'
        with np.load(io.verified(src/file,tag['files'][file])) as z:
            x=z['X'];f=z['F'][sel]
        blocks.append(compact(x,f))
    assert cursor==len(mask)
    return merge(blocks)
def score_groups(n,R,Y,weak,Z):
    xyz=R[:,:3]+R[:,3:]*Y[:,None]*.001
    groups,checks=classify(n,xyz)
    sets={k:groups[k] for k in ['all','crop_visible','new_visible','full_occ','uncertain','full_out','robust_all3']}
    sets.update(missed=~np.isfinite(Z),late=np.isfinite(Z)&(Z>Y+20),correct=abs(Z-Y)<=20,weak=weak)
    return sets,checks
def cleanref(n,par):
    ref,h=references(n,par)
    for k in ('x_pair_mix','x_raw_one'):ref[k]=np.where(np.isfinite(ref[k]),ref[k],np.inf)
    return ref,h
def capscore(n,arm,D,A,Y):
    x=torch.minimum(D,A);error=(x-Y).abs();base=(A-Y).abs();old=torch.isfinite(A)
    out=dict(scan=n,arm=arm)
    for r in [5,20,50,100,200]:
        e=error.clamp_max(r);g=base.clamp_max(r)-e
        out[f'L{r}']=float(e.mean());out[f'gain{r}']=float(g.mean())
        out[f'old{r}']=float(torch.where(old,g,0.).mean())
        out[f'miss{r}']=float(torch.where(~old,g,0.).mean())
    return out

@torch.no_grad()
def run(n,source,previous,destination):
    t=time.monotonic();torch.set_num_threads(2)
    d=folder('R17')/destination/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    src,tag,M=select(n,source)
    train,inputz=evidence(n,tag['source']);ref,sha=cleanref(n,tag['parent'])
    test,Y,weak,_,held=rays(n);Y=Y.astype(float);Z=ref['x_pair_mix']
    np.testing.assert_array_equal(ref['gt'],Y)
    R=np.vstack([test,train]);N=len(Y)
    sets,checks=score_groups(n,test,Y,weak,Z)
    keys=[k for k in M if source!='17B2' or k in ('real','request','cautious','agree','demand','net','tilt','stable')]
    old=d.parent.parent/previous/d.name
    if previous!='none':
        prior=io.read(old/'sealed.json');assert prior['source']==io.sha(src/'sealed.json')
        with np.load(io.verified(old/'hits.npz',prior['files']['hits.npz'])) as f:legacy={k:f[k] for k in keys}
    mass={'parent':0.};values={'parent':np.full(len(R),np.inf)};rows=[];clips=[]
    root=to(Z);truth=to(Y);files={}
    for k in keys:
        if not M[k].any():
            arr=np.full(len(R),np.inf);mass[k]=0.
        else:
            x,f=new_scene(src,tag,M[k]);S=scene(x,f);arr=cast(S,R)[0];del S
            arr=np.where(np.isfinite(arr),arr,np.inf)
            area=0.
            for ii in range(0,len(f),500000):
                a=to(x[f[ii:ii+500000]]).double()
                area+=float(torch.linalg.norm(torch.linalg.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),dim=1).sum()*.5e6)
            mass[k]=area
            assert len(f)==M[k].sum()
            del x,f
        values[k]=arr;A=to(arr[:N])
        q=capscore(n,k,A,root,truth);clips.append(q)
        rec=dict(scan=n,arm=k,count=len(A),faces=int(M[k].sum()),area=mass[k])
        if previous!='none':
            B=to(legacy[k]);ok=torch.isfinite(A)&torch.isfinite(B);changed=torch.isfinite(A)!=torch.isfinite(B)
            C=torch.minimum(A,root);base=torch.minimum(B,root)
            diff=(C-truth).abs().clamp_max(200)-(base-truth).abs().clamp_max(200)
            rec.update(mismatch=int(changed.sum()),different=int((ok&((A-B).abs()>.1)).sum()),actual=int((diff.abs()>.1).sum()),delta=float(diff.mean()))
        rows.append(rec)
        table(d/'direct.csv',rows);table(d/'caps.csv',clips)
        io.npz_atomic(d/(k+'.npz'),depth=arr)
        files[k+'.npz']=io.sha(d/(k+'.npz'))
        print('DIRECT',n,k,rec.get('mismatch'),rec.get('different'),rec.get('actual'),round(q['L200'],6),round(time.monotonic()-t,2),flush=True)
    scores,parts=report(n,values,ref,Y,weak,inputz,mass,sets)
    table(d/'metrics.csv',scores);table(d/'regions.csv',parts)
    files.update({k:io.sha(d/k) for k in ['direct.csv','caps.csv','metrics.csv','regions.csv']})
    io.put(d/'sealed.json',dict(scan=n,parent=tag['parent'],selection=source,prior=previous,arms=keys,files=files,
             source=io.sha(src/'sealed.json'),reference=sha,checks=checks,rays=held,code=io.sha(Path(__file__)),seconds=time.monotonic()-t,
             peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),sum(a.get('actual',0) for a in rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a.add_argument('--source',default='17C1');a.add_argument('--prior',default='17C2');a.add_argument('--out',default='17C3')
    args=a.parse_args()
    for n in args.scan:run(n,args.source,args.prior,args.out)
