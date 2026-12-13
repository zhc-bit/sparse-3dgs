"""19D2: source-aware recovery controls for the frozen, clipped geometry."""
from .r19_cut import *
from .r7_mesh import merge
def loadparts(n,src):
    d=folder('R19')/src/f'scan{n}';a=io.read(d/'sealed.json')
    v,M,t,h=masks19(n,a['source'])
    assert a['inputs']==h and a['parent']=='flat'
    def loadfile(f):
        with np.load(io.verified(d/f,a['files'][f])) as q:return {k:q[k] for k in q.files}
    pre=loadfile('base.npz');parts={k:loadfile(k+'.npz') for k in MODES}
    return v,M['flat'],t,io.sha(d/'sealed.json'),pre,parts
def metrics(data,v,pre):
    ids=data['source'];raw=to(data['vertices']).double()
    Y=raw-raw.roll(1,1);l2=(Y*Y).sum(2)
    areas=torch.linalg.norm(torch.linalg.cross(Y[:,0],Y[:,1]),dim=1)*.5e6
    expected=to(v['area'][ids]*data['frac']);assert float((areas-expected).abs().max())<1.e-7
    Q=(4.*np.sqrt(3.)*areas/l2.sum(1).mul(1.e6).clamp_min(1.e-18))
    assert Q.max()<=1.000001
    ok=((areas>=.0001)&(Q>=.01)).cpu().numpy()
    local=np.searchsorted(pre['index'],ids);assert np.array_equal(pre['index'][local],ids)
    fraction=data['stats'][local,2]
    assert not (pre['keep'][ids]).any() and not data['stats'][local,0].any()
    mask=pre['gap'][local]
    flags=dict(full=np.ones(len(ids),bool),quarter=ok&(fraction>=.25),half=ok&(fraction>=.5),
               gap=mask,gapclean=mask&ok&(fraction>=.25))
    return flags,areas.cpu().numpy(),Q.cpu().numpy()
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);t=time.monotonic();d=folder('R19')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    v,M,tag,h,pre,parts=loadparts(n,src);rows=[];files={}
    for style,data in parts.items():
        flags,area,q=metrics(data,v,pre)
        ids=data['source'];masks={}
        for root in ROOTS:
            choose=M[root+'_raw'][ids];safe=M[root+'_meet']
            assert np.array_equal(M[root+'_raw']&pre['keep'],safe)
            for rule,keep in flags.items():
                take=choose&keep;key=root+'_'+style+'_'+rule
                masks[key]=np.packbits(take)
                rows.append(dict(scan=n,root=root,mode=style,rule=rule,arm=key,original=int(safe.sum()),
                  parents=len(np.unique(ids[take])),faces=int(take.sum()),base=float(v['area'][safe].sum()),added=float(area[take].sum()),
                  tiny=int((take&(area<1.e-4)).sum()),poor=int((take&(q<.01)).sum()),minimum=float(area[take].min()) if take.any() else None))
        save19(d,style+'.npz',files,**masks)
        print('FILTER',n,style,len(masks),int((q<.01).sum()),round(time.monotonic()-t,1),flush=True)
    table(d/'recovered.csv',rows);files['recovered.csv']=io.sha(d/'recovered.csv')
    io.put(d/'sealed.json',dict(scan=n,inputs=h,parents=tag['parents'],source=src,files=files,
        code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
def recovery(n,stage='19D2'):
    p=folder('R19')/stage/f'scan{n}';a=io.read(p/'sealed.json')
    v,M,tag,h,pre,parts=loadparts(n,a['source']);assert h==a['inputs']
    base={k:compact(v['X'],v['F'][M[k+'_meet']]) for k in ROOTS}
    masks={}
    for label,data in parts.items():
        f=label+'.npz'
        with np.load(io.verified(p/f,a['files'][f])) as q:
            for k in q.files:masks[k]=np.unpackbits(q[k],count=len(data['source'])).astype(bool)
    def tail(k):
        root,style,kind=k.split('_');A=base[root]
        if style=='base':return A
        take=masks[k]
        if not take.any():return A
        X=parts[style]['vertices'][take].reshape(-1,3)
        T=np.arange(len(X),dtype='i4').reshape(-1,3)
        return merge([A,(X,T)])
    return tail,[k+'_base_none' for k in ROOTS]+list(masks),a,io.sha(p/'sealed.json')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19D2');p.add_argument('--source',default='19D1')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)
