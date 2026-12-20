"""G8. Pixel routing from native K and its real 3-view extension. No target data or labels."""
from . import r44_dose as U,r44_realcap as D
from .r44_dose import G,T,A,rec,R,np,sh,torch,Path,gc,argparse,DEV
from .r44_realcap import B,L,rk
CAP='9e831957a78106f04b4ed4e8225b6b1d5568036694f821d438ab3998ec9b56b2'
IDS=(1,2,9,10,11,12,14,15,23,24,26,27,29,30,31,32,33,34,35,41,45)
POLICIES=('R','E','B','RB','BR','EB','BE')
def base(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(44)/'results/44G-route'/tag)
def freeze_refs(n):
    a,h=T.CASES['dev'];m=T.base('dev');p=G.root(a)/'freeze'/f'scan{n}'
    rec.match(p/'verified.json',m['pins'][str(n)]);rec.verify(p)
    return {int(r['camera']):r for r in A.table(p/'sealed.csv')}
def init(n,tag):
    src,rows=U.original('dev',n);auth=freeze_refs(n)
    ctx=D.context(n,'route'+tag);reg=D.book('fullcap1',CAP)
    layer=D.load(n,'Mid',reg,ctx)
    views=G.camera(n,'dev')
    assert set(views)==set(rows)==set(auth)==set(IDS)|{42,43,46,47}
    return src,rows,auth,ctx,layer,views
def simulate(ctx,b,v):
    c,g=R.forward(ctx.X.obj,v)
    return B.render(v,c,B.combine(g,b,B.weights(b,v,('Local',))['Local']))
def flow(n,i,store):
    src,rows,auth,ctx,b,views=store;v=views[i]
    assert i in IDS and i not in rec.INPUTS
    k=R.render(ctx.X.obj,v)
    assert all(R.digest(x)==auth[i][key] for key,x in k.items())
    mid=simulate(ctx,b,v)
    a=T.load(src/f'v{i:02d}.npz');assert R.L.digest(a)==rows[i]['inputs']
    dev=k['z'].device;to=lambda x:torch.as_tensor(x,device=dev)
    px=to(a['index']).long()
    miss=k['id']<0;alpha=k['alpha']
    assert torch.equal(miss,k['z']<=0.) and torch.equal(mid['id']<0,mid['z']<=0.)
    assert torch.equal(k['rgb'].reshape(-1,3)[px],to(a['before']))
    assert torch.equal(alpha.flatten()[px],to(a['alpha']))
    assert torch.all(miss.flatten()[px]) and torch.all(alpha.flatten()[px]>0.)
    assert torch.all(alpha[miss]<.5)
    attempted=miss&(alpha>0.)
    r=torch.zeros_like(miss);r.view(-1)[px]=True
    assert int(attempted.sum()-r.sum())==int(auth[i]['fail'])
    e=torch.zeros_like(miss);e.view(-1)[px[to(a['entry']).bool()]]=True
    assert int(e.sum())==int(rows[i]['quota'])
    y=miss&(mid['id']>=0)
    route={'R':r.byte(),'E':e.byte(),'B':2*y.byte()}
    for key in POLICIES[3:]:
        m,o=[route[j] for j in key];route[key]=torch.where(m>0,m,o)
    assert torch.equal(route['EB']>0,route['BE']>0) and torch.equal(route['RB']>0,route['BR']>0)
    inside=miss&(alpha<=0.);black=k['rgb'].amax(-1)<=1./255.
    z=torch.zeros_like(k['z']);z.view(-1)[px]=to(a['z']).to(z.dtype)
    rgb=k['rgb'].clone().contiguous();rgb.view(-1,3)[px]=to(a['after']).to(rgb.dtype)
    assert torch.all(z[r]>0.) and torch.all((~miss)|attempted|inside)
    row=dict(scan=n,camera=i,total=miss.numel(),null=int(miss.sum()),noalpha=int(inside.sum()),low=int(attempted.sum()),
             black=int(black.sum()),blackmiss=int((black&miss).sum()),candidate=len(px),entry=int(e.sum()),
             B=int(y.sum()),both=int((r&y).sum()),bothEntry=int((e&y).sum()),inputs=rows[i]['inputs'],
             order=R.digest(torch.stack(list(route.values()))),Rz=R.digest(z),Rrgb=R.digest(rgb))
    assert row['null']==row['low']+row['noalpha']
    for key,f in [('Full',k),('Mid',mid)]:
        for field,tensor in f.items():row[key+field]=R.digest(tensor)
    return row,(k,mid,dict(z=z,rgb=rgb),miss,black,route)
@torch.no_grad()
def run(t):
    req=dict(tag=t,cameras=list(IDS),methods=list(POLICIES),cap=CAP,rank=U.CASES['dev'][1],
        **R.meta(__file__,D.__file__,B.__file__,U.__file__,G.__file__,T.__file__))
    p=base(t)/'sealed';rows=[];start=R.now()
    if not (p/'verified.json').exists():
        for n in DEV:
            state=init(n,t)
            for i in IDS:
                row,_=flow(n,i,state);rows.append(row)
            del state,_;gc.collect();torch.cuda.empty_cache()
            print('ROUTE_FIXED',n,len(rows),sum(v['both'] for v in rows if v['scan']==n),flush=True)
        assert len(rows)==len(IDS)*len(DEV)
        rec.table(p/'readout.csv',rows);rec.seal(p,req,[p/'readout.csv'],seconds=R.now()-start)
    rec.verify(p,req);print('ROUTE_SEAL',rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag')
    a=p.parse_args();assert __debug__;R.setup();R.renderer.check_id();run(a.tag)
