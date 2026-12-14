"""R37B. Commit a budgeted subset of new primitives with source safety and parallax."""
from .r37_state import *
from .r37_game import choose37, RULES
from . import r37_game, r35_cap
from .r35_cap import PROGRAM35,bound35
from torch.nn.functional import normalize
def pack37(w,L,selection):
    k={};X=L[0].double();proxy=proxy36(w,L[0])
    f=float(np.mean(w['K'][:,(0,1),(0,1)]))
    for key,pos in selection.items():
        ix=T(pos,torch.long)
        k[key]=dict(ix=ix,layer=take35(L,ix),weight=X.new_ones(4,len(ix),dtype=torch.float32))
    return dict(x=X,proxy=proxy,bank=k,f=f)
def live37(ctx,e):
    C=origin36(e);ux=normalize(ctx['x']-C,dim=-1);uy=normalize(ctx['proxy']-C,dim=-1)
    d=(uy-ux).norm(dim=-1).amin(0)
    q=curve36(2.*ctx['f']*torch.asin((.5*d).clamp_max(1.)),1.)
    out=dict(layers={},weight={},mode={})
    for k,u in ctx['bank'].items():
        a=u['weight'][0].double()
        out['layers'][k]=u['layer'];out['mode'][k]=k
        out['weight'][k]=(a+(1.-a)*q[u['ix']]).float().clamp(0,1)
    return out

def restore37(n,ns,src):
    d,q,h=receipt37(n,src)
    assert q['lock']==freeze37(list(q['lock']),ns) and not q['violations']
    w,M,L,ann=candidates37(n,ns);z=get37(n,src,'decision')
    rules=q['arms'][1:]
    ctx=pack37(w,L,{k:z[k] for k in rules})
    for k,v in ctx['bank'].items():
        v['weight'][0]=T(z['w_'+k])
        assert np.array_equal(z['id_'+k],cpu35(ann['id'][v['ix']]))
        assert q['identity'][k]==digest((*v['layer'],v['weight'][0]))
    return w,M,ctx,q

def commit37(n,ns,tag,src,lock,ratio,w,M,L,ann,selected,tic,extra,script):
    d=out37(n,tag);files={};rules=list(selected)
    ctx=pack37(w,L,selected);rows=[];checks=[];summary=[];payload={};identity={}
    dev=Device(d,PROGRAM35,('collect','budgets','levy35'))
    t0=time.monotonic()
    for scale,v,k,e,h,b in cameras36(n,w):
        cam=calibration(k,e,h,b);G=query(cam,M)
        for key,u in ctx['bank'].items():
            A=u['layer'];x=u['weight']
            a=bound35(dev,G,A,A,k,e,h,b,x)[0]
            a.update(scan=n,arm=key,lattice=scale,view=v,mass=float(x[0].double().sum()))
            rows.append(a)
        table(d/'budgets.csv',rows)
        print('SOLVE37',n,scale,v,round(time.monotonic()-tic,3),flush=True)
    t1=time.monotonic()
    for key,u in ctx['bank'].items():
        a=u['weight'][0];ids=ann['id'][u['ix']]
        payload[key]=cpu35(u['ix']);payload['id_'+key]=cpu35(ids);payload['w_'+key]=cpu35(a)
        assert (a>=0.).all() and (a<=1.).all() and torch.isfinite(a).all()
        assert len(a)==(3*H*W//ratio)==len(torch.unique(ids))
        identity[key]=digest((*u['layer'],a))
        summary.append(dict(scan=n,arm=key,picked=len(a),mass=float(a.double().sum()),
            live=int((a*.86>=1./255.).sum()),strong=int((a*.86>=.5).sum()),
            local=int(ann['local'][u['ix']].sum()),length=float(ann['length'][u['ix']].float().mean())))
    archive(d,files,'decision',**payload)
    table(d/'summary.csv',summary)
    for scale,v,k,e,h,b in cameras36(n,w):
        cam=calibration(k,e,h,b);G=query(cam,M);ref=read36(cam,G);bank=live37(ctx,e)
        for key in rules:
            assert torch.equal(bank['weight'][key],ctx['bank'][key]['weight'][0])
            E=effect36(ref,read36(cam,compose36(G,layer36(bank,key))))
            bad=E['hit'] or E['depth'] or max(E['rgb'],E['alpha'])>.01+2.e-4/.14+1.e-5
            checks.append(dict(scan=n,arm=key,view=v,lattice=scale,strict=1,bad=int(bool(bad)),**E))
        table(d/'safety.csv',checks)
    arms=['Parent']+rules
    acc={k:not any(x['bad'] and x['arm']==k for x in checks) for k in arms}
    violations=sum(not v for v in acc.values())
    print('CHECK37',n,acc,flush=True)
    finish37(n,tag,d,files,script,tic,arms=arms,src=src,lock=lock,type='commit',accepted=acc,
        ratio=ratio,strict=rules,identity=identity,violations=violations,device=dev.sha,
        proof=io.sha(Path(r35_cap.__file__)),solve=t1-t0,guard=time.monotonic()-t1,**extra)
@torch.no_grad()
def run37(n,ns,tag,src,lock,ratio):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved37(n,tag,lock,['Parent']+RULES):return
    q=receipt37(n,src)[1]
    assert q['lock']==freeze37([pool37(ns),trunk36(ns)],ns)
    assert q['code']==io.sha(Path(r37_game.__file__)) and q['type']=='estimate'
    w,M,L,ann=candidates37(n,ns);a=get37(n,src,'score')
    assert np.array_equal(cpu35(ann['id']),a['id'])
    selected=choose37(n,a,3*H*W//ratio)
    commit37(n,ns,tag,src,lock,ratio,w,M,L,ann,selected,tic,dict(scoring=q['code']),__file__)
if __name__=='__main__':
    a,ns=args37(['src','ratio']);assert int(a.ratio) in (20,40)
    lock=freeze37([a.src,pool37(ns)],ns)
    for n in a.scan:run37(n,ns,a.out,a.src,lock,int(a.ratio))
