"""D6a post hoc: attribute actual previously missing ray events and unique STL risk.
Read only the sealed extra-view assessment. Nothing here selects an action.
"""
from . import r44_rgbdiag as U,r44_capread as F,r44_parallax as X
from .r44_rgbdiag import H,V,J,rec,R,rk,L,I,DEV,sh,task,B,Path,np,torch,argparse,gc,P
CENTER='d98e909f25e9e1fcf23952c98402c319370a625bc52604ee26aa4c127a7233e3'
TEST={"Native":"083c62d496bb0d51419c46b7a9c6074e5acbd10262eb79e90c79b625a85df169","NoPose":"459824f64909fc0942565c15c47a8170de9273a89ba4d44922c34efc4bd661aa","Swapped":"40d2a3e7f3b5904e323d0eac818f86b018a382b47596727813a5e7da77cd7512"}
PHOTO='ebc4719db89846632f094dc38039aefa5e1ae3d81c05dfc33e2206f5ab21bc67'
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-rayAudit'/t)
def read(path,h):
    rec.match(path/'verified.json',h);return rec.verify(path)
def locate(index,ids):
    pos=np.searchsorted(index,ids)
    assert np.array_equal(index[pos],ids)
    return pos
def scene(d,k,n,mode,cams,c,aux):
    path=d/k;pieces=[]
    for j,m in enumerate(c['cameras']):
        loc=path/f'v{m:02d}/events.npz'
        ev=rk.arr(loc);act=ev['action'];new=act>=0
        assert int(ev['camera'][0])==m and int(ev['width'][0])==1600
        assert (ev['previous']<0).all() and np.array_equal(ev['task']>=0,new)
        if not len(act):continue
        px=ev['pixel'];xy=np.column_stack((px%1600,px//1600));z=ev['z_trial'].astype('f8')
        gt=ev['measured'].astype('f8')
        ix=locate(c['row'],act[new])
        assert c[mode][ix].all() and np.array_equal(ev['task'][new],c['task'][ix])
        q=dict(action=act,v=np.full(len(px),m,'i2'),task=ev['task'],px=px,zone=ev['zone'],new=new,
               valid=ev['zone']>=0,error=z*1000.-gt)
        x=c['x'][ix]
        u,h=P.project(x,ev['K'],ev['E'])
        dist=np.linalg.norm(P.unproject(xy[new],z[new],ev['K'],ev['E'])-x,axis=1)*1000.
        xyerr=np.linalg.norm(xy[new]-u,axis=1)
        def assign(a):
            v=np.zeros(len(px),dtype=a.dtype);v[new]=a;return v
        q.update(dist=assign(dist),drift=assign(xyerr),delta=assign((z[new]-h)*1000.))
        for f in ('fresh','donor','heldok','heldfree','heldvalid','heldback','heldclean','allgroup','fitcenter','checkvalid'):
            q[f]=assign(c[f][ix])
        for f in ('valid','free','ok','back','back20'):
            q['same'+f]=assign(c['each'+f][ix,j])
        for f in ('Rightgood','Rightunique','Wronggood'):
            q[f]=assign(aux[f][ix])
        pieces.append(q)
    if not pieces:return None
    return {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
def group(y):
    v=y['new'];f=y['fresh'];s=y['heldok']>0;b=y['heldfree']>0
    q={'All':np.ones(len(v),bool),'Old':~v,'New':v,'In':v&~f,'Out':v&f,
       'Clean':v&s&~b,'Conflict':v&b,'Back':v&~s&~b&(y['heldback']>0),
       'Quiet':v&~s&~b&(y['heldback']==0),'Joint':v&y['allgroup'],
       'Loose':v&y['Rightgood'],'Strict':v&y['Rightunique'],'Other':v&y['Wronggood']}
    for j in (0,1):
        q['Cam'+str(j)]=v&(y['donor']==j)
        for k in np.unique(y['task'][v&(y['donor']==j)]):
            q['Cam'+str(j)+'Task'+str(k)]=q['Cam'+str(j)]&(y['task']==k)
    assert np.array_equal(sum(q[k].astype(int) for k in ('Clean','Conflict','Back','Quiet')),v.astype(int))
    return q
def analyze(n,k,m,d,y,ref):
    obs=rk.arr(d/k/'observations.npz');pts=rk.arr(d/k/'points.npz')
    if y is None:
        assert not len(pts['Unionrisk']) and not int(ref['changes']) and not int(ref['off']) and not int(ref['ungauged'])
        return []
    unique=y['v'].astype('i8')*1920000+y['px'];u=np.argsort(unique)
    assert np.all(np.diff(unique[u])>0)
    loc=u[locate(unique[u],obs['v'].astype('i8')*1920000+obs['px'])]
    assert np.array_equal(y['action'][loc],obs['act']) and y['valid'][loc].all()
    bad=~obs['good']
    total=pts['Unionrisk'];assert np.array_equal(np.unique(obs['i'][bad]),total)
    rows=[]
    for region,s in group(y).items():
        ss=s&y['valid'];err=y['error']
        good=ss&(abs(err)<=5.);wrong=ss&~good;gross=ss&(abs(err)>20.)
        after=ss&(err>20.);before=ss&(err< -20.)
        def med(field,sel):return float(np.median(y[field][sel])) if sel.any() else 0.
        def quant(field,sel):return float(np.percentile(np.abs(y[field][sel]),95)) if sel.any() else 0.
        def num(v):return int(v.sum())
        pass1=s[loc];point=np.unique(obs['i'][bad&pass1]);other=np.unique(obs['i'][bad&~pass1])
        r=dict(scan=n,policy=k,mode=m,region=region,num=num(s),valid=num(ss),unscored=num(s&~ss),
            actions=len(np.unique(y['action'][s&y['new']])),old=num(ss&~y['new']),
            correct=num(good),wrong=num(wrong),late=num(after),early=num(before),gross=num(gross),
            blocked=num(ss&(y['zone']==2)),blockedWrong=num(gross&(y['zone']==2)),
            sameOk=num(gross&y['sameok']),sameFree=num(gross&y['samefree']),sameValid=num(gross&y['samevalid']),
            sameBack=num(gross&y['sameback']),sameFar=num(gross&y['sameback20']),
            centers=num(gross&(y['heldok']>0)),backonly=num(gross&(y['heldback']>0)&~(y['heldok']>0)&~(y['heldfree']>0)),
            lack=num(gross&~y['fitcenter']&~y['checkvalid']),dist=med('dist',gross&y['new']),
            delta=med('delta',gross&y['new']),p95=quant('dist',gross&y['new']),z95=quant('delta',gross&y['new']),
            pixel=med('drift',gross&y['new']),risk=len(point),sole=len(np.setdiff1d(point,other)),allrisk=len(total),
            goodLoose=num(good&y['Rightgood']),badLoose=num(gross&y['Rightgood']),
            goodStrict=num(good&y['Rightunique']),badStrict=num(gross&y['Rightunique']))
        if region=='All':
            assert r['valid']==int(ref['changes']) and r['unscored']==int(ref['off'])+int(ref['ungauged'])
            assert r['correct']==int(ref['newCorrect'])+int(ref['oldRight'])
            assert r['gross']==int(ref['beyond20']) and r['late']==int(ref['late20']) and r['risk']==r['allrisk']
        rows.append(r)
    return rows
def main(t):
    a=read(U.path('gapA')/'all',CENTER)['request'];b=X.read('vis1',PHOTO)
    rows=[];p=root(t);proof=dict(tag=t,center=CENTER,photo=PHOTO,readouts=TEST,**H.meta(__file__,X.__file__,U.__file__,F.__file__))
    for mode,h in TEST.items():
        d=F.root('f12read1')/mode;allq=read(d/'all',h)['request']
        assert allq['batch']==mode and allq['tag']=='f12a'+mode+'Low'
        for n in DEV:
            q=d/f'scan{n}';test=read(q,allq['pins'][str(n)])['request']
            assert test['scan']==n and test['batch']==mode
            labels={v['arm']:v for v in H.C.rows(q/'scenes.csv')}
            folder=U.path('gapA')/f'scan{n}';sig=read(folder,a['pins'][str(n)])
            for k in H.KEYS:
                c=rk.arr(folder/(k+'.npz'));assert L.digest(c)==sig['identity'][k]
                aux=X.load('vis1',n,k,b)
                assert np.array_equal(c['row'],aux['ix']) and np.array_equal(c['id'],aux['id'])
                y=scene(q,k,n,mode,c['cameras'],c,aux)
                values=analyze(n,k,mode,q,y,labels[k]);rows+=values
                if values:
                    r=values[0]
                    print('TRACE_D6',mode,n,k,r['gross'],r['sameFar'],r['badStrict'],r['goodStrict'],flush=True)
    rec.table(p/'trace.csv',rows);rec.seal(p,proof,[p/'trace.csv']);rec.verify(p,proof)
    print('TRACE_DONE',rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='center1')
    x=p.parse_args();assert __debug__;main(x.tag)
