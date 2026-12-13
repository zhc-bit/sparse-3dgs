"""24B1. Calibrate the inverse map from re-estimated depth changes to admissible 3D moves.
Two geometry stimuli and one appearance stimulus. The mixed geometry is scored out of fit.
"""
from .r24_worlds import *
from .r23_pair import rows
COLUMNS=('first','alternative','appearance')
BASIS_METHODS=('response','no_appearance','direct','negative','teacher')
def scene(n):
    with np.load(valid24(n,'24A1','worlds.npz')) as a:
        w=dict(K=a['K'],E=a['E'],ids=a['ids'],rgb=a['rgb'])
        z={k:T(a[k]) for k in CONDITIONS}
    g=b24(n,'24A1')[1]['states']
    assert all(g[k]==digest(build(w,z[k])) for k in ['unchanged','interior'])
    return w,z
def depth(n,k,src='24A2'):
    with np.load(valid24(n,src,k+'.npz')) as a:return T(a['z'])
def signal(x,y,z0,center=True):
    val=torch.log(x[:3]/y[:3])
    if center:val=val-val.median()
    return z0*1000.*val
def plane(t,z0):
    for _ in range(3):t=smooth(t,z0>.01,z0)
    return t
def fields(n,v,z):
    z0=z['unchanged'];null=depth(n,'unchanged'+str(v))
    b=[signal(depth(n,k+str(v)),null,z0) for k in COLUMNS]
    truth=[(z[k]-z0)*1000. for k in COLUMNS[:2]]
    return null,b,truth
def coefficients(x,y,regularizer=.25):
    # The six mean inner products define a positive definite 3 by 3 system.
    def reduce(t):return pool(t,11)
    a,b,c=[t.double() for t in x];y=y.double()
    aa=reduce(a*a)+regularizer;bb=reduce(b*b)+regularizer;cc=reduce(c*c)+regularizer
    ab=reduce(a*b);ac=reduce(a*c);bc=reduce(b*c)
    u=reduce(a*y);v=reduce(b*y);w=reduce(c*y)
    A=bb*cc-bc*bc;B=ac*bc-ab*cc;C=ab*bc-ac*bb
    D=aa*cc-ac*ac;E=ab*ac-aa*bc;F1=aa*bb-ab*ab
    det=aa*A+ab*B+ac*C
    assert torch.isfinite(det).all() and det.min()>0.
    X=(u*A+v*B+w*C)/det;Y=(u*B+v*D+w*E)/det;Z=(u*C+v*E+w*F1)/det
    P=(u*bb-v*ab)/F1;Q=(v*aa-u*ab)/F1
    return [t.float() for t in (X,Y,Z,P,Q)]
def selftest():
    torch.manual_seed(601);x=torch.randn(3,3,17,19,device='cuda');y=torch.randn(3,17,19,device='cuda')
    C=coefficients(x,y);z=coefficients(x,y*0.)
    assert all(t.abs().max()==0. for t in z)
    for i in range(3):
        u=x[:,i,3:14,4:15].reshape(3,-1).double();b=y[i,3:14,4:15].flatten().double()
        val=torch.linalg.solve(u@u.T/121.+.25*torch.eye(3,device=u.device),u@b/121.)
        torch.testing.assert_close(torch.stack([t[i,8,9] for t in C[:3]]),val.float(),rtol=1.e-4,atol=1.e-5)
def predicted(B,U,y,z0):
    a,b,c,p,q=coefficients(B,y)
    def combine(i,j):
        i=i.clamp(-1,1);j=j.clamp(-1,1)
        return .5*plane((i*U[0]+j*U[1])/(i.abs()+j.abs()).clamp_min(1.),z0)
    u=combine(a,b);v=combine(p,q);t=.5*plane(y.clamp(-12.,12.),z0)
    assert u.abs().max()<6.005 and t.abs().max()<6.005 and torch.isfinite(v).all()
    diag=dict(a=float(a.mean()),b=float(b.mean()),c=float(c.mean()),
          scale=float((a.abs()+b.abs()).mean()),signal=float(y.abs().mean()),
          residual=float((a*B[0]+b*B[1]+c*B[2]-y).abs().mean()))
    return dict(response=u,no_appearance=v,direct=t,negative=-u),diag
def measure24(w,z0,target,world,base,rs,moves):
    start=measure(base,world)
    rows=[]
    for name,u in moves.items():
        Z=z0+.001*u
        g=build(w,Z)
        effect=start-measure([view(g,r) for r in rs],world)
        delta=((z0-target).abs()-(Z-target).abs())*1000.
        rows.append(dict(method=name,risk20=float(effect[0]),risk200=float(effect[1]),net5=float(effect[2]),
               initial=float(start[0]),source=float(delta.mean()),motion=float(u.abs().mean()),
               active=int((u.abs()>.5).sum()),cos=float(F.cosine_similarity((target-z0).flatten(),u.flatten(),dim=0)),
               action=checksum(u),gaussians=digest(g)))
    return rows
def rank(n,bank):
    labels=[k for k in bank[0] if k not in ('scan','pair','cam')]
    choices=[]
    for j,(v,w) in enumerate(PAIRS):
        for name in labels:
            a,b=[x[name] for x in bank[2*j:2*j+2]]
            assert np.isfinite(a+b)
            selected=v if a>=b else w
            choices.append(dict(scan=n,pair=j,u=v,v=w,method=name,score_u=float(a),score_v=float(b),
                    choice=selected,optional=(selected if max(a,b)>0. else -1)))
    return choices
@torch.no_grad()
def run(n,out,prior):
    st=time.monotonic();precision();torch.set_num_threads(2);selftest()
    d=outdir(n,out);w,z=scene(n);z0=z['unchanged'];rs=proxies(w)
    prev,q,h=bundle23(n,'23C1')
    assert q['base']==b24(n,'24A1')[1]['prior']
    raw={int(v['cam']):v for v in rows(io.verified(prev/'scores.csv',q['files']['scores.csv']))}
    g0=build(w,z0);gt=build(w,z['interior'])
    base=[view(g0,r) for r in rs];Y=[view(gt,r) for r in rs]
    assert measure(base,base).abs().max()==0.
    bank=[];tests=[];diags=[];files={}
    for j,v in enumerate(TARGETS):
        null,B,U=fields(n,v,z)
        score=dict(scan=n,pair=j//2,cam=v)
        cases=['interior','appearance','unchanged']+(['repeat'] if v==TARGETS[0] else [])
        captured={}
        for condition in cases:
            k=condition+str(v) if condition!='repeat' else condition
            obs=depth(n,k)
            y=signal(obs,null,z0)
            moves,diag=predicted(B,U,y,z0)
            diags.append(dict(scan=n,cam=v,condition=condition,**diag))
            if condition=='unchanged':
                assert all(x.abs().max()==0. for x in moves.values())
                continue
            isgeo=condition=='interior'
            target= z['interior'] if isgeo else z0
            if isgeo:
                moves['teacher']=.5*plane((target-z0)*1000.,z0)
            else:del moves['negative']
            report=measure24(w,z0,target,Y if isgeo else base,base,rs,moves)
            tests.extend([dict(scan=n,cam=v,pair=j//2,condition=condition,**r) for r in report])
            if isgeo:
                primary=report[0];assert primary['method']=='response'
                for key in ('risk20','risk200','net5','source'):score[key]=.5*primary[key]
                for a in report[1:]:score[a['method']]=.5*a['risk20']
            for key,x in moves.items():captured[condition+'_'+key]=x.cpu().numpy()
        for name in ('coverage','texture','parallax','color','depth','random'):score[name]=float(raw[v][name])
        score['previous']=float(raw[v]['risk20'])
        fname=f'stimuli{v}.npz';io.npz_atomic(d/fname,**captured);files[fname]=io.sha(d/fname)
        bank.append(score)
        for tag,items in [('scores',bank),('trials',tests),('coefficients',diags)]:table(d/(tag+'.csv'),items)
        io.put(d/'progress.json',dict(scan=n,cam=v,files=files,prior=prior))
        print('RESP',n,v,round(score['risk20'],5),round(score['direct'],5),round(time.monotonic()-st,2),flush=True)
    choices=rank(n,bank)
    table(d/'choices.csv',choices)
    for f in ('scores.csv','trials.csv','coefficients.csv','choices.csv'):files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,files=files,prior=prior,previous=h,code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,len(tests),len(choices),[q['optional'] for q in choices if q['method']=='risk20'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);p.add_argument('--out',default='24B1')
    a=p.parse_args();precision();prior=lock24('24A2')
    for n in a.scan:run(n,a.out,prior)
