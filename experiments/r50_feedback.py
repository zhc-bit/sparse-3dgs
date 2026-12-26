"""50B. Single local feedback in shared coordinates. Fold k receives only its
two proposal edges. A held camera pair is read after its proposal is frozen.
Photographs and the common 90-step state remain shared. No external readout.
"""
from r50_half import *
import r50_half as A
from experiments.r33_challenge import grid_33,position,sample
BROOT=J/'results/50B';PROG=sha(Path(__file__).resolve())
H,W=504,672;GH,GW=16,21;SIZE=GH*GW
def expand(g):return F.interpolate(g,size=(H,W),mode='bilinear',align_corners=False)
def state(m,g):
    raw=(.5*(m.modes*expand(g).tanh()).sum(1))
    return raw,raw.clamp(*m.bound)
def huber(x,knee):
    t=x.abs();return torch.where(t<=knee,.5*t.square(),knee*(t-.5*knee))
def stencil(dev):
    def axis(n,N):
        x=((torch.arange(n,device=dev)+.5)*N/n-.5).clamp(0,N-1)
        i=x.long().clamp(max=N-2)
        return [(i,1-(x-i)),(i+1,x-i)]
    ids=[];ws=[]
    for (y,wy) in axis(H,GH):
        for x,wx in axis(W,GW):
            ids.append((y[:,None]*GW+x[None,:]).reshape(-1))
            ws.append((wy[:,None]*wx[None,:]).reshape(-1))
    Y,X=torch.meshgrid(torch.arange(H,device=dev),torch.arange(W,device=dev),indexing='ij')
    cell=(((Y+.5)*GH/H).long()*GW+((X+.5)*GW/W).long()).reshape(-1)
    return torch.stack(ids),torch.stack(ws),cell
def scatter(a,index):
    return a.new_zeros((*a.shape[:-1],SIZE)).scatter_add_(-1,index.expand_as(a),a)
def pool(a,s):
    return sum(scatter(a*w,i) for i,w in zip(*s[:2]))
class Session:
    def __init__(self,n,group,omit=None):
        self.n=n;self.half=A.loc(n,omit);self.group=group;self.omit=omit
        key=str(self.half.relative_to(A.ROOT));self.d=BROOT/key
        lock=read(A.ROOT/(group+'-sealed.json'));q=lock[key]
        R.match(self.half/'verified.json',q);self.record=R.verify(self.half)
        self.w,source=original(n,omit)
        assert B.sig(self.w)==self.record['w']
        self.m=model(self.w);self.dev=self.m.z.device
        self.h=load(self.half/'motion.npz')
        self.g=T(self.h['geo']);self.z=T(self.h['z']);self.delta=T(self.h['delta'])
        self.raw,self.actual=state(self.m,self.g);assert torch.equal(self.actual,self.delta)
        self.s=stencil(self.dev)
        demo=sum(self.g[0,0].view(-1)[i]*a for i,a in zip(*self.s[:2])).view(H,W)
        assert (demo-expand(self.g)[0,0]).abs().max()<5e-6
        self.inp=load(self.half/'read.npz')
        self.ticket=dict(program=PROG,prefix=q,group=group,scan=n,omit=list(omit) if omit else [],policy=sha(A.ROOT/(group+'.json')),
             source='no proposal use of held correspondence, blocked forward+reverse. One immutable checkpoint. Omitted edge never enters strict anchors.',
             summary='fixed check samples in nearest-node cells; counted by chart; projection in work pixels, axial in gauge millimetres')
        self.anchor=T(self.w['keep']).bool()
        self.old=T(self.w['z'])*torch.exp(.001*T(self.w['delta']))*1000.
        self.first=(1.-expand(self.g).tanh().square())*.5*self.m.modes
        self.geom={(i,j):grid_33(self.w,T(self.w['K']),self.z,i,j) for i,j in permutations(range(3),2)}
    def split(self,edges):
        return {(i,j):(T(self.inp[f'e{i}{j}_d']),T(self.inp[f'e{i}{j}_cycle']).bool())
                for i,j in permutations(range(3),2) if edge(i,j) in edges}
    def forward(self,allowed,held):
        assert all(edge(i,j)!=held for i,j in allowed) and len(allowed)==4
        step=torch.zeros_like(self.g);attempt=torch.zeros((3,SIZE),device=self.dev);confidence=attempt.clone()
        for i in held:
            same=[(j,r,m) for (a,j),(r,m) in allowed.items() if a==i]
            assert len(same)==1
            j,r,ok=same[0];assert j not in held
            # The robust target residual r is defined relative to z90. A clipped
            # proposal cannot claim a derivative if the unconstrained state
            # is already strictly outside the feasible interval.
            valid=ok&(self.raw[i]>=self.m.bound[0][i])&(self.raw[i]<=self.m.bound[1][i])
            valid&=((r>0)&(self.delta[i]<self.m.bound[1][i]))|((r<0)&(self.delta[i]>self.m.bound[0][i]))
            w=valid.float()*(1.5/r.abs().clamp_min(1.5))
            Jp=self.first[i].reshape(3,-1)
            w=w.flatten();a=Jp*w
            rhs=pool(a*r.flatten(),self.s)
            # Jensen block majorizer of the coupled linear prediction.
            # Shared control dimensions are solved jointly, no independent pixel steps.
            Hm=pool(a[:,None,:]*Jp[None,:,:],self.s).permute(2,0,1)
            reg=torch.eye(3,device=self.dev)[None]*P50['lambda_control']
            sol=torch.linalg.solve(Hm+reg,rhs.T[...,None]).squeeze(-1)
            attempts=scatter(valid.float().flatten(),self.s[2])
            attempt[i]=attempts
            confidence[i]=pool(w,self.s)
            sol*=torch.clamp(P50['max_step']/sol.norm(dim=1,keepdim=True).clamp_min(.000001),max=1.)
            sol*=((attempts>=P50['min_proposal'])&(confidence[i]>0))[:,None]
            step[i]=sol.T.reshape(3,GH,GW)
        assert torch.isfinite(step).all() and float(step.norm(dim=1).max())<.12001
        return step,attempt,confidence
    def error(self,i,j,r,ok,new):
        P=self.geom[i,j];base=self.z[i]
        uv,t=position(P,base+.001*r)
        def project(z,ref):
            q,d=position(P,z)
            inside=(d>.15)&(q.amin(-1)>=1)&(q[...,0]<W-2)&(q[...,1]<H-2)
            visible=inside&((d-sample(ref,q))*1000.<=15.)
            return huber((q-uv).norm(dim=-1),.5),visible
        old,vis=project(base,self.z[j]);val,now=project(new[i],new[j])
        mask=ok&vis
        lost=mask&~now
        score=torch.where(lost,old+1.,val)
        return torch.stack([mask.float(),old*mask,score*mask,lost.float(),(mask&(score<old)).float(),(mask&(score>old)).float()])
    def validate(self,subset,step,attempt,held):
        new=self.m.z+state(self.m,self.g+step)[1]*.001
        x=torch.zeros((3,6,SIZE),device=self.dev)
        for (i,j),(r,m) in subset.items():
            if i not in held:continue
            a=self.error(i,j,r,m,new)
            x[i]+=scatter(a.flatten(1),self.s[2])
        ok=(x[:,0]>=P50['min_checks'])&(x[:,1]>x[:,2])& (x[:,3]==0)
        can=(attempt>=P50['min_proposal'])&(step.norm(dim=1).view(3,SIZE)>1.e-7)
        return ok&can,can,x
    def guard(self,change,source):
        delta=state(self.m,self.g+change)[1];candidate=self.m.z+.001*delta
        assert torch.isfinite(candidate).all() and (delta>=self.m.bound[0]).all() and (delta<=self.m.bound[1]).all()
        olderr=lambda z:float(huber((1000.*z-self.old)[self.anchor],1.5).double().mean())
        a=olderr(self.z);b=olderr(candidate)
        x=sum(self.error(i,j,r,m,candidate).view(6,-1).double().sum(1) for (i,j),(r,m) in source.items())
        mass,before,after,lost,better,worse=x.tolist()
        disp=(delta-self.delta).abs()
        total=float(disp.double().sum())
        accepted=mass>=12 and b<=a and after<before and total>1.e-6
        return dict(old0=a,old1=b,valid=int(mass),pre=before,post=after,vanished=int(lost),improve=int(better),worse=int(worse),
             move=total,mean=total/disp.numel(),max=float(disp.max()),admit=accepted,rollback=total>0 and not accepted)
    def amplitude(self,step):
        return float((state(self.m,self.g+step)[1]-self.delta).abs().double().sum())
    def match(self,raw,goal):
        if goal==0:return torch.zeros_like(raw),0.
        limit=.12/max(1.e-8,float(raw.norm(dim=1).max()))
        if self.amplitude(raw*limit)<goal:return raw*limit,limit
        l=0.;h=limit
        for _ in range(19):
            mid=(l+h)*.5
            if self.amplitude(raw*mid)<goal:l=mid
            else:h=mid
        return raw*h,h
    def propose(self,held):
        a,b=held
        allow=self.split([e for e in EDGES if e!=held])
        step,attempt,strength=self.forward(allow,held)
        # Finish the proposal before materializing held correspondences.
        key=k.rawsha(arr(step))
        check=self.split([held])
        ok,can,x=self.validate(check,step,attempt,held)
        own,also,y=self.validate(allow,step,attempt,held)
        assert torch.equal(also,can) and key==k.rawsha(arr(step))
        return dict(step=step,attempt=attempt,strength=strength,ok=ok,can=can,x=x,own=own,y=y)
    def shuffled(self,ok,can,att):
        out=torch.zeros_like(ok)
        g=torch.Generator(device=self.dev).manual_seed(500113)
        for a in range(ok.shape[0]):
            for i in range(3):
                for lo,hi in [(12,64),(64,256),(256,99999)]:
                    q=can[a,i]&(att[a,i]>=lo)&(att[a,i]<hi)
                    ix=q.nonzero().flatten()
                    perm=ix[torch.randperm(len(ix),generator=g,device=self.dev)]
                    out[a,i,perm]=ok[a,i,ix]
        assert (ok.sum((1,2))==out.sum((1,2))).all()
        return out
    def run(self):
        if (self.d/'verified.json').exists():return R.verify(self.d,self.ticket)
        R.put(self.d/'request.json',self.ticket)
        start=N.sync()
        folds=[self.omit] if self.omit is not None else EDGES
        records=[self.propose(t) for t in folds]
        detail={k0:torch.stack([q[k0] for q in records]) for k0 in records[0]}
        step=detail['step'];ok=detail['ok'];can=detail['can'];own=detail['own']
        assert torch.all(ok<=can) and torch.all(own<=can)
        src=self.split(EDGES)
        def combine(mask):
            return (step*mask.reshape(len(step),3,1,GH,GW)).sum(0)/mask.sum(0).clamp_min(1.).reshape(3,1,GH,GW)
        f4=combine(ok);judge=self.guard(f4,src);sec=N.sync()-start
        moving=f4 if judge['admit'] else torch.zeros_like(f4)
        f3=combine(own);judge3=self.guard(f3,src)
        selfmove=f3 if judge3['admit'] else torch.zeros_like(f3)
        target=self.amplitude(moving)
        other=self.shuffled(ok,can,detail['attempt'])
        raw=combine(can);one,scale=self.match(raw,target)
        rnd,rscale=self.match(combine(other),target)
        choices={'F4':moving,'F3':selfmove,'uniform':one,'shuffle':rnd}
        log=[]
        for name,v,mask,guard,h in [('F4',moving,ok,judge,1.),('F3',selfmove,own,judge3,1.),('uniform',one,can,self.guard(one,src),scale),('shuffle',rnd,other,self.guard(rnd,src),rscale)]:
            displacement=self.amplitude(v)
            log.append(dict(scan=self.n,edge='all' if not self.omit else '%d%d'%self.omit,tag=name,active=int(can.sum()),
                accepted=int(mask.sum()),adopted=int(mask.sum()) if displacement else 0,scale=h,actual=displacement,
                ratio=displacement/target if target else None,**guard))
            print('FEEDBACK',self.n,self.omit,name,int(can.sum()),int(mask.sum()),int(guard['admit']),
                round(guard['old1']-guard['old0'],7),round(guard['post']-guard['pre'],4),round(displacement,3),flush=True)
        rows=[]
        for j,(i,l) in enumerate(folds):
            q=records[j];s=q['x'];b=q['y']
            rows.append(dict(scan=self.n,held=f'{i}{l}',possible=int(q['can'].sum()),numerator=int(q['ok'].sum()),
                self_pass=int(q['own'].sum()),unsupported=int((q['can']&(s[:,0]<12)).sum()),
                out=int(s[:,3].sum()),checked=int(s[:,0].sum()),pre=float(s[:,1].sum()),post=float(s[:,2].sum()),
                self_pre=float(b[:,1].sum()),self_post=float(b[:,2].sum()),proposal_sha=k.rawsha(arr(q['step']))))
        R.table(self.d/'folds.csv',rows);R.table(self.d/'merge.csv',log)
        save(self.d/'folds.npz',**{a:arr(t) for a,t in dict(detail,shuffled=other).items()})
        save(self.d/'updates.npz',**{a:arr(t) for a,t in choices.items()},F4proposal=arr(f4),F3proposal=arr(f3))
        R.seal(self.d,self.ticket,B.allfiles(self.d),feedback_s=sec,trial=judge,nodes=int(can.sum()),checked=int(ok.sum()),
            shuffled_changed=int((ok^other).sum()),unmasked_self=int(own.sum()),peak=torch.cuda.max_memory_allocated())
        return R.verify(self.d,self.ticket)
@torch.no_grad()
def one(n,group,omit):
    s=Session(n,group,omit);q=s.run()
    print('FOLDS',n,omit,q['nodes'],q['checked'],q['unmasked_self'],int(q['trial']['admit']),round(q['feedback_s'],4),flush=True)
    return str(s.d.relative_to(BROOT)),sha(s.d/'verified.json')
def main(group):
    init();k.precise();k.reset39()
    rule=dict(program=PROG,prefix=A.VERSION,group=group,input=sha(A.ROOT/(group+'-sealed.json')),
        config=P50,folds=[list(t) for t in EDGES],check='fixed reprojection Huber 0.5 px. visibility loss fails local. Aggregate with loss penalty plus old-anchor Huber 1.5mm.',
        note='self-versus-held uses identical endpoint eligibility. F5 are diagnostics; amplitude matched after final rollback without F4 locations. Uniform scale has same total displacement, shuffle also same stratified pass counts.')
    R.put(BROOT/(group+'.json'),rule);pack={}
    for n in seq(group):
        for omit in (EDGES if group=='strict' else [None]):
            key,h=one(n,group,omit);pack[key]=h
            gc.collect();torch.cuda.empty_cache()
    r=BROOT/(group+'-sealed.json');R.put(r,pack);print('LOCK50B',group,len(pack),sha(r),flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]:main(t)
