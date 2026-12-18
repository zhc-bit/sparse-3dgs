"""D-side no-data regression for disjoint ID sets, constrained Adam and the full tape."""
import numpy as np
import torch
from . import r44_target as T,r44_testlayer as fixture
from .r44_target import L

def maps():
    c=0
    for deg in (0,1,2,3):
        x=fixture.fixture(128,deg)
        base=L.start(x);locked=L.digest(base.field)
        for mode in L.MODES:
            u=base
            for step,idx in enumerate(([3,9,4,96,67,102],[14,100,10,49,41,5])):
                q=np.array(idx);t=np.arange(6)+40*step
                match=T.lookup(u,q)
                edit=L.split(u,match,t,mode)
                mixed,info=L.apply(u,edit)
                rows=T.adjustable(u,edit,mixed)
                assert len(rows)==12 and info['net']==6
                shift=torch.as_tensor(edit.content['color'].copy())+.0625
                next_edit=T.replace_values(edit,T.COLOR,shift)
                after,book=L.apply(u,next_edit)
                assert after.fingerprint!=mixed.fingerprint
                assert set(k for k in mixed.field if not np.array_equal(mixed.field[k],after.field[k]))=={'color'}
                assert np.array_equal(after.field['color'][rows],shift.numpy())
                after,book=L.apply(u,next_edit,[int(t[2]),int(t[4])])
                assert book['accepted']==4 and book['net']==4
                assert np.all(after.ids['uid'][T.lookup(after,q[[2,4]])]==q[[2,4]])
                u=after;c+=1
            try:T.lookup(u,np.array([3]))
            except AssertionError:pass
            else:raise AssertionError('retired ancestor still selectable')
            assert L.digest(base.field)==locked
        chosen=np.arange(8)+4
        art={k:v[chosen] for k,v in x.items()}
        e=L.append(base,art,chosen,chosen)
        trial,_=L.apply(base,e)
        assert np.array_equal(T.adjustable(base,e,trial),128+np.arange(8))
        c+=1
    for b in T.BUDGETS:assert sum(T.budgets(b))==b and T.budgets(b)[1]-T.budgets(b)[0]==b%2
    return c

def run():
    torch.set_num_threads(1);torch.manual_seed(44001)
    for h in (T.AXIS,T.COLOR):
        for f in [torch.linspace(0,.86,10001),torch.linspace(.14999,.15001,10000),torch.linspace(.19999,.20001,10000)]:
            T.bounds(f,h)
    T.bounds(torch.linspace(-5.,5.,20001),T.COLOR)
    c=maps();calls=0;labels=tuple(f'{d}-{j}' for d in ('work','matched') for j in range(3))
    gen=torch.Generator().manual_seed(440045)
    values=lambda *sz:torch.rand(sz,generator=gen)
    for empty in [False,True]:
        for stage in [T.AXIS,T.COLOR]:
            p=values(23,stage.dim)*.86
            p[0,:]=0.;p[1,:]=.86;old=p.clone()
            mix=values(6,45,23);mix[:,:,7]=0.
            mix/=mix.sum(2,keepdim=True)
            if empty:mix.zero_()
            tar=values(6,45,stage.dim)
            def loss(j,name,x):
                nonlocal calls
                calls+=1;assert name==stage.name
                return (mix[j]@x-tar[j]).square().mean()
            # Independently differentiate the mean-view objective.
            v=p.double().requires_grad_(True)
            g=torch.autograd.grad(sum(loss(j,stage.name,v.float()).double() for j in range(6))/6,v)[0]
            z=(mix.double().transpose(1,2)@(mix.double()@v-tar.double())).sum(0)*(2./tar.numel())
            assert (g-z).abs().max()<1e-8
            before=calls
            v,rows,i=T.optimize(stage,p,loss,labels)
            assert calls-before==150 and torch.equal(p,old)
            assert len(rows)==25 and rows[0]['lr']==stage.step and abs(rows[23]['lr']-.1*stage.step)<1.e-10
            assert torch.equal(v[7],p[7]) and not v.requires_grad
            if empty:assert i==0 and torch.equal(v,p)
            else:assert rows[i]['mse']<rows[0]['mse'] and i>0
            v2,h2,j=T.optimize(stage,p,loss,labels)
            assert torch.equal(v,v2) and rows==h2 and i==j
            print('STAGE_TEST44',stage.name,empty,i,rows[0]['mse'],rows[i]['mse'],rows[i]['largest'])
    print('OPTIMIZER_TEST44',c,calls)
if __name__=='__main__':run()
