"""No real scene. Fail-fast checks for ordered parent replacement and append-only hidden layers."""
from pathlib import Path
import argparse, json
import numpy as np
from . import r44_layer as L,r43_points as sh,r44_split as optical

def fixture(n,degree,seed=441068):
    rng=np.random.default_rng(seed);shape=lambda w:rng.standard_normal((n,w))
    q=shape(4);q/=np.linalg.norm(q,axis=1)[:,None]
    q[0]=[1,0,0,0];q[1]=[2**-.5,0,0,2**-.5];q[2]=[.5,.5,.5,.5]
    d=sh.width(degree)
    scale=rng.uniform(.0002,.002,(n,2));scale[0]=.001;scale[1:3]=[.002,.001]
    op=rng.uniform(.001,.86,(n,2));op[0]=[0,.86];op[1]=[.86,.86];op[2]=[0.,0.]
    field=dict(xyz=np.array([0.,0.,.9])+shape(3)*.06,quat=q,scale=scale,axis=op,
        reference=rng.uniform(800.,1200.,n),color=rng.random((n,3)),coeff=shape(3*d).reshape(n,d,3)*.03,origin=shape(d)*.05)
    return {k:v.astype('f4') for k,v in field.items()}

def bitwise(a,b):
    assert set(a)==set(b)
    for k in a:
        assert a[k].shape==b[k].shape and a[k].dtype==b[k].dtype and a[k].tobytes()==b[k].tobytes(),k

def refusal(fn):
    try:fn()
    except (AssertionError,ValueError,IndexError,FileExistsError,KeyError):return 1
    raise AssertionError('bad edit was accepted')

def test_mode(s,mode):
    n=len(s.ids['uid']);idx=np.array([2,7,1,9,0,3,11,20,21,18,22,14,17])
    groups=np.arange(len(idx))//2
    e=L.split(s,idx,groups,mode);x,c=L.apply(s,e)
    assert c['created']==26 and c['replaced']==13 and c['after']==n+13
    keep=np.flatnonzero(~np.isin(s.ids['uid'],idx))
    live=np.flatnonzero(x.ids['layer']==0)
    assert np.array_equal(x.ids['uid'][live],keep)
    bitwise({k:v[live] for k,v in x.field.items()},{k:v[keep] for k,v in s.field.items()})
    for i,parent in enumerate(idx):
        ix=np.flatnonzero(x.ids['parent']==parent)
        assert len(ix)==2 and ix[1]==ix[0]+1 and np.array_equal(x.ids['uid'][ix],n+2*i+np.arange(2))
        a=x.field['xyz'][ix].astype('f8');p=s.field['xyz'][parent]
        assert abs(a.mean(0)-p).max()<1.e-7
        offset=(a[1]-a[0])*.5;sky=s.field['scale'][parent].astype('f8');j=int(sky.argmax())
        # Independent quaternion action via two cross products.
        q=s.field['quat'][parent].astype('f8');q/=np.linalg.norm(q)
        u=np.eye(3)[j];exp=u+2*np.cross(q[1:],np.cross(q[1:],u)+q[0]*u)
        r=.45 if mode in optical.TRANSFERRED else .5
        assert abs(offset-r*sky[j]*exp).max()<1.e-7
        op=np.minimum(.86,s.field['axis'][parent].astype('f8'));mid=max(1.e-14,float(op.mean()))
        b,d1,d2,_=optical.construct(mid,r,mode)
        factors=np.array([d1,d2]) if j==0 else np.array([d2,d1])
        assert abs(x.field['scale'][ix]/sky-factors).max()<2.e-7
        for ax,control in enumerate(op):
            if mode=='Moments':
                target=optical.area_root(control,d1,d2,np.exp(-(r/d1)**2))
            else:target=0. if not control else optical.construct(control,r,mode)[0]
            assert abs(x.field['axis'][ix,ax].astype(float)-target).max()<5.e-8
        for k in ['reference','quat',*sh.COLOR]:
            assert np.array_equal(x.field[k][ix],np.repeat(s.field[k][parent:parent+1],2,0))
    y,part=L.apply(s,e,exclude=[0,2])
    assert part['net']==9 and not np.isin(y.ids['task'],[0,2]).any()
    assert np.isin(idx[[0,1,4,5]],y.ids['uid']).all()
    assert L.apply(s,e,exclude=groups)[0] is s
    return e,x

def levels(root,degree):
    d=root/str(degree);d.mkdir()
    data=fixture(37,degree);s=L.start(data);before=s.fingerprint
    if degree==1:
        path=d/'legacy.npz';np.savez(path,**data)
        assert L.load(path).fingerprint==before
    for mode in L.MODES:
        e,x=test_mode(s,mode)
        archive=d/(mode+'.npz');h=L.save_edit(archive,e);b=L.read_edit(archive,h)
        y,stats=L.apply(s,b);assert y.fingerprint==x.fingerprint
        assert before==L.start(data).fingerprint
        bitwise(x.field,y.field);bitwise(x.ids,y.ids)
    assert len(x.ids['uid'])==50
    m=fixture(5,degree,441012);t=np.array([60,60,61,62,62])
    real=L.append(x,m,t,rows=[0,0,-1,1,7])
    p,_=L.apply(x,real)
    hidden=L.append(p,fixture(8,degree,441011),[90]*4+[91]*4,hidden=True)
    f,stat=L.apply(p,hidden,exclude=[90])
    assert stat['net']==4 and len(f.ids['uid'])==59 and stat['excluded']==4
    assert (f.ids['uid']>=0).all()
    for old,new in [(p,f),(x,p)]:
        for fields,label in [(old.field,new.field),(old.ids,new.ids)]:
            bitwise(fields,{k:v[:len(old.ids['uid'])] for k,v in label.items()})
    assert np.all(f.ids['task'][-4:]==91) and np.all(f.ids['parent'][-4:]==-1)
    assert L.apply(p,hidden,exclude=[90,91])[0].fingerprint==p.fingerprint
    for label,mask in [('whole',None),('new',f.ids['layer']==L.HIDDEN),('old',f.ids['layer']!=L.HIDDEN)]:
        path=d/label;h=L.export(path,f,mask);q=L.reload(path,h)
        if mask is None:assert q.fingerprint==f.fingerprint
        else:
            bitwise({k:v[mask] for k,v in f.field.items()},q.field)
            bitwise({k:v[mask] for k,v in f.ids.items()},q.ids)
        assert sh.degree(q.field)==degree
    tests=[lambda:L.split(x,[1,1],[7,8],'Half'),lambda:L.split(x,[-1],[1],'LAS'),
        lambda:L.split(x,[len(x.ids['uid'])],[1],'Area'),lambda:L.split(f,[0],[0],'Area'),
        lambda:L.apply(x,e),lambda:L.apply(s,e,exclude=[98]),
        lambda:L.append(x,m,t,rows=[0,1,2,3,4],hidden=True),
        lambda:L.append(x,fixture(5,(degree+1)%4),t),
        lambda:L.apply(f,L.Edit(f.fingerprint,L.REPLACE,e.rows,e.tasks,e.content,{})),
        lambda:L.state(x.field,dict(x.ids,uid=np.zeros(50,'i8')),x.next_id),
        lambda:L.updated(e,dict(e.content,xyz=np.full((26,3),np.nan,dtype='f4'))),
        lambda:L.read_edit(archive,'0'*64),lambda:L.reload(d/'whole','0'*64),
        lambda:L.save_edit(archive,e)]
    altered=d/'corrupt-test.bin'
    raw=bytearray(archive.read_bytes());raw[len(raw)//2]^=1;altered.write_bytes(raw)
    tests.append(lambda:L.read_edit(altered,L.sha(archive)))
    refusals=sum(map(refusal,tests));assert refusals==15
    assert s.fingerprint==L.start(data).fingerprint==before
    return dict(degree=degree,input=before,final=f.fingerprint,edits=len(L.MODES),negative=refusals,final_n=stat['after'])

def protections():
    z=np.array([[.8,0.,.72],[.9,.76,.6]],'f4')
    base=dict(z=z,alpha=(z>0).astype('f4')*.7,rgb=np.full((*z.shape,3),.1,'f4'))
    ids=np.array([[7,-1,5],[9,8,3]])
    assert L.certify(base,base,ids,ids)['passed']
    for k in ['rgb','alpha']:
        assert L.certify(base,dict(base,**{k:base[k]+.009}))['passed']
        assert not L.certify(base,dict(base,**{k:base[k]+.011}))['passed']
    signed=z.copy();signed[0,1]=np.float32(-0.)
    assert L.certify(base,dict(base,z=signed))['z_changes']==1
    pert=np.nextafter(z,z+1);assert not L.certify(base,dict(base,z=pert))['passed']
    loss=base['alpha'].copy();loss[0,0]=.49
    assert L.certify(base,dict(base,alpha=loss))['hit_flips']==1
    assert L.certify(base,dict(base,alpha=loss),mask=ids!=7)['passed']
    other=ids.copy();other[0,2]=7
    assert not L.certify(base,base,ids,other)['passed']
    assert refusal(lambda:L.certify(base,base,mask=np.zeros_like(z,bool)))
    assert refusal(lambda:L.certify(base,dict(base,rgb=base['rgb']*np.nan)))
    return True

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args()
    root=L.safe(a.out.resolve(),False);root.mkdir(parents=True)
    reports=[levels(root,j) for j in range(4)]
    report=dict(cases=reports,protections=protections(),
          code={Path(x).name:L.sha(Path(x)) for x in [__file__,L.__file__,sh.__file__,optical.__file__]})
    f=root/'success.json';f.write_text(json.dumps(report,indent=2,sort_keys=True),encoding='utf8')
    print('LAYER44',len(reports),sum(x['edits'] for x in reports),sum(x['negative'] for x in reports),L.sha(f))
