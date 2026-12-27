"""144A. Export the pre-sealed round-140 reads and compute original DTU seed-23 metrics."""
from pathlib import Path
import sys,gc,torch,numpy as np,open3d as o,time
import r52_ms_rays as Y
from r52_ms_rays import S,eng,E,D
from r53_build import B,J,R,k,T,sha,read
P=sha(Path(__file__).resolve())
from experiments import r7_mesh as grid
from r53_build import load
ROOT=J/'reports/140Spectral'/P[:12]
TAGS=[('R120A','Pile'),('R132A','MeanPile'),('R115A','SensorBand')]
NAMES=['Raw','Bracket','High','Mid','Solver','Dose','Swap','SymmetricS']
def propose(n,task,tag):
    _,w,h=B.inputs(n)
    r=J/f'results/{task}/scan{n}';seal=read(r/'sealed.json',read(r.parent/'dev-sealed.json')[str(n)])
    d=r/tag;u=seal['cells'][tag];R.match(d/'verified.json',u);cell=R.verify(d)
    v=load(R.match(r/(tag+'-state.npz'),seal['tables'][tag+'-state.npz']))
    raw=load(d/'median.npz');obj=Y.M.fetched(d,cell['field']['sha'])
    assert all(np.array_equal(raw[a],w[a]) for a in ['K','E'])
    z=T(raw['z']);m=T(v['mask']).bool();dest=T(v['target']);s=T(v['z'])
    assert dest[m].min()>10 and s.min()>.01 and s.max()<10
    # state stores target in mm
    y0=torch.where(m,dest*.001,s)
    valid=(z>.01)&z.isfinite();proposals=[];stats=[];zoom=[]
    for i in range(3):
        def sample(dx,dy):
            K=w['K'][i].copy();K[0,2]-=dx;K[1,2]-=dy
            cam=eng.P.View('score',K,w['E'][i],504,672,'readout',-1)
            ray=D.render(obj,cam);dep=ray['z'].reshape(504,672)
            flag=ray['alpha'].reshape(504,672)>=.5
            assert torch.isfinite(dep[flag]).all() and dep[flag].min()>.01 and dep[flag].max()<10
            return torch.where(flag,dep,0.)
        c=sample(0.,0.)
        K=w['K'][i].copy()
        wide=K.copy();wide[:2]*=3;wide[:2,2]+=1
        assert np.allclose(np.linalg.inv(wide.astype(float))@np.array([[3.,0,1],[0,3.,1],[0,0,1]]),np.linalg.inv(K.astype(float)),rtol=1.e-5,atol=1.e-7)
        cam=eng.P.View('score',wide,w['E'][i],1512,2016,'readout',-1)
        r=D.render(obj,cam);dep=r['z'].reshape(1512,2016)[1::3,1::3]
        flag=r['alpha'].reshape(1512,2016)[1::3,1::3]>=.5
        assert torch.isfinite(dep[flag]).all() and dep[flag].min()>.01 and dep[flag].max()<10
        zoom.append(torch.where(flag,dep,0.))
        del r
        common=(c>0)&valid[i]
        n0=int(((c>0)!=valid[i]).sum());err=(c[common]-z[i][common]).abs()
        print('CENTRE',n,tag,i,n0,float(err.max()),int((err>1.e-6).sum()),flush=True)
        assert not n0 and float(err.max())<=1.e-6
        seq=[]
        for dx,dy in [(.25,0.),(0.,.25),(.25,.25),(-.25,.25)]:
            p=sample(dx,dy);q=sample(-dx,-dy);tr=torch.stack([z[i],p,q])
            use=(tr.min(0).values>.01)&((tr.max(0).values-tr.min(0).values)<=.006*512/504)
            pair=2.*p.double()*q.double()/(p.double()+q.double()).clamp_min(.001)
            seq.append(torch.where(use,pair.float(),torch.inf))
        each=torch.stack(seq).sort(0).values;cnt=each.isfinite().sum(0)
        med=torch.where(cnt==2,.5*(each[0]+each[1]),torch.where(cnt==3,each[1],.5*(each[1]+each[2])))
        proposals.append(torch.where(cnt>=2,med,z[i]))
        stats.append(dict(used=int((cnt>=2).sum()),err=float(err.max())))
    proposal=torch.stack(proposals);step=torch.where(valid,proposal-z,0.)
    def restrict(t):
        residual=t-z
        return torch.where(step*residual>0,residual.sign()*torch.minimum(step.abs(),residual.abs()),0.)
    hi=torch.stack(zoom);ok=valid&(hi>.01)&((hi-z).abs()<=.006*512/504)
    shift=torch.where(ok,hi-z,0.)
    safe=lambda q:torch.where(ok,torch.minimum(torch.maximum(s,torch.minimum(z,z+q)),torch.maximum(z,z+q)),z)
    selected=safe(shift)
    target=torch.where(ok,z+(s-z).clamp(-.006*512/504,.006*512/504),z)
    assert ((selected-z).abs()[valid]<=(target-z).abs()[valid]+1.e-7).all()
    dose=z.clone();swap=shift.clone()
    for i in range(3):
        gen=torch.Generator(device='cuda').manual_seed(140000+100*n+i)
        a=shift[i][ok[i]];swap[i][ok[i]]=a[torch.randperm(len(a),generator=gen,device=a.device)]
        val=(selected[i]-z[i]).abs()[ok[i]].double().mean()
        den=(target[i]-z[i]).abs()[ok[i]].double().mean()
        assert 0.<val<=den+1.e-8
        dose[i]=torch.lerp(z[i],target[i],float(val/den))
        assert abs(float((dose[i]-z[i]).abs()[ok[i]].double().mean()-val))<1.e-7
        stats[i].update(valid=int(ok[i].sum()),shift=float(val),dose=float(val/den))
    hist=read(J/'reports/137Symmetry/d608e39905b1/frozen.json')[str(n)][tag]
    sym=z+restrict(s)
    assert hist['model']==u and hist['hashes']['Solver']==k.rawsha(k.arr(sym))
    pred=[z,selected,z+shift,z+.5*shift,target,dose,safe(swap),sym]
    for t in pred:assert torch.equal(valid,(t>.01)&t.isfinite())
    assert ((selected-s).abs()[valid]<=(z-s).abs()[valid]+1.e-7).all()
    values={k0:k.arr(t) for k0,t in zip(NAMES,pred)}
    stamp=dict(front=h,model=u,code=P,tag=tag,probe=stats,hashes={name:k.rawsha(x) for name,x in values.items()})
    return w,values,stamp

import r48_eval as Q
from unittest.mock import patch
REFROOT=J/'reports/140Spectral/e32b63745997'
ROOT=J/'results/R144A'/P[:12]
KEEP=['Raw','Mid','High','Solver','Dose']
def write(d,x,f):
    if not d.exists():
        d.parent.mkdir(parents=True,exist_ok=True)
        obj=o.geometry.TriangleMesh(o.utility.Vector3dVector(np.asarray(x,dtype='f8')),o.utility.Vector3iVector(np.asarray(f,dtype='i4')))
        tmp=d.with_name('forming.ply')
        assert o.io.write_triangle_mesh(str(tmp),obj,write_ascii=False,compressed=False,write_vertex_normals=False)
        tmp.replace(d)
    obj=o.io.read_triangle_mesh(str(d))
    assert np.array_equal(np.asarray(obj.vertices),x) and np.array_equal(np.asarray(obj.triangles),f)
@torch.no_grad()
def build():
    path=J/'logs/144duA.log'
    assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+3200000000+560000000+190000000<=1024000000000
    eng.setup();k.precise();torch.set_num_threads(2)
    frozen=read(REFROOT/'frozen.json')
    result={}
    for n in S.DEV:
        for task,tag in TAGS:
            w,vals,lock=propose(n,task,tag)
            old=frozen[str(n)][tag]
            assert lock['model']==old['model'] and lock['hashes']==old['hashes']
            root=ROOT/tag/f'scan{n}'
            for name in KEEP:
                d=(J/f'results/{task}/scan{n}/{tag}' if name=='Raw' else root/name)
                mesh=d/'surface.ply'
                if name=='Raw':assert mesh.is_file()
                x,f=grid.merge(k.grid(w,vals[name]))
                write(mesh,x,f)
                result[f'{tag}/{n}/{name}']=dict(scan=n,tag=tag,name=name,model=old['model'],depth=old['hashes'][name],
                    path=str(d.relative_to(J)),mesh=sha(mesh),faces=len(f),points=len(x))
                print('BUILD144',n,tag,name,len(f),sha(mesh)[:16],flush=True)
            gc.collect();torch.cuda.empty_cache()
    assert len(result)==60
    index=ROOT/'frozen.json'
    R.put(index,dict(code=P,ref=sha(REFROOT/'frozen.json'),results=result,seed=23))
    print('FROZEN',sha(index),flush=True)
@torch.no_grad()
def check():
    pin=sha(ROOT/'frozen.json');req=read(ROOT/'frozen.json',pin);assert req['code']==P
    assert sha(Path(Q.__file__).resolve())=='5fff4b67e9b8696bebb601aa751e02ddddbeccdb5c1b74ee6f3e6083f69c0755'
    records=req['results'];rows=[]
    for n in S.DEV:
        for task,tag in TAGS:
            for name in KEEP:
                key=f'{tag}/{n}/{name}';line=records[key]
                d=R.checked(J/line['path'])
                def prediction(m,h):
                    assert m==n and h==pin and sha(d/'surface.ply')==line['mesh']
                    return line,d
                dst=ROOT/'eval'/tag/name
                Q.A.route(dst,{n:None},pin)
                with patch.object(Q.A.E,'prediction',prediction):
                    a=Q.measured(dst,n,pin)
                row=dict(scan=n,base=tag,name=name,**{i:float(a[i]) for i in ['keep','d2s_keep','s2d_keep','F1','F5','cap20']})
                if name=='Raw':
                    prior=J/f'results/{task}-score/dev/{tag}/fixed23/scan{n}/K5'
                    ref=Q.A.prove(prior);assert ref['mesh']==line['mesh']
                    assert max(abs(row[i]-float(ref[i])) for i in ['keep','d2s_keep','s2d_keep','F1'])<1.e-5
                print('CD144',n,tag,name,row['keep'],row['F1'],flush=True)
                rows.append(row);gc.collect();torch.cuda.empty_cache()
        R.table(ROOT/f'partial-{n}.csv',[a for a in rows if a['scan']==n])
    avg=S.summaries(rows,['base','name'],['keep','d2s_keep','s2d_keep','F1','F5','cap20'])
    tests=[]
    for _,tag in TAGS:
        def values(a):
            return np.array([[t[v] for v in ['keep','d2s_keep','s2d_keep','F1','F5','cap20']] for t in rows if t['base']==tag and t['name']==a])
        for other in KEEP:
            if other=='Mid':continue
            diff=(values(other)-values('Mid'))*np.array([1,1,1,-1,-1,1])
            e=diff[:,0]
            tests.append(dict(base=tag,other=other,**dict(zip(['gCD','acc','comp','f1','f5','cap20'],diff.mean(0).tolist())),wins=int((e>0).sum()),loo=float((e.sum()-e.max())/3)))
    dest=ROOT/'summary'
    for name,v in [('avg',avg),('tests',tests),('rows',rows)]:S.compact(dest/'short',name,list(v[0]),v,7)
    S.record(dest,dict(code=P,source=pin),dict(avg=avg,tests=tests,rows=rows))
if __name__=='__main__':
    assert __debug__
    build()
    check()
