"""23D2. External evaluation of an already locked factorial of Gaussian actions."""
from .r23_attributes import *
from .r23_evaluate import external,score_render
from .r23_pair import rows
from .r21_bound import eval_pair
from itertools import permutations
def checks(src):
    h={}
    for n in NS:
        d,q,k=bundle23(n,src)
        assert q['code']==io.sha(Path(__file__).with_name('r23_attributes.py'))
        for f,b in q['files'].items():io.verified(d/f,b)
        assert len(rows(d/'states.csv'))==2*len(TARGETS)*len(CODES)
        assert all(bundle23(n,s)[2]==p for s,p in q['prior'].items())
        h[str(n)]=k
    return h
def factorial(meta,info):
    rows=[]
    for kind,part in info['b000']:
        numbers={key:v[kind,part] for key,v in info.items()}
        for metric in ('L','net5','H','miss','psnr','ssim'):
            vals={key:vals[metric] for key,vals in numbers.items()}
            sign=-1. if metric in ('L','H','miss') else 1.
            values=np.zeros(3)
            for perm in permutations(range(3)):
                key=['0']*3;prev=vals['b000']
                for idx in perm:
                    key[idx]='1';cur=vals['b'+''.join(key)]
                    values[idx]+=sign*(cur-prev)/6.
                    prev=cur
            delta=sign*(vals['b111']-vals['b000'])
            assert abs(delta-values.sum())<1.e-7
            rows.append(dict(**meta,kind=kind,part=part,metric=metric,base=vals['b000'],gain=delta,
                center=values[0],orientation=values[1],scale=values[2]))
    return rows
def compare(meta,parts,G,Z,M,V,Y):
    # Attribution of gain to rays where representation effects agree and disagree.
    err=lambda x:(x-Y).abs().clamp_max(200)
    g0=err(G);g1=err(Z);m0=err(M);m1=err(V)
    both=torch.isfinite(G)&torch.isfinite(Z)&torch.isfinite(M)&torch.isfinite(V)
    g=(g1<=5).int()-(g0<=5).int()
    m=(m1<=5).int()-(m0<=5).int()
    base=(g+1)*3+(m+1)+9*both.int()
    rows=[]
    for part,w in parts.items():
        j=base[w].long()
        sums=[torch.bincount(j,weights=x[w],minlength=18).cpu().tolist() for x in (torch.ones_like(g0),g0-g1,m0-m1,g0,g1,m0,m1)]
        for a,(cnt,Ggain,Mgain,b,c,d,e) in enumerate(zip(*sums)):
            rows.append(dict(**meta,part=part,shared=a//9,gauss=(a%9)//3-1,mesh=a%3-1,N=int(cnt),
                    dg=Ggain,dm=Mgain,g0=b,g1=c,m0=d,m1=e))
    return rows
@torch.no_grad()
def run(n,out,src,sigs):
    t=time.monotonic();precision();torch.set_num_threads(2)
    d=output(n,out);w,z0,g=getbase(n);dd,source,sig=bundle23(n,src)
    assert sig==sigs[str(n)]
    sign={(x['mode'],int(x['cam']),x['attribute']):x['state'] for x in rows(dd/'states.csv')}
    R,A,Y,p,metadata,sides,keep=external(n,d)
    parts={k:p[k] for k in ('all','object','hidden')}
    stats_out=[];images=[];attribution=[];pairs=[];summary=[];files={}
    def evaluate(name,obj):
        r,m,e=score_render(n,name,obj,sides,keep,d);files[name+'.npz']=io.sha(d/(name+'.npz'))
        images.extend(r)
        return {'median':m,'expected':e},float(np.mean([v['psnr_db'] for v in r])),float(np.mean([v['ssim_rgb'] for v in r]))
    base={'normal':evaluate('normal',g),'thin':evaluate('thin',opacity(g))}
    cache={};refs={}
    for label,s in SOURCES.items():
        path,x,he=bundle23(n,s+'Eval');refs[s+'Eval']=he
        assert x['source']==source['prior'][s]
        hp=io.verified(path/'hits.npz',x['files']['hits.npz'])
        p0,q,_=bundle23(n,POLICIES[label])
        choices=rows(io.verified(p0/'choices.csv',q['files']['choices.csv']))
        locked={int(x['pair']):x for x in choices if x['method']=='risk20'}
        cache[label]=(hp,locked)
    for label,v,collection in list_states(n,w,z0,g):
        hp,locked=cache[label];j=TARGETS.index(v)//2;pick=locked[j]
        chosen=int(int(pick['choice'])==v);accepted=int(int(pick['optional'])==v)
        meta=dict(scan=n,mode=label,cam=v,pair=j,chosen=chosen,accepted=accepted)
        with np.load(hp) as f:
            get=lambda k:T(f[k],torch.float64)
            old_g=get('median_std');old_mesh=get('mesh_std')
            new_g=get('median_cam'+str(v));new_mesh=get('mesh_cam'+str(v))
            expected=get('expected_cam'+str(v))
        assert torch.equal(old_g,base['normal'][0]['median'])
        pairs.extend(compare(meta,parts,old_g,new_g,old_mesh,new_mesh,Y))
        info={}
        for k,obj in collection.items():
            assert digest(obj)==sign[label,v,k]
            key=label+str(v)+'_'+k
            ref=base['thin' if k=='thin' else 'normal']
            data,psnr,ssim=base['normal'] if k=='b000' else evaluate(key,obj)
            if k=='b111':
                assert torch.equal(new_g,data['median']) and torch.equal(expected,data['expected'])
            info[k]={}
            for kind,z in data.items():
                ref_z=ref[0][kind]
                for item in eval_pair(n,k,z,Y,ref_z,parts):
                    part=item['part'];sel=parts[part]
                    row=dict(**item,kind=kind,mode=label,cam=v,pair=j,chosen=chosen,accepted=accepted,
                        psnr=psnr,ssim=ssim,delta_psnr=psnr-ref[1],delta_ssim=ssim-ref[2],
                        delta=item['baseline']-item['L'],miss=int((sel&~z.isfinite()).sum()))
                    info[k][kind,part]=row;stats_out.append(row)
        attribution.extend(factorial(meta,info))
        for name,tab in [('attribute',stats_out),('rgb',images),('components',attribution),('disagreement',pairs)]:table(d/(name+'.csv'),tab)
        io.put(d/'progress.json',dict(scan=n,mode=label,cam=v,inputs=sigs,files=files))
        print('TEST',n,label,v,round(info['b111']['median','all']['delta'],6),round(time.monotonic()-t,2),flush=True)
    for mode in SOURCES:
        for k in CODES:
            for kind in ('median','expected'):
                for part in parts:
                    subset=[x for x in stats_out if x['mode']==mode and x['arm']==k and x['kind']==kind and x['part']==part]
                    assert len(subset)==8
                    for policy in ['uniform','chosen','accepted']:
                        sel=subset if policy=='uniform' else [x for x in subset if x[policy]]
                        b=8 if policy=='uniform' else 4
                        vals={tag:sum(x[tag] for x in sel)/b for tag in ['delta','rel','net5','hurt5','save5','delta_psnr','delta_ssim','lost','filled']}
                        summary.append(dict(scan=n,mode=mode,arm=k,kind=kind,part=part,policy=policy,
                           count=len(sel),worst=max([x['H'] for x in sel]+[0]),**vals))
    table(d/'scene.csv',summary)
    for f in ['scene.csv','attribute.csv','rgb.csv','components.csv','disagreement.csv','knn-cost.json']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,prior=sigs,reference=metadata,checks=refs,files=files,code=io.sha(Path(__file__)),
            elapsed=time.monotonic()-t))
    print('DONE',n,len(stats_out),len(images),len(attribution),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    p.add_argument('--src',default='23D1R');p.add_argument('--out',default='23D2');a=p.parse_args()
    sigs=checks(a.src)
    for n in a.scan:run(n,a.out,a.src,sigs)
