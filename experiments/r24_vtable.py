"""24D3 tables: repeated-measures comparisons within camera, frame and parent, never treating rays as replications."""
from .r24_vstate import *
from collections import defaultdict
def grouping(D,keys):
    tab=defaultdict(list)
    for row in D:tab[tuple(row[k] for k in keys)].append(row)
    return tab
def merge(D,keys,size,values,worst='H'):
    result=[]
    for k,x in sorted(grouping(D,keys).items()):
        assert len(x)==size,(k,len(x))
        data={f:float(np.mean([y[f] for y in x])) for f in values}
        result.append(dict(**dict(zip(keys,k)),**data,H=max(y[worst] for y in x)))
    return result
def joint(n,src,states):
    p=rows(valid24(n,src,'pair.csv'));q=rows(valid24(n,states,'states.csv'));t=rows(valid24(n,states,'source.csv'))
    I={(int(r['cam']),r['arm']):r for r in q}
    A=grouping(t,['cam','arm']);obs=[];prior={}
    for r in p:
        v=int(r['cam']);k=r['arm']
        if v<0:
            prior[r['kind'],r['part']]=r;continue
        state=I[v,k];ctrl=A[str(v),k];assert len(ctrl)==3
        label={j:state[j] for j in ['op','motion','readout','pose','availability']}
        key=dict(scan=n,arm=k,cam=v,kind=r['kind'],part=r['part'],**label,
               **{j:int(state[j]) for j in ['seed','frame','used','valid','frame_source','added','eligible','over5']})
        pair={h:float(r[h]) for h in 'delta net5 L hurt rescue miss filled lost psnr ssim'.split()}
        pair['db']=pair['psnr']-float(prior[r['kind'],r['part']]['psnr'])
        pair['H']=100.*float(r['H'])
        pair.update(move=float(state['move']),src20=sum(int(y['move20']) for y in ctrl),src_early=sum(int(y['early5']) for y in ctrl),
                     src_psnr=float(np.mean([float(y['psnr']) for y in ctrl])),good=float(pair['delta']>1.e-10),bad=float(pair['delta']< -1.e-10))
        if not key['used'] or key['op']=='move' and key['availability']=='replay':assert abs(pair['delta'])<1.e-10
        obs.append(dict(**key,**pair))
    matches={(x['cam'],x['arm'],x['part'],x['kind']):x for x in obs}
    for x in obs:
        def get(k):return matches[x['cam'],k+'_'+x['op'],x['part'],x['kind']]
        null=get('replay' if x['pose']=='fit' else 'command_replay')
        x['inc']=x['delta']-null['delta']
        x['extra5']=x['net5']-null['net5']
        x['extra_db']=x['psnr']-null['psnr']
        x['vs_first']=x['delta']-get('first')['delta']
        x['vs_reverse']=x['delta']-get('reverse')['delta']
        if x['frame']==3 and x['readout']=='play':assert abs(x['vs_first'])<1.e-10
    assert len(obs)==24*len(TESTS)*8
    return obs
def run(src,states,out):
    a=lock24(src);b=lock24(states);D=[];hashes={}
    for n in NS:
        assert b24(n,src)[1]['prior']==b and b24(n,src)[1]['stage']==states
        d=outdir(n,out);x=joint(n,src,states);D.extend(x)
        table(d/'matched.csv',x)
        io.put(d/'sealed.json',dict(scan=n,prior=a,states=b,files={'matched.csv':io.sha(d/'matched.csv')},code=io.sha(Path(__file__))))
        hashes[str(n)]=io.sha(d/'sealed.json')
    r=folder('R24')/out
    values='delta L net5 H hurt rescue miss filled lost psnr db ssim good bad inc extra5 extra_db vs_first vs_reverse src20 src_early src_psnr valid used added eligible move over5'.split()
    values.remove('H')
    I=['arm','part','kind'];J=['motion','seed'];K=I+J+['scan']
    clips=merge(D,K,4,values)
    perseed=merge(clips,I+J,4,values)
    perframe=merge(D,I+J+['frame'],4,values)
    perview=merge(perseed,I+['motion'],2,values)
    motion=[x for x in clips if x['motion']!='stationary']
    scenes=merge(motion,I+['scan'],4,values)
    main=merge(scenes,I,4,values)
    files={}
    for name,x in [('clips',clips),('seeds',perseed),('commands',perview),('frames',perframe),('scenes',scenes),('main',main)]:
        table(r/(name+'.csv'),x);files[name+'.csv']=io.sha(r/(name+'.csv'))
    io.put(r/'verified.json',dict(prior=a,states=b,scans=hashes,files=files,code=io.sha(Path(__file__))))
    for x in main:
        if x['kind']=='median' and x['part']=='all':print(x['arm'],*[round(x[k],6) for k in 'delta H net5 inc added move'.split()])
    print('DONE',len(D),len(clips),len(perseed),len(main),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--src',default='24D3');p.add_argument('--out',default='24D3T')
    p.add_argument('--states',default='24D2');a=p.parse_args()
    run(a.src,a.states,a.out)

