"""Post-build replay of source-only K5 remeasurement. Never change fields or apply a new gate."""
import r52_keth as E
from r52_keth import R,J,Z,I,k,B,sha,read,Path,torch,np,patch,gc
from experiments import r33_challenge as S
import sys
DEST=J/'reports/52/funnel'
PROGRAM=sha(Path(__file__))
def num(x):return int(x.sum().item())
def med(x,m):
    a=x[m]
    return float(a.median()) if a.numel() else None
def one(tag,i,j,a,z,w,kv,orig,back):
    P=S.grid_33(w,kv,z,i,j)
    a1=S.position(P,z[i]+.001)[0];a2=S.position(P,z[i]-.001)[0]
    # Two normalized millimeters, the minimum rival offset used in the uniqueness test.
    shift=torch.linalg.vector_norm(a1-a2,dim=-1)
    masks=[a['ok'],a['d'].abs()<11.9,a['score']<.32,a['uniqueness']>.04,a['gap'].abs()<15.,
           (a['one']-a['other']).abs()<=1.,a['held_score']<.38,S.sample(back['folded'].float(),a['q'],'nearest')>.5,a['fb']<1.5]
    names=['inside','interior','ncc','unique','gap','split','held','reverse','cycle']
    out=dict(arm=tag,i=i,j=j,total=z[i].numel(),init_anchors=num(orig[i]))
    m=torch.ones_like(masks[0]);at=None
    for s,x in zip(names,masks):
        m=m&x;out[s]=num(m)
        if s=='ncc':at=m
        if s in ('gap','held','cycle'):
            assert torch.equal(m,a[dict(gap='valid',held='folded',cycle='cycle')[s]])
    out.update(uniq_only=num(a['ok']&masks[3]),gap_only=num(a['ok']&masks[4]),
        anchor_cycles=num(a['cycle']&orig[i]),sens2px=med(shift,a['ok']),sens_ncc=med(shift,at),
        below_quarter=num(at&(shift<.25)),below_half=num(at&(shift<.5)),sep=med(a['uniqueness'],at),
        abs_gap=med(a['gap'].abs(),at),z_med=med(z[i],a['ok']))
    return out
@torch.no_grad()
def scene(s):
    d=E.DEST/s;dst=DEST/s
    spec=dict(s=s,parent=E.verify(s),code=PROGRAM,meaning='All masks cumulative in a fixed diagnostic order. inside means visible with score below 1.2. Not a causal attribution. Gaps and displacement in normalized mm. No held inputs.')
    if (dst/'verified.json').exists():R.verify(dst,spec);return
    req,trip,*_=E.state(s);assert req==read(d/'request.json')
    raw,_,f,*_=I.evidence(d/'inputs')
    kv=k.T(trip[0]);im=k.T(np.stack(trip[2]))/255.
    rows=[];summary=[]
    for tag in E.ARMS:
        w=I.loadcenter(raw,f,d/'centers'/s,tag)
        a=B.load(d/('move-'+tag)/'state.npz');z=k.T(a['z'])
        snap=d/('snapshot-'+tag);q=read(snap/'verified.json')
        assert k.rawsha(a['z'])==q['request']['proposal']
        bank={};stack=B.rm.stack_33
        def record(w0,t):
            bank.update(t)
            return stack(w0,t)
        with patch.object(B.rm,'stack_33',record):
            p=k.measure39(0,w,kv,im,z)
        assert len(bank)==6
        with np.load(snap/'measurement.npz',allow_pickle=False) as data:
            assert np.array_equal(data['valid'],k.arr(p['cycle_valid']))
            assert int(data['valid'].sum())==q['direct']
            np.testing.assert_allclose(data['d'],k.arr(p['cycle']),rtol=0,atol=1.e-5)
            for (i,j),v in bank.items():
                for key in ('folded','cycle'):assert np.array_equal(data[f'e{i}{j}_{key}'],k.arr(v[key]))
                rows.append(dict(scene=s,**one(tag,i,j,v,z,w,kv,f['keep'],bank[j,i])))
        part=rows[-6:]
        cols='total init_anchors inside interior ncc unique gap split held reverse cycle anchor_cycles below_quarter below_half'.split()
        totals={key:sum(r[key] for r in part) for key in cols}
        for key in ['sens2px','sens_ncc','sep','abs_gap','z_med']:
            x=[r[key] for r in part if r[key]!=None]
            totals[key]=float(np.median(x)) if x else None
        summary.append(dict(scene=s,arm=tag,unit=req['unit'],fused=q['direct'],original=q['counts']['original'],extra=q['counts']['extra'],conflict=q['counts']['disagree'],**totals))
        print('GATES52',s,tag,*[totals[x] for x in cols[2:11]],q['direct'],flush=True)
        print('SHIFT52',s,tag,*[round(totals[x] or 0.,6) for x in ['sens2px','sens_ncc','sep','abs_gap','z_med']],flush=True)
        del p,bank,a;gc.collect()
    R.table(dst/'edges.csv',rows);R.table(dst/'summary.csv',summary);R.put(dst/'summary.json',summary)
    R.seal(dst,spec,[dst/p for p in ('edges.csv','summary.csv','summary.json')])
    R.verify(dst,spec)
if __name__=='__main__':
    E.init();k.precise();k.reset39()
    for s in sys.argv[1:] or Z.NAMES:
        scene(s);gc.collect()
