"""20D2. Pre-registered fixed parent and extension combinations. No labels."""
from .r19_parts import recovery,masks19,compact,original,base,folder,NS,io,Path,time,torch,np,argparse,scoped,geometry,cast,to
from .r19_export import checked
COMBOS=['one_phase','one_buffer','intra_phase','both_quad','both_phase','both_buffer','anchor_phase','sanchor_phase']
STAGES=['20B','20C2','20C3']
def bank20(n,stage):
    r=folder('R20');key=f'scan{n}';q=io.read(r/stage/key/'sealed.json')
    lock=r/('6F'+stage)/'frozen.json'
    assert io.read(lock)[key]==q['bank']
    return q['bank'],io.sha(lock)
def tails(n):
    v,m,a,h=masks19(n,'19C1')
    out={key:compact(v['X'],v['F'][m['flat'][name]]) for key,name in [('quad','quad_raw'),('phase','allthree_phase')]}
    cb,_,tag,hh=recovery(n)
    assert a['parents']==tag['parents']
    out['buffer']=cb('allthree_buffer_full')
    return out,[h,hh],a['parents']['flat']
def run(n,out):
    st=time.monotonic();d=folder('R20')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    f,h1=bank20(n,'20B');u,h2=bank20(n,'20C2')
    b=base(n);tail,h,p=tails(n)
    assert f['flat']==p and f['x_pair_mix']==u['x_pair_mix']==b['x_pair_mix']
    for name in COMBOS:
        key,kind=name.split('_')
        src=(f if key=='one' else u)[key]
        checked(d,name,b,original(src),[tail[kind]])
        print('JOIN',n,name,b[name]['faces'],round(time.monotonic()-st,2),flush=True)
    io.put(d/'sealed.json',dict(scan=n,source=[h1,h2],tail=h,flat=p,arms=COMBOS,bank=b,files={},
              code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,len(COMBOS),round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='20D2')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.out)
