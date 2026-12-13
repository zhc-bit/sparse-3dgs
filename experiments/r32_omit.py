"""32B5. Match the historical camera apertures using two input images only.
Read the third camera calibration, without loading a held image, features or geometry.
The same prediction and restoration protocol as the uncropped cameras applies.
"""
from .r32_loo import *
from . import r32_loo as pair
from .r32_native import matched,previous
from unittest.mock import patch
from functools import partial
def calibration_only(n,v,w,box):
    assert not box
    base=rig(n,v,w,False);line=previous(n)/'native/sparse/0'
    lenses={int(x[0]):x for x in (y.split() for y in (line/'cameras.txt').read_text().splitlines() if 'PINHOLE' in y)}
    info=next(y.split() for y in (line/'images.txt').read_text().splitlines() if y.endswith(f'{v:06d}.png'))
    lens=lenses[int(info[8])]
    assert tuple(map(int,lens[2:4]))==(1160,870)
    fx,fy,cx,cy=map(float,lens[4:])
    K=np.diag([672./1160.,504./870.,1.])@np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
    return [(K,e) for _,e in base]
@torch.no_grad()
def predict(n,tag,source,model,api):
    t=time.monotonic();precise();d=out(n,tag);files={};stats=[];details=[];meta={}
    q=receipt(n,source);assert q[1]['image_input']=='matcha_internal'
    for v in SOURCES:
        def select(scan,ids,box):
            assert scan==n and len(ids)==2 and v not in ids and not box
            return matched(scan,ids)[0]
        with patch.object(pair,'raw',select),patch.object(pair,'apply',partial(apply,source_hw=(870,1160))),patch.object(pair,'rig',calibration_only):
            meta[str(v)]=pair.scan_pair(n,v,tag,source,model,api,False,files,d,stats,details)
    assert len(stats)==42 and len(details)==9
    finish(n,tag,d,files,__file__,front=front_hash(),caller=io.sha(Path(pair.__file__)),source=q[2],inputs=source,
           box=False,variants=meta,seconds=time.monotonic()-t)
    print('DONE',n,len(stats),len(details),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--out',required=True);p.add_argument('--source',default='32A2');a=p.parse_args()
    precise();model,api,_=setup()
    for n in a.scan:predict(n,a.out,a.source,model,api)
