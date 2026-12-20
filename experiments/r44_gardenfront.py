"""Preserve full FoV on the fixed K working grids for the wider Garden cameras."""
from . import r44_mipfront as F
from .r44_mipfront import Path,rec,torch,np,cv2,patch,argparse,cal,N
def grid(im,side):
    assert im.ndim==3 and im.dtype==np.uint8 and side in (672,1008)
    h,w=im.shape[:2]
    assert (h,w)==(3361,5187)
    return cv2.resize(im,(side,side*2//3),interpolation=cv2.INTER_AREA)
def main(pin,tag):
    F.M.configure();original=F.apply;identity=F.population
    src,meta=F.read('garden',pin,images=False)
    ka,ea=src[:2]
    assert len(ka)==N and len(ea)==N
    def apply(model,api,trip,side,source_hw=None):
        K,E,ims,h=trip;oh,ow=source_hw;H=side*2//3
        assert all(p.shape[:2]==(oh,ow) for p in ims)
        k=np.diag([side/ow,H/oh,1.])@K
        pixel=np.array([[0.,0.],[side-1.,0.],[0.,H-1.],[side-1.,H-1.],[side/2,H/2]])
        raw=(pixel+.5)*[ow/side,oh/H]-.5
        rays=lambda uv,A:np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(A).T
        for a,e in zip(k,E):
            j,=np.flatnonzero(np.all(ea==e,axis=(1,2)))
            np.testing.assert_allclose(a,cal.resize(ka[j],(oh,ow),(H,side)),rtol=1.e-11,atol=1.e-9)
            np.testing.assert_allclose(rays(pixel,a),rays(raw,ka[j]),rtol=0.,atol=1.e-10)
        imgs=[grid(x,side) for x in ims]
        return original(model,api,(k,E,imgs,h),side,source_hw=(H,side))
    def annotate(*args,**kw):
        q=identity(*args,**kw)
        assert q['source']==meta and q['scene']=='garden'
        return dict(q,grid_adapter=rec.sha(Path(__file__)),resampling='full-extent half-pixel INTER_AREA 672x448 1008x672')
    with patch.object(F,'apply',apply),patch.object(F,'resize_expected',grid),patch.object(F,'population',annotate):
        F.execute('garden',pin,tag)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pin',required=True);p.add_argument('--tag',default='grid1')
    a=p.parse_args();assert __debug__;main(a.pin,a.tag)
