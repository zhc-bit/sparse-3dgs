"""45G1. Test padding, depth inversion, boundary protection, K5 file counts and swap indices before scoring."""
from . import r46_matread as M
from .r46_matread import U,torch,cv2,np,rec,DEV,table
from tempfile import TemporaryDirectory
def check():
    assert __debug__;cv2.setNumThreads(1)
    rgb=np.zeros((2,512,512,3),dtype="f4");disp=np.full((2,128,128),-3,dtype="f4")
    rgb[0,64:448]=.25;rgb[1,64:448]=.75
    disp[0,16:112]=.5;disp[1,16:112]=-2.
    with TemporaryDirectory(dir=U.HOME) as temp:
        p=U.Path(temp)
        with rec.produce(p/"prediction.npz") as o:np.savez(o,rgb=rgb,disp=disp)
        call=dict(directory=".",D=1.5,rgb=U.tag(rgb),disp=U.tag(disp))
        for i in range(2):
            x,d,y=U.decode(p,call,i)
            assert np.max(np.abs(x-(.25+.5*i)))<1.e-6
            assert np.max(np.abs(y-(3. if not i else 0.)))<1.e-6
    mask=np.ones((3,5),dtype=bool);mask[:,1]=False
    y=torch.full(mask.shape,1000.,dtype=torch.float64)
    z=torch.full_like(y,1.);z[:,0]=0.;z[:,2]=1.01
    scores=M.depth(M.depths(z),y,dict(a=torch.as_tensor(mask),b=torch.as_tensor(~mask),c=torch.zeros_like(y,dtype=torch.bool)))
    assert scores["a_n"]==12 and scores["a_hit5"]==.5 and scores["a_hit20"]==.75 and abs(scores["a_L200"]-52.5)<1.e-10
    assert scores["b_miss"]==0 and scores["c_n"]==0 and "c_hit20" not in scores
    for n in DEV:
        src=U.S.path("ctrl1",n,"k5");rec.match(src/"verified.json",U.KPINS[str(n)]);rec.verify(src)
        rows=table(src/"hash.csv");assert len(rows)==4
        checks=[]
        for r in rows:
            z,low=U.mask(src,r)
            same=np.zeros((1200,1600,3),"f4");same[z]=low
            f=U.Edit(z,low);o=f.result(same)
            assert np.array_equal(o["Smooth"],low)
            same[:]=.5;o=f.result(same)
            assert np.array_equal(o["Smooth"],o["Shrink"]) and np.array_equal(o["Video"],low)
            checks.append([int(r["camera"]),len(low),int((f.g[:,0]>0).sum())])
            del f,o
        print("MAT_BASE",n,checks,flush=True)
    print("MAT_DECODE_PASS",flush=True)
if __name__=="__main__":check()
