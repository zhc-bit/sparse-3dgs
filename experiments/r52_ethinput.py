"""R52 read-in. Only exact archive checksums and three registered JPG pairs per scene.
All held JPEGs and all laser arrays stay compressed and unexamined until score-time.
"""
import os,sys,time,json,traceback
from pathlib import Path
from functools import lru_cache
from experiments import r46_ethsixinput as I
from experiments.r46_ethsixinput import rec,T,C
J=rec.checked(Path(os.environ['J']));D=J/'results/52'
SEL=D/'selection'
LOCK=rec.read(SEL/'protocol.json','e20c43bc0bec4a02624940d0c03f585ea11679219b88e58c259e6ef0977e37ab')
DATA=J/'data/52/eth3d'
ARCH=rec.checked(DATA/'archives')
ENGINE=rec.match(T.ROOT/'engineC/7zzs',I.TOOL)
META=rec.read(SEL/'cameras.json',LOCK['cameras'])['manifest']
TAGS={"electro":{"tags":{"electro/dslr_calibration_jpg/cameras.txt":"56d044063c3b89ee97b4a0d77fa5c392df6e21c471b2e5654da95aed72898de5","electro/dslr_calibration_jpg/images.txt":"ff56bd9a4584c318ac1bcaec575786d896fdc47dbc6821b35bf6a88d88ad2dc2","electro/dslr_calibration_undistorted/cameras.txt":"4e8dc767b98904b36aa16b700c25c597647f601e99dd114e696fef57d62db2a1","electro/dslr_calibration_undistorted/images.txt":"b941bec871d6149ff2b55f5693fbded2b0206baab5969621cb351006a05bd942"},"ids":[2,2,2],"calibs":6,"quality":0.5184377845519899,"inframe":1,"delta":0},"facade":{"tags":{"facade/dslr_calibration_jpg/cameras.txt":"c3627db99f9b9337bc5a51d64ef434f5ebddeada6ccf848311b6288e165d3b4e","facade/dslr_calibration_jpg/images.txt":"a54baa9d7bdf6d05bd8e7bd7a145d21e5b297c817ebb19ad4f87d77e74076735","facade/dslr_calibration_undistorted/cameras.txt":"d9efd7eabb12dcd410d6187536845583bddf852e7e9f402c7d99d1fb156e5dd2","facade/dslr_calibration_undistorted/images.txt":"87a937f712de8173979fadff7b844d45f61b62927b85ebd5fbf81eb0d41718be"},"ids":[1,1,1],"calibs":5,"quality":0.7031441812932406,"inframe":1,"delta":0},"playground":{"tags":{"playground/dslr_calibration_jpg/cameras.txt":"e272902cf7dd988b0d86fc917eb9ad808d11fc4bfcaa60728a8d10cd8d5df065","playground/dslr_calibration_jpg/images.txt":"6c4c050076651cecde1df9698f7b6f81478a8081841fa6229d365ca981d3fa85","playground/dslr_calibration_undistorted/cameras.txt":"10b48ff7b46ebd050c32531135811ba5dcdfe0396ddef25208312ae344fa791d","playground/dslr_calibration_undistorted/images.txt":"d0aba7b4fc06109a1c05aa22a34e08ef59b70241457efd48ae8b666ff3e34fc4"},"ids":[1,1,1],"calibs":5,"quality":0.504538476025496,"inframe":1,"delta":0},"relief":{"tags":{"relief/dslr_calibration_jpg/cameras.txt":"d700220838a8b94287285a48f0ab3bbd4eb6dce0d9d305821dbf7db6ccf89c87","relief/dslr_calibration_jpg/images.txt":"45350086d4a04d11d6eb8075a14865a4d5f9e2a8d9b868dece4d9ccb587cd5a0","relief/dslr_calibration_undistorted/cameras.txt":"c81c013fbcff9356b9986f5a825759898eefd7469fb2634f2b45061cc433e742","relief/dslr_calibration_undistorted/images.txt":"44416b46bd0b9fccacfb683128dd64b495bc4806e3d215e68cbea5eaf91ec6e7"},"ids":[0,0,0],"calibs":1,"quality":0.6669742973911637,"inframe":1,"delta":0},"relief_2":{"tags":{"relief_2/dslr_calibration_jpg/cameras.txt":"7d0f6a371d58689021e2309a5c2d000aa61bf7f6e2dd77166305d5e2010c83c4","relief_2/dslr_calibration_jpg/images.txt":"c92478f179b18e726bbd553ae53de63857834c42f65a89261e6b2ae2309f54e4","relief_2/dslr_calibration_undistorted/cameras.txt":"074b3eafc267e9fe40cacbb2afba828402f6ea7463530fe48425288cd9d7ddf7","relief_2/dslr_calibration_undistorted/images.txt":"1d6e30e5bde2b2501c114a71eeec6046494f2db398bd39ff68c29ee53d70373b"},"ids":[0,0,0],"calibs":1,"quality":0.654016644587103,"inframe":1,"delta":0},"terrains":{"tags":{"terrains/dslr_calibration_jpg/cameras.txt":"6e055cc596332d2e208dd89739d771c548b4c11b64fb990fabb52efa05f169a3","terrains/dslr_calibration_jpg/images.txt":"ecb6e1f51c1b18f62644ab341b93a17f7b73583fc9a6d590ddb86ae6e5c4159c","terrains/dslr_calibration_undistorted/cameras.txt":"e26f1c64502b91a186de7b262065dec96bb50e2bef98e7d54bbfb43f403db937","terrains/dslr_calibration_undistorted/images.txt":"48067ff68c21c031cde33c7828b104f1172c56c67509a5ba767a1996924c1cdb"},"ids":[0,0,0],"calibs":2,"quality":0.6572636836885553,"inframe":1,"delta":0}}
NAMES=tuple(sorted(META))
assert set(NAMES)==set(TAGS) and len(NAMES)==6 and __debug__
I.ROOT=DATA/'sources'
I.PLAN={s:dict(META[s],**TAGS[s]) for s in NAMES}
I.PINS={s:META[s]['pins'] for s in NAMES}
T.ROOT=ARCH
@lru_cache(None)
def safe(scene,kind):
    assert scene in NAMES and kind in I.PINS[scene]
    p=rec.match(T.loc(scene,kind),I.PINS[scene][kind])
    receipt=rec.read(p.with_suffix('.7z.receipt.json'))
    assert receipt['hash']==I.PINS[scene][kind] and receipt['bytes']==p.stat().st_size==T.SIZES[scene][kind]
    assert receipt['url']=='https://www.eth3d.net/data/'+p.name
    return ENGINE,p
I.safe_archive=safe
def validate(s):
    d=I.here(s)
    q=rec.verify(d)
    choice=q['request']['choice']
    assert choice['source']==META[s]['source'] and abs(choice['unit']-META[s]['unit'])<1e-10
    assert [a[1] for a in choice['held']]==[a[1] for a in META[s]['held']]
    assert max(abs(a[0]-b[0]) for a,b in zip(choice['held'],META[s]['held']))<1e-10
    assert set(choice['source']).isdisjoint(k for _,k in choice['held'])
    p=rec.read(d/'unit.json')
    assert len(p['photos'])==3 and p['name']==s.replace('_','')+'unit'
    for i,j in enumerate(p['photos']):assert rec.match(d/f'src{i}.png',j['sha256'])==Path(j['file'])
    print('ETH52_SEAL',s,rec.sha(d/'verified.json'),choice['source'],len(choice['held']),flush=True)
    return d
def step(s,mode):
    assert s in NAMES and mode in ['inputs','depth','check']
    if mode=='check':validate(s);return
    kinds=['undistorted','jpg'] if mode=='inputs' else ['depth']
    for kind in kinds:
        z=T.fetch((s,kind))
        assert z['hash']==I.PINS[s][kind]
        print('ETH52_ARC',s,kind,safe(s,kind)[1].stat().st_size,z['hash'],flush=True)
    if mode=='inputs':
        if not (I.here(s)/'verified.json').exists():
            real=I.rgb
            def source(scene,kind,name,hw):
                assert scene==s and name in META[s]['source']
                return real(scene,kind,name,hw)
            try:
                I.rgb=source
                I.choose(s)
            finally:I.rgb=real
        validate(s)
if __name__=='__main__':
    I.cv2.setNumThreads(1)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    todo=NAMES if len(sys.argv)==2 else sys.argv[2].split(',')
    errors=[]
    for name in todo:
        try:step(name,sys.argv[1])
        except Exception:
            errors.append(name);traceback.print_exc()
    if errors:raise RuntimeError(errors)
    print('ETH52_ALL',sys.argv[1],len(todo),rec.sha(Path(__file__)),flush=True)
