"""R173, CPU, no new rendering. Replace ONLY the moving mesh panel of scene 69.

make|verify --out "$J/out/reels/showcase-r2" [--r1-sha H --two-sha H]
Use the same V, J, X, REEL, SHOWCASE, SNOWTWO as the sealed V100 clips.
"""
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
import argparse
import hashlib
import os
import tempfile
import time

HERE = Path(__file__).absolute()
SHOWCASE = '4498d7dd8fb67541313bd774697da60cad5005336a26c1150b337af874505652'
SNOWTWO = '6223d007de32f90d662c745291f0ad9492469508cfd8e1033713a70dff523d89'
SNOW = '1f5afa445e1032a5a08b4afc8ed449889b91af9db24df3e634ee624b0eb1049b'
RULES = '0e50ed038fbe84c360870eb74713bc066970e661e6f3d41b1939e33436bf60e5'
R1 = '9f3f2ffc14a39892287d41578c0b51bc3bd037683bbffafdf0594a43105a9b43'
TWO = '86db207ee84187d7d098e06acbed08a49c32c13ca95aff4b7b758b808686feba'
NAME = 'scan69.mp4'
OUT = 'out/reels/showcase-r2'


def module(key,pin):
    path = Path(os.environ[key])
    raw = path.read_bytes()
    if not path.is_absolute() or path.resolve()!=path or hashlib.sha256(raw).hexdigest()!=pin:
        raise ValueError('module digest or path '+key)
    m = ModuleType(path.stem)
    m.__file__ = str(path)
    exec(compile(raw,str(path),'exec'),vars(m))
    return m


S,T = module('SHOWCASE',SHOWCASE),module('SNOWTWO',SNOWTWO)
R = S.R
safe,need,sha,sig,read = R.safe,R.need,R.sha,R.sig,R.read
av,np,cv = R.av,R.np,R.cv2
# Retain the original SPS/PPS including CRF-dependent pic_init_qp_minus26.
# Limit the quantizer to keep the second-generation error small.
ENC = dict(R.C.PARAMS,**{'x264-params':'qpmax=9:qpmin=1'})
RECT = (960,180,960,720)


def pinned(path,h):
    raw = path.read_bytes()
    need(R.digest(raw)==h,('source pin',path))
    return R.C.json.loads(raw)


def sources(j):
    root = safe(j,'out/reels/showcase-r1')
    mp = safe(root,'manifest.json')
    r1 = pinned(mp,R1)
    need(r1['receipts'] is True and not r1['base'] and r1['script']==SHOWCASE
         and r1['schema']=='R173-showcase-v1' and r1['reel']==T.REEL and r1['codec']==R.CODEC,
         'r1 verification')
    old = []
    for i,n in enumerate(S.ORDER):
        f,receipt = S.source(j,n,[],True)
        need(receipt==r1['sources'][i],('r1 clip or V100 receipt changed',n))
        old.append(f)
    primary = safe(root,S.MAIN)
    prior_main = r1['files'][S.MAIN]
    need(sha(primary)==prior_main['sha256'] and primary.stat().st_size==prior_main['bytes']
         and prior_main['blocks']==[b for r in r1['sources'][:5] for b in r['overview']['blocks']]
         and S.packets(primary,prior_main['blocks'])==r1['edges'],'r1 assembly')
    rec = r1['sources'][3]
    need(S.ORDER==(24,114,55,69,37) and rec['scan']==69 and rec['folder']==T.CLIP,'showcase scene order')
    two = safe(j,'out/snowreel-two-r1')
    dest = safe(two,'deliver')
    proof = pinned(safe(dest,'manifest.json'),TWO)
    req = read(safe(two,'request.json'))
    raw = safe(j,'out/video-v100/'+T.CLIP)
    frames = read(safe(raw,'cameras/local.json'))['frames']
    scene = NS(root=raw,frames=frames,pins=req['pins'])
    need(os.environ.setdefault('SNOW_SHA',SNOW)==SNOW and req['renderer']==SNOW and
         req['script']==SNOWTWO and req['mode']=='two' and sig(req)==proof['request'],'two renderer')
    # Rebuild the request from signed receipts, all segment cameras, keyframes
    # and input pins. No load_scene, rendering, training or selection rerun.
    exact,_ = T.inputs(j,scene,'two')
    sel = req['selection']
    rule = pinned(safe(j,'out/snowrules-r1/summary.json'),sel['summary_sha'])
    need(rule['script']==RULES and rule['renderer']==SNOW and rule['pins']==req['pins'] and
         rule['records']['two']==sel['record'] and sel['record']['config']==[4,True,12]
         and sel['rule']=='two' and dict(exact,selection=sel)==req,'two request/selection')
    src = read(safe(old[3].parent,'manifest.json'))['source']
    need(all(src[k]==v for k,v in exact['source'].items()) and src['pose_list']==sig(frames)
         ==proof['pose_list'] and src['mesh']==proof['mesh'] and
         exact['rect']['comparison'][1]==list(RECT),'same RGB source, model, camera and panel')
    parts = [T.chunk(two,i,None,scene,req,None,False) for i in T.STARTS]
    need(T.finish(dest,parts,req,False)==TWO,'two delivery')
    rows = [r for _,q in parts for r in q['frames']]
    prior = safe(j,'out/snowreel-phong-r1')
    before = read(safe(prior,'deliver/manifest.json'))
    original = []
    for start,pin in zip(T.STARTS,before['segments']):
        original.extend(pinned(safe(prior,f'segments/{start:03d}/complete.json'),pin)['frames'])
    need(len(rows)==len(original)==240 and sig(original)==sel['previous_digest']==before['frames']
         and before['pose_list']==sig(frames),'flat reference')
    for i,(row,flat) in enumerate(zip(rows,original)):
        s = row['stats']
        a = s['candidate']
        need(flat['frame']==s['frame']==a['frame']==row['frame']==i and
             flat['camera']==s['camera']==a['camera']==row['camera']==sig(frames[i]) and
             flat['flat']==row['flat'] and s['added']==a['stages'][2]-s['stages'][2]>=0,
             ('camera order or disappearing support',i))
    comp = safe(dest,'comparison.mp4')
    S.packets(comp,proof['products']['comparison.mp4']['blocks'])
    pins = {mp:R1,primary:prior_main['sha256'],safe(dest,'manifest.json'):TWO,safe(two,'request.json'):sha(two/'request.json'),
            comp:proof['products']['comparison.mp4']['sha256']}
    for path,item in zip(old,r1['sources']):
        pins[path] = item['overview']['sha256']
        pins[safe(path.parent,'manifest.json')] = item['manifest']
    return NS(r1=r1,old=old,comp=comp,src=src,frames=frames,proof=proof,sel=sel,pins=pins,
              inputs=req['pins'],added=[r['stats']['added'] for r in rows])


def joint(first,second):
    """Decoded display index i has original PTS (60+i)/30 and candidate PTS i/30."""
    with ExitStack() as stack:
        streams = []
        for path,skip in ((first,60),(second,0)):
            f = stack.enter_context(av.open(str(path)))
            s = R.packets(f,R.HD)
            need(s.frames==skip+240 and s.start_time==0,'input span')
            stream = f.decode(video=0)
            for t in range(skip):
                q = next(stream)
                need(q.pts*q.time_base==Fraction(t,30),'title PTS')
            streams.append(stream)
        for i in range(240):
            a,b = (next(it) for it in streams)
            need(a.pts*a.time_base==Fraction(i+60,30) and b.pts*b.time_base==Fraction(i,30)
                 and a.format.name==b.format.name=='yuv420p' and a.width==b.width==1920 and
                 a.height==b.height==1080 and a.color_range==b.color_range and
                 a.colorspace==b.colorspace,('unaligned source',i))
            yield i,a,b
        need(all(next(it,None) is None for it in streams),'extra source frame')


def splice(a,b):
    """Packed yuv420p arrays. No RGB round trip, scaling, blend, filtering or warp."""
    left = a.to_ndarray(format='yuv420p').copy()
    right = b.to_ndarray(format='yuv420p')
    need(left.shape==right.shape==(1620,1920),'YUV size')
    left[180:900,960:] = right[180:900,960:]
    uv,inp = (x[1080:].reshape(2,540,960) for x in (left,right))
    uv[:,90:450,480:] = inp[:,90:450,480:]
    return left


def encode(inputs,dst):
    with av.open(str(dst),'w',format='mp4',options={'movflags':'faststart'}) as f:
        s = f.add_stream('libx264',rate=30,options=ENC.copy())
        s.width,s.height = R.HD
        s.pix_fmt = 'yuv420p'
        s.time_base = Fraction(1,30)
        for i,a,b in joint(inputs.old[3],inputs.comp):
            x = av.VideoFrame.from_ndarray(splice(a,b),format='yuv420p')
            x.pts,x.time_base = i,Fraction(1,30)
            for packet in s.encode(x):
                f.mux(packet)
            if i%60==0:
                print('MOTION',i,flush=True)
        for packet in s.encode():
            f.mux(packet)


def intro(src,dst):
    """Copy exactly the leading closed GOP, then join with the new motion."""
    with av.open(str(src)) as f,av.open(str(dst),'w',format='mp4',options={'movflags':'faststart'}) as out:
        s = R.packets(f,R.HD)
        target = out.add_stream_from_template(s)
        for i,q in enumerate(f.demux(s)):
            need(q.pts==q.dts and q.pts*q.time_base==Fraction(i,30),'intro clock')
            if i==60:
                need(q.is_keyframe,'open motion')
                return
            q.stream = target
            out.mux(q)
    raise ValueError('truncated intro')


def difference(a,b):
    err = cv.absdiff(a,b)
    mae = cv.norm(err,cv.NORM_L1)/err.size
    rms = cv.norm(err,cv.NORM_L2)/(err.size**.5)
    frac = np.count_nonzero(err>4)/err.size
    return dict(mae=round(mae,7),rmse=round(rms,7),over4=round(frac,8),peak=int(err.max()))


def compare(inputs,path):
    rows = []
    stream = joint(inputs.old[3],inputs.comp)
    def take(decoded):
        if len(rows)<60:
            rows.append(None)
            return
        i,a,b = next(stream)
        need(i==len(rows)-60,'trim drift')
        x = a.to_ndarray(format='rgb24')
        y = b.to_ndarray(format='rgb24')
        blocks = dict(left=(x[180:900,:960],decoded[180:900,:960]),
                      right=(y[180:900,960:],decoded[180:900,960:]),
                      top=(x[:180],decoded[:180]),bottom=(x[900:],decoded[900:]))
        q = {k:difference(*pair) for k,pair in blocks.items()}
        for k,d in q.items():
            need(d['mae']<1 and d['rmse']<2 and d['over4']<.02 and d['peak']<32,
                 ('excessive re-encoding error',i,k,d))
        rows.append(dict(frame=i,camera=sig(inputs.frames[i]),errors=q))
    try:
        proof = R.inspect(path,[60,240],size=R.HD,consume=take)
        need(len(rows)==300 and next(stream,None) is None and
             proof['blocks'][0]==inputs.r1['sources'][3]['overview']['blocks'][0],'intro or span')
    finally:
        stream.close()
    worst = {}
    for zone in rows[-1]['errors']:
        stats = [r['errors'][zone] for r in rows[60:]]
        worst[zone] = {k:max(t[k] for t in stats) for k in stats[0]}
    print('RGB_ERRORS',worst,flush=True)
    return proof,dict(worst=worst,frames=rows[60:],unit='decoded RGB code values, 0 to 255')


def notes(files,error):
    out = ['# Pile · DTU 五景展示 r2','',
           '1920 × 1080，30 fps，无声。每景前 2 秒为三张实拍，后 8 秒为同轨 RGB 和灰模。',
           '顺序为 24、114、55、69、37。第 69 景位于第 30 至 40 秒。仅第 32 至 40 秒重编码。',
           '第 69 景左侧沿用原 RGB 视频。右侧沿用同一网格和相机，使用 Phong 着色和两视图轮廓支持规则展示前景。'
           '两栏的前景选取规则有差异。该展示不构成几何精度改进证据。','',
           '| 视频 | 秒 | 帧 | 字节 | SHA-256 |','|---|---|---|---|---|']
    for name,q in files.items():
        out.append(f"| [{name}]({name}) | {q['seconds']:g} | {q['frames']} | {q['bytes']} | {q['sha256']} |")
    out.extend(['','| 重编码区域 | 最大单帧 MAE | 最大单帧 RMSE | 最大单通道差 |',
                '|---|---|---|---|'])
    for name,k in [('左侧 RGB','left'),('右侧灰模','right'),('标题','top'),('底栏','bottom')]:
        d = error['worst'][k]
        out.append(f"| {name} | {d['mae']} | {d['rmse']} | {d['peak']} |")
    return ('\n'.join(out)+'\n').encode()


def run(j,folder,tmp=None):
    inp = sources(j)
    write = tmp is not None
    short,main = safe(folder,NAME),safe(folder,S.MAIN)
    paths = list(inp.old)
    paths[3] = short
    if write:
        leader,motion = tmp/'lead.mp4',tmp/'motion.mp4'
        intro(inp.old[3],leader)
        encode(inp,motion)
        R.copy_blocks([(leader,60),(motion,240)],short,size=R.HD)
    single,error = compare(inp,short)
    cuts = S.packets(short,single['blocks'])
    if write:
        R.copy_blocks([(p,300) for p in paths],main,size=R.HD)
    expected = list(inp.r1['files'][S.MAIN]['blocks'])
    need([b['count'] for b in expected]==[60,240]*5 and
         expected[7]!=single['blocks'][1],'wrong chapter layout or missing change')
    expected[7] = single['blocks'][1]
    edges = S.packets(main,expected)
    proof = R.inspect(main,[60,240]*5,size=R.HD)
    need(proof['blocks']==expected and proof['frames']==1500 and proof['seconds']==50 and
         single['frames']==300 and single['seconds']==10,'other chapter changed')
    files = {S.MAIN:proof,NAME:single}
    T.check_pins(j,inp.inputs)
    need(all(sha(safe(j,k))==h for k,h in inp.pins.items()),'source changed during assembly')
    text = notes(files,error)
    manifest = dict(schema='R173.showcase.r2',script=sha(HERE),showcase=SHOWCASE,snowtwo=SNOWTWO,
        renderer=SNOW,reel=S.REEL,codec=R.CODEC,av=av.__version__,cv=cv.__version__,options=ENC,
        scan=69,source_pins={str(p):h for p,h in inp.pins.items()},r1=R1,two=TWO,pose_list=inp.src['pose_list'],
        mesh=inp.src['mesh'],field=inp.src['field'],selection=inp.sel,added_rays=inp.added,
        rectangle=list(RECT),edits=dict(source='comparison.mp4',range_half_open=[960,1200],
        short_range=[60,300],direct_packet_frames=1260,reencoded_frames=240),
        errors=error,timing=inp.r1['timing'],edges=edges,short_edges=cuts,files=files,index_sha=R.digest(text))
    ip,mp = safe(folder,'index.md'),safe(folder,'manifest.json')
    if write:
        ip.write_bytes(text)
        R.save(mp,manifest)
    need(ip.read_bytes()==text and read(mp)==manifest and
         {f.name for f in folder.iterdir()}=={S.MAIN,NAME,'index.md','manifest.json'},'delivery mismatch')
    for k,item in files.items():
        print('ACCEPT',k,item['frames'],item['seconds'],item['bytes'],item['sha256'],flush=True)
    return sha(mp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('phase',choices=('make','verify'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--r1-sha',default=R1)
    parser.add_argument('--two-sha',default=TWO)
    a = parser.parse_args(argv)
    j,v,out = Path(os.environ['J']),Path(os.environ['V']),a.out
    need(__debug__ and v.name=='VRLab' and j.parent==v and j.resolve()==j and v.resolve()==v and
         (v.drive.upper()=='D:' if os.name=='nt' else Path('/XYAIFS00/HOME') in v.parents)
         and out==safe(j,OUT) and out.resolve()==out and not out.is_symlink(),'job or output scope')
    need(a.r1_sha==R1 and a.two_sha==TWO,'unrecognized source manifest')
    cv.setNumThreads(1)
    start = time.monotonic()
    if a.phase=='make':
        need(not out.exists(),'fresh showcase-r2 directory required')
        with tempfile.TemporaryDirectory(dir=out.parent,prefix='.snowcut-') as scratch:
            tmp = Path(scratch)
            ready = tmp/'ready'
            ready.mkdir()
            pin = run(j,ready,tmp)
            need(not out.exists(),'publication conflict')
            ready.rename(out)
    else:
        pin = run(j,out)
    print(a.phase.upper(),out,'MANIFEST',pin,'seconds',round(time.monotonic()-start,3),flush=True)
    return pin


if __name__=='__main__':
    main()
