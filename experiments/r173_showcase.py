"""R173 CPU-only showcase. Remux sealed 10 s overviews in a fixed order.

make|verify --out "$J/out/reels/showcase-r1" [--receipts] [--include-110] [--base 37]
REEL and X point to the original reel script and video codec directory.
"""
from fractions import Fraction
from pathlib import Path
from types import ModuleType
import argparse
import hashlib
import os
import re
import shutil
import tempfile

HERE = Path(__file__).absolute()
ORDER = (24,114,55,69,37)
LIMIT = 'scan110-limit.mp4'
MAIN = 'showcase.mp4'
REEL = 'd7478c09fb04dfcecca372a3916be96ec20e1b57578a4c9f5724ec95ec350b21'
WIDE = 'af186695dce02ec5d2071cfa7561b77f83cc2566f52167a8e7dd17a101939712'
TURNREEL = 'e6b106fbac415d5a9ea15dc4f3deb9cc97a16f40105df5032826d3cf3a7d5b99'
GALLERYREEL = 'b15b322957e41e910dfc43a026990d21f5d2719cc949593bc7d902601fc45e08'
BALANCE = 'fbd9abc21777e05aa04ea12366eeee3b88764b9440121f7f0b5ec6ee9bd41386'
TURN = 'dd6a276ab2e96d39c45d5d0e7b5c4c456b13e37842716cc0fb7c5ec64ecbeba6'
GALLERY = '715174d2e3c462f8950d348761e891845cae026a17f72e0599918709aea5347a'
CLEAN = '8f6101fce0699a31df2e2b7359d270cf498f73eb8cf8834139658401d027ee54'
HOUSE = '2ec4deb0494b3de721632e66fa2ec6dceba9540f76d4bc51c4d87e6972f471f5'
# Canonical digests of the per-camera RGB digests from the original native crops.
RGB = {
    24:'cf6a2687fe5f7e09eff50342f3c0f3c1ec061597f013a1773e92c65a9d4b2977',
    114:'b95266819b4bec2fb0aa866d013fc8d23610b974716267e2c41e0c0e3fcee0d8',
    55:'601b264c801e9650672ba2335caa7cbc106fff1cd420968746092ebe768d6852',
    69:'eb07a5ddd6ee2bca4dd26bc163880f80bb210eedf0782ed13eda433c186aafbe',
    37:'603cf57f63f19ef8cc017076523bb52913a393f18cc63ce208692377d42c7d89',
    110:'3fb9bdc07bcc89da56b2c2e75ffcd72f0c4b71f41b8d62dbd103daa7863e7d76',
}
RECEIPTS = {'deliver/manifest.json','deliver/verified.json','manifest/inventory.json',
            'manifest/build.json','review/preview.json','review/median_replay.json',
            'cameras/local.json','manifest/v100.json','deliver/v100.json'}


def load():
    p = Path(os.environ.get('REEL',HERE.with_name('r173_reel.py'))).absolute()
    raw = p.read_bytes()
    if p.resolve()!=p or hashlib.sha256(raw).hexdigest()!=REEL:
        raise ValueError('R173 reel identity')
    r = ModuleType('r173_reel')
    r.__file__ = str(p)
    exec(compile(raw,str(p),'exec'),vars(r))
    return r


R = load()
safe,need,sha,sig = R.safe,R.need,R.sha,R.sig


def name(n,base):
    clip = 'v100wideturne86p0' if n==24 else ('v100widea' if n in base else 'v100widecleana')
    return ('turne86p0' if n==24 else f'scan{n}-p1-{clip}'),clip


def identity(m,n,clip):
    s = m['source']
    p,fg = s['photos'],s['foreground']
    need(m['reel']==REEL and m['options']==R.C.PARAMS and s['scan']==n and s['clip']==clip
         and 'V100' in s['gpu'] and s['camera_ids']==R.VIEWS and p['origin']=='review/inputs.png'
         and p['crop']==[46,38,1554,1162] and (p['release'],p['triptych_bgr'])==R.SCANS[n]
         and sig(p['rgb'])==RGB[n] and set(s['receipts'])==RECEIPTS,'source, cameras or photos')
    model = {k:s[k] for k in ('field','mesh','median','verified','pose_list','pair','decoded')}
    need(all(re.fullmatch('[0-9a-f]{64}',x) for x in [*model.values(),*s['receipts'].values()]),
         'model or receipt digest')
    need(fg['recipe']['program']==HOUSE and fg['recipe']['background']=='white' and
         fg['recipe']['alpha_threshold']==128 and fg['gaussians']['total']==1016064 and
         all(0<fg[k]['kept']<=fg[k]['total'] for k in ('vertices','triangles','gaussians')),
         'foreground identity')
    if clip!='v100widea':
        cfg = fg['vertices']['config']
        need(cfg==fg['gaussians']['config'] and cfg['script']==CLEAN and cfg['house']==HOUSE,'cleanup')
    if n==24:
        t = s['calibrated_turn']
        need(m['schema']=='R173-turn-presentation-v1' and m['script']==TURNREEL and m['widereel']==WIDE
             and t['program']==TURN and t['angle']==35 and t['order']==[28,25,22,25,28],'turn program')
    else:
        g = s['gallery']
        need(m['schema']=='R173-white-presentation-v1' and m['script']==GALLERYREEL and
             g['gallery']==GALLERY and g['widereel']==WIDE and g['trial']=='p1' and
             g['model']['mesh']==s['mesh'] and g['model']['verified']==s['verified'] and
             g['rgba']==[fg['sources'][str(v)]['sha256'] for v in R.VIEWS] and
             g['view'] in R.VIEWS and 4<=g['angle']<=8,'gallery identity')
        if clip=='v100widecleana':
            need(cfg['reference']=='v100widea' and cfg['poses']==s['pose_list']
                 and cfg['base_manifest']==g['parent']['deliver/manifest.json'] and
                 g['parent']['cameras/local.json']==s['receipts']['cameras/local.json'],'clean parent')
        else:
            need(all('config' not in fg[k] for k in ('vertices','gaussians')),'unexpected cleanup')
    return dict(model=model,photos=p,receipts=s['receipts'],foreground=sig(fg))


def receipts(j,s,products):
    """Check the render inputs again without opening any model or rendering a pixel."""
    n,clip = s['scan'],s['clip']
    root = safe(j,f'out/video-v100/scan{n}-p1-{clip}')
    raw,_ = R.inputs(root,None)
    need(all(s[k]==v for k,v in raw.items()),'changed render receipts')
    def read(k):
        path = safe(root,k)
        need(sha(path)==s['receipts'][k],'receipt changed during check')
        return R.read(path)
    extra = read('manifest/v100.json')
    need(extra['trial']=='p1' and extra['clip']==clip and
         read('manifest/build.json')['foreground']==s['foreground'],'clip or foreground')
    vids = read('deliver/verified.json')['videos']
    for tag in ('mesh','pair'):
        q = products[tag]['source']
        need(q['sha256']==vids[tag]['sha256'] and q['bytes']==vids[tag]['bytes']
             and q['blocks'][0]['decoded_sha256']==vids[tag]['decoded'],'render to reel')
    curve = read('cameras/local.json')
    if n!=24:
        g = s['gallery']
        need(g['model']==extra['model'] and g['angle']==curve['angle'] and
             g['view']==curve['camera'] and curve['script']==HOUSE,'gallery camera')
        return dict(view=g['view'],angle=g['angle'])
    v = safe(root,'deliver/turn_validation.json')
    check = R.read(v)
    need(curve['script']==check['turn']==TURN and curve['parent']==HOUSE and
         curve['bound_script']==check['script']==BALANCE and curve['stop_frame']==check['stop_frame']==86
         and curve['end_pitch']==0 and curve['camera']==25 and curve['angle']==35 and
         curve['parent_curve']==check['parent_curve'] and check['curve']==sig(curve) and
         check['decoded']==s['receipts']['deliver/verified.json'] and
         extra['runtime']['calibrated_turn']==s['calibrated_turn'],'turne86p0 validation')
    return dict(validation=sha(v),bound_script=BALANCE,stop_frame=86,end_pitch=0,
                degrees=[curve['frames'][i]['degrees'] for i in (0,120)])


def packets(path,blocks):
    """Report every chapter boundary. Check each packet, including its exact duration."""
    head = 0
    cuts = {}
    for block in blocks:
        cuts[head] = block
        head += block['count']
    edges,hashes = [],[]
    with R.av.open(str(path)) as f:
        stream = R.packets(f,R.HD)
        need(stream.frames==head and stream.start_time==0,'video length or start')
        for p in f.demux(stream):
            if p.dts is None:
                need(p.size==0,'missing DTS')
                continue
            i = len(hashes)
            need(i<head and p.pts==p.dts and p.pts*p.time_base==Fraction(i,30)
                 and p.duration*p.time_base==Fraction(1,30) and
                 (i not in cuts or p.is_keyframe),('packet timing or GOP',i))
            hashes.append(R.digest(bytes(p)))
            if i in cuts or i+1 in cuts or i==head-1:
                edges.append(dict(frame=i,pts=[i,30],key=p.is_keyframe,sha256=hashes[-1]))
    need(len(hashes)==head and all(sig(hashes[i:i+b['count']])==b['packet_sha256']
                                  for i,b in cuts.items()),'H.264 payload or packet order')
    return edges


def source(j,n,base,check):
    folder,clip = name(n,base)
    root = safe(j,'out/reels/'+folder)
    mp = safe(root,'manifest.json')
    raw = mp.read_bytes()
    m = R.C.json.loads(raw)
    audit = identity(m,n,clip)
    prod,s = m['products'],m['source']
    need(set(prod)==({'pair','mesh','reference'} if n==24 else {'pair','mesh'}),'reel set')
    for tag,filename,counts,rect in [('pair','overview.mp4',[60,240],[0,180,1920,720]),
                                    ('mesh','ours.mp4',[240],[360,120,1200,900])]:
        item = prod[tag]
        o,orig = item['output'],item['source']
        path = safe(root,filename)
        need(o['sha256']==sha(path) and o['bytes']==path.stat().st_size and
             o['size']==list(R.HD) and o['fps']==30 and o['frames']==sum(counts)==30*o['seconds']
             and [b['count'] for b in o['blocks']]==counts and item['scale']==.75
             and item['rectangle']==rect and all(0<=v<6 for v in item['max_sample_mae'].values())
             and orig['frames']==240 and orig['size']==list(R.C.SIZES[tag]),('sealed reel',n,tag))
    ref = None
    if n==24:
        ref = prod['reference']
        path = safe(root,'reference.mp4')
        need(sha(path)==ref['sha256'] and path.stat().st_size==ref['bytes'] and ref['fps']==[500,13]
             and ref['seconds']==6.24 and ref['frames']==240 and ref['size']==list(R.HD)
             and ref['blocks']==prod['mesh']['output']['blocks'],'reference identity')
    pair = prod['pair']
    need(pair['source']['sha256']==s['pair'] and pair['source']['blocks'][0]['decoded_sha256']==s['decoded'],
         'overview provenance')
    movie = safe(root,'overview.mp4')
    inspected = receipts(j,s,prod) if check else None
    proof = pair['output']
    edges = packets(movie,proof['blocks'])
    print('SOURCE',n,folder,proof['bytes'],proof['sha256'],flush=True)
    return movie,dict(scan=n,folder=folder,clip=clip,manifest=R.digest(raw),script=m['script'],
                      audit=audit,render=inspected,overview=proof,edges=edges,
                      ours=prod['mesh']['output']['sha256'],reference=ref and ref['sha256'])


def index(records,files):
    lines = ['# Pile · DTU 五景展示','',
             '1920 × 1080 · 30 fps · 无声 · 每景先看 2 秒三张实拍，再看 8 秒同轨 RGB 与灰模。',
             '使用第 22、25、28 号相机。画面已为展示筛选前景，模型的缺失和残片仍可能可见。','',
             '| 场景 | 实拍起点 | 双栏起点 | 结束点（不含） | 原单片 |',
             '|---|---|---|---|---|']
    for i,r in enumerate(records[:5]):
        lines.append(f"| DTU {r['scan']} | 00:{10*i:02d} | 00:{10*i+2:02d} | 00:{10*i+10:02d} | "
                     f"[10 秒](../{r['folder']}/overview.mp4) · [灰模](../{r['folder']}/ours.mp4) |")
    lines.extend(['','第 24 景另有[相同帧的 6.24 秒灰模](../turne86p0/reference.mp4)。'])
    if LIMIT in files:
        lines.extend(['','第 110 景为独立限制样片，未进入五景合辑。'])
    lines.extend(['','| 交付视频 | 秒 | 帧 | 字节 | SHA-256 |','|---|---|---|---|---|'])
    for k,v in files.items():
        lines.append(f"| [{k}]({k}) | {v['seconds']:g} | {v['frames']} | {v['bytes']} | {v['sha256']} |")
    return ('\n'.join(lines)+'\n').encode()


def run(j,out,a):
    write = a.phase=='make'
    scenes = ORDER+((110,) if a.include_110 else ())
    need(len(set(a.base))==len(a.base) and set(a.base)<=set(scenes[1:]),'explicit base selection')
    paths,records = zip(*(source(j,n,a.base,a.receipts) for n in scenes))
    need(len({r['overview']['sha256'] for r in records})==len(records),'duplicate reel')
    combined = safe(out,MAIN)
    if write:
        R.copy_blocks([(p,300) for p in paths[:5]],combined,size=R.HD)
    expected = [b for r in records[:5] for b in r['overview']['blocks']]
    edges = packets(combined,expected)
    result = R.inspect(combined,[60,240]*5,size=R.HD)
    need(result['blocks']==expected and result['frames']==1500 and result['seconds']==50,
         'join changed encoded packets or decoded frames')
    files = {MAIN:result}
    if a.include_110:
        dst = safe(out,LIMIT)
        if write:
            shutil.copyfile(paths[-1],dst)
        files[LIMIT] = R.inspect(dst,[60,240],size=R.HD)
        need(files[LIMIT]==records[-1]['overview'],'standalone copy')
    for p,r in zip(paths,records):
        need(sha(p)==r['overview']['sha256'] and sha(p.parent/'manifest.json')==r['manifest'],
             'source changed during verification')
    timing = [dict(scan=n,photos=i*300,motion=i*300+60,exclusive_end=(i+1)*300) for i,n in enumerate(ORDER)]
    text = index(records,files)
    info = dict(schema='R173-showcase-v1',script=sha(HERE),reel=REEL,codec=R.CODEC,av=R.av.__version__,
                receipts=a.receipts,base=sorted(a.base),sources=list(records),timing=timing,
                edges=edges,files=files,index_sha256=R.digest(text))
    ip,mp = safe(out,'index.md'),safe(out,'manifest.json')
    if write:
        ip.write_bytes(text)
        R.save(mp,info)
    need(ip.read_bytes()==text and R.read(mp)==info and
         {p.name for p in out.iterdir()}==set(files)|{'index.md','manifest.json'},'published set or manifest')
    for k,r in files.items():
        print('ACCEPT',k,r['frames'],r['seconds'],r['bytes'],r['sha256'],flush=True)
    return sha(mp)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('phase',choices=('make','verify'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--receipts',action='store_true',help='also check original V100 render receipts')
    p.add_argument('--include-110',action='store_true',help='copy 110 separately')
    p.add_argument('--base',type=int,action='append',default=[],help='use widea for this gallery scene')
    a = p.parse_args(argv)
    j,v,out = Path(os.environ['J']),Path(os.environ['V']),a.out.absolute()
    need(v.name=='VRLab' and j.parent==v and j.resolve()==j and v.resolve()==v and
         (v.drive.upper()=='D:' if os.name=='nt' else Path('/XYAIFS00/HOME') in v.parents),'job scope')
    need(out.parent==safe(j,'out/reels') and out.resolve()==out and
         re.fullmatch('showcase[-_A-Za-z0-9]*',out.name),'use a showcase directory under J/out/reels')
    if a.phase=='make':
        need(not out.exists(),'use a fresh --out')
        with tempfile.TemporaryDirectory(dir=out.parent,prefix='.showcase-') as tmp:
            stage = Path(tmp)/'ready'
            stage.mkdir()
            pin = run(j,stage,a)
            need(not out.exists(),'publication conflict')
            stage.rename(out)
    else:
        pin = run(j,out,a)
    print(a.phase.upper(),out.name,'MANIFEST',pin,flush=True)
    return pin


if __name__=='__main__':
    main()
