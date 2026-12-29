"""White 1080p presentations from one verified R173 gallery V100 delivery.
Export WIDEREEL, REEL, X, J and V. Use one fresh output directory per shot.
make|verify --clip .../video-v100/scan114-p1-v100widea --out .../reels/scan114-p1-v100widea
"""
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
import hashlib
import os
import re

HERE = Path(__file__).absolute()
WIDE = 'af186695dce02ec5d2071cfa7561b77f83cc2566f52167a8e7dd17a101939712'
CLEAN = '8f6101fce0699a31df2e2b7359d270cf498f73eb8cf8834139658401d027ee54'
GALLERY = '715174d2e3c462f8950d348761e891845cae026a17f72e0599918709aea5347a'
PORT = '2ce98158f48a8428955a05c96d7fc2c9c2e67426a5ef84be3dc4f0d880ad454c'
# R.sig([sha256(cameras.npz), [sha256(RGBA_i) for i in (22,25,28)]])
# from the independently checked gallery adapters and input ledger.
PINS = {
    114:'7387ddc0b955b96cd6db5ee0b899e224194ba2ec5bce98103c5ba66939a024b8',
    55:'c61034fcc7630acb5e02e3f6fa3a0ea87ac774c7a2cd96ad957646cdf04f4a5a',
    69:'57da4a78cf9e1d18eeeec9b6fb6063482cfec07b320ca21a8c9efd264253a9f2',
    37:'b75af5285a033cfdfa4341a05a4b94d40d7f8c1e16539a206228688558a72903',
    63:'ab4f3152ce90ce329099ea164b624adc78f155350f2cc89dcd5a841037c1b3c8',
    110:'e07ea9ddad08d3e102f34886f9db6ec4034007655d7686d008eb77d613c6d2f7',
}


def load():
    path = Path(os.environ.get('WIDEREEL',HERE.with_name('r173_widereel.py'))).absolute()
    raw = path.read_bytes()
    if path.resolve()!=path or hashlib.sha256(raw).hexdigest()!=WIDE:
        raise ValueError('WIDEREEL pin')
    w = ModuleType('r173_widereel')
    w.__file__ = str(path)
    exec(compile(raw,str(path),'exec'),vars(w))
    return w


W = load()
R,wide = W.R,W.source
need,sha,safe,read = R.need,R.sha,R.safe,R.read


def model(j,n,trial,extra,inv):
    """Reopen the actual gallery take. Never find a substitute or the latest take."""
    name = f'scan{n}'
    rt,m = extra['runtime'],extra['model']
    base = safe(j,f'out/gallery173/{name}/{trial}')
    proof = read(safe(base,'model.json'))
    need(re.fullmatch(r'take[0-9]{5}',proof['take']) and rt['gallery']==GALLERY and rt['port']==PORT
         and rt['source_gpu']=='A800','gallery implementation')
    take = safe(base,proof['take'])
    d = safe(take,'Pile')
    inp = safe(j,'pile/gallery/inputs')
    need(str(d)==m['field']==inv['field'] and str(inp)==inv['inputs']
         and sha(safe(d,'verified.json'))==m['verified']==inv['verified']==proof['proof']
         and sha(safe(take,'complete.json'))==m['complete']==proof['complete']
         and sha(safe(take,'front.json'))==m['front'],'gallery take')
    finished = read(take/'complete.json')
    verified = read(d/'verified.json')
    req = verified['request']
    need(finished['field']==str(d) and finished['proof']==proof['proof']
         and finished['configuration']==rt['plan']==req['plan']
         and finished['mesh']==m['mesh']==verified['mesh']['sha']==inv['files']['surface.ply']
         and finished['vertices']==verified['mesh']['vertices']>0
         and verified['field']['count']==1016064 and verified['field']['sha']==inv['files']['field.json']
         and verified['files']==inv['files'] and req['tag']=='Pile' and req['program']==PORT
         and dict(req,**read(take/'front.json'))==req,'gallery model')
    for filename in ('field.json','surface.ply','median.npz','geometry.npz','angles.bin','optics168.json'):
        need(sha(safe(d,filename))==verified['files'][filename],('model file',filename))
    seal = safe(inp,name+'.sealed.json')
    ck = safe(inp,name+'.checks.json')
    manifest = safe(inp,name+'.json')
    s,c = read(seal),read(ck)
    need(sha(seal)==m['source']==req['source'] and s['scan']==c['scan']==req['scan']==n
         and s['adapter']==c['adapter']==req['adapter']==sha(safe(inp,name+'.adapter.json'))
         and sha(ck)==s['checks']==inv['checks'] and sha(manifest)==s['manifest']==c['manifest']
         and s['release']==c['release']==inv['source'] and c['camera']==inv['camera_source']
         and req['aperture']==dict(aperture='rectified',rgb=c['images'],manifest=s['manifest']),
         'gallery inputs')
    return read(manifest)['photos'],c['views'],dict(take=proof['take'],model_pin=sha(base/'model.json'),
              model=m,source=sha(seal),checks=sha(ck),adapter=s['adapter'],manifest=s['manifest'])


def inspect_source(j,n,root,src,photos,inv,rows,views):
    preview = read(safe(root,'review/preview.json'))
    curve = read(safe(root,'cameras/local.json'))
    roi = read(safe(root,'cameras/roi.json'))
    cal = read(safe(root,'review/projection.json'))
    need(R.sig(cal)==preview['calibration'] and R.sig(roi)==preview['roi'] and roi['scan']==n
         and roi['pixel']==inv['pixel'] and roi['view']==inv['camera']==curve['camera'] in R.VIEWS
         and 4<=curve['angle']==inv['angle']<=8 and sha(safe(root,'review/contact.png'))==preview['contact']
         and read(safe(root,'review/selection.json'))==read(safe(root,'deliver/manifest.json'))['decision'],
         'gallery camera or preview')
    for q in preview['frames']:
        for key in ('pair','alpha'):
            need(sha(safe(root,f"review/{key}_{q['frame']:03d}.png"))==q[key+'_png'],'changed preview frame')
    release = safe(j,f'data/small_overlap/scan{n}')
    cam = sha(safe(release,'cameras.npz'))
    need(cam==inv['camera_source'] and len(rows)==len(views)==len(photos)==3,'source cameras')
    pins=[]
    for v,photo,row,view in zip(R.VIEWS,photos,rows,views):
        data = safe(release,f'images/{v:04d}.png').read_bytes()
        raw = W.cv.imdecode(W.np.frombuffer(data,W.np.uint8),W.cv.IMREAD_UNCHANGED)
        need(raw is not None and raw.shape==(1162,1554,4) and W.np.array_equal(raw[:,:,2::-1],photo),
             ('review RGB',v))
        mask = W.cv.resize(raw[:,:,3],(1600,1200),interpolation=W.cv.INTER_LINEAR)>=128
        pins.append(R.digest(data))
        need(src['foreground']['sources'][str(v)]==dict(sha256=pins[-1],count=int(mask.sum()),
             support=R.digest(W.np.ascontiguousarray(mask,dtype='u1')))
             and view['hash']==pins[-1] and view['camera']==v and view['same_pixels'] and not view['alpha_used']
             and view['crop']==[46,38,1554,1162] and row['K']==cal[str(v)]['K'] and row['w2c']==cal[str(v)]['E'],
             ('RGB, alpha or calibration',v))
    need(R.sig([cam,pins])==PINS[n],'gallery sensor identity')
    return dict(camera=cam,rgba=pins,pixel=roi['pixel'],view=roi['view'],angle=curve['angle'],
                roi=preview['roi'],calibration=preview['calibration'],contact=preview['contact'])


def source(root):
    src,photos,proof = wide(root)
    n,clip = src['scan'],src['clip']
    extra = read(safe(root,'manifest/v100.json'))
    inv = read(safe(root,'manifest/inventory.json'))
    trial = extra['trial']
    need(n in PINS and re.fullmatch('[A-Za-z0-9]{1,32}',trial)
         and root.name==f'scan{n}-{trial}-{clip}' and clip in ('v100widea','v100widecleana')
         and root.parent.name=='video-v100' and root.parent.parent.name=='out','gallery clip')
    j = root.parents[2]
    rows,views,audit = model(j,n,trial,extra,inv)
    audit.update(inspect_source(j,n,root,src,photos,inv,rows,views))
    audit.update(gallery=GALLERY,port=PORT,widereel=WIDE,trial=trial)
    fg = src['foreground']
    cfg = extra['runtime'].get('display_cleanup')
    if clip=='v100widecleana':
        parent = safe(root.parent,f'scan{n}-{trial}-v100widea')
        old,_,_ = wide(parent)
        need(old['clip']=='v100widea' and cfg and cfg['script']==CLEAN and cfg['house']==W.HOUSE
             and cfg['reference']==old['clip'] and cfg['base_manifest']==old['receipts']['deliver/manifest.json']
             and old['receipts']['cameras/local.json']==src['receipts']['cameras/local.json']
             and cfg['poses']==src['pose_list'] and fg['recipe']==old['foreground']['recipe']
             and all(old[k]==src[k] for k in ('scan','field','mesh','verified','median','pose_list','photos'))
             and all(fg[k]['config']==cfg and fg[k]['before']==old['foreground'][k]
                     and 0<fg[k]['kept']<=fg[k]['before']['kept'] for k in ('vertices','gaussians')),
             'clean parent or selection')
        audit['parent']=old['receipts']
    else:
        need(cfg is None and all('config' not in fg[k] for k in ('vertices','gaussians')),'unlabelled cleanup')
    src['gallery']=audit
    return src,photos,proof


def main(argv=None):
    # Reuse the unchanged single-clip writer, independent decode checks and atomic publication.
    with patch.object(W,'source',source),patch.object(W,'FILE',HERE):
        W.main(argv)


if __name__=='__main__':
    main()
