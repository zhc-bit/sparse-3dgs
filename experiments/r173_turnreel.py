"""CPU presentation for a sealed R173 calibrated return. Same CLI as WIDEREEL.
make|verify --clip .../scan24-p1-v100wideturnc --out .../reels/turnc
"""
import hashlib
import os
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).absolute()
WIDE = 'af186695dce02ec5d2071cfa7561b77f83cc2566f52167a8e7dd17a101939712'
TURN = 'dd6a276ab2e96d39c45d5d0e7b5c4c456b13e37842716cc0fb7c5ec64ecbeba6'
CLEAN = '8f6101fce0699a31df2e2b7359d270cf498f73eb8cf8834139658401d027ee54'
RATE = Fraction(500,13)


def load():
    path = Path(os.environ.get('WIDEREEL',HERE.with_name('r173_widereel.py'))).absolute()
    raw = path.read_bytes()
    # Only the two-level camera signature differs. No changes to receipts,
    # selection, photo, video, decoded image or directory checks.
    old = b"recipe['program'] == curve['script'] == HOUSE"
    new = b"recipe['program'] == curve['parent'] == HOUSE and curve['script'] == TURN"
    if path.resolve()!=path or hashlib.sha256(raw).hexdigest()!=WIDE or raw.count(old)!=1:
        raise ValueError('WIDEREEL pin')
    w = ModuleType('r173_widereel')
    w.__file__,w.TURN = str(path),TURN
    exec(compile(raw.replace(old,new),str(path),'exec'),vars(w))
    return w


W = load()
R,need = W.R,W.need


def source(root):
    src,photos,proof = W.source(root)
    def read(name):
        path = R.safe(root,name)
        need(R.sha(path)==src['receipts'][name],'changed receipt')
        return R.read(path)
    extra = read('manifest/v100.json')
    rt,fg = extra['runtime'],src['foreground']
    meta,config = rt['calibrated_turn'],rt['display_cleanup']
    curve,inv = read('cameras/local.json'),read('manifest/inventory.json')
    need(src['scan']==24 and extra['trial']=='p1' and src['clip'].startswith('v100wideturn')
         and root.name=='scan24-p1-'+src['clip'] and meta['program']==TURN
         and curve['source_order']==meta['order']==[28,25,22,25,28]
         and curve['camera']==25 and curve['angle']==inv['angle']
         and all(curve[k]==meta[k] for k in ('angle','sweep','lift','margin'))
         and config==fg['vertices']['config']==fg['gaussians']['config']
         and config['script']==CLEAN and config['house']==W.HOUSE,'calibrated turn')
    parent = R.safe(root.parent,'scan24-p1-v100widecleana')
    receipt = R.safe(parent,'deliver/v100.json')
    build,manifest = R.safe(parent,'manifest/build.json'),R.safe(parent,'deliver/manifest.json')
    link,old,model = R.read(receipt),R.read(build)['foreground'],R.read(manifest)
    need(R.sha(receipt)==meta['parent_receipt'] and link['build']==R.sha(build)
         and link['manifest']==R.sha(manifest) and old['recipe']['tolerance_px']==fg['recipe']['tolerance_px']
         and all(old[k]==fg[k] for k in ('sources','vertices','gaussians','triangles'))
         and model['decoder_check']==R.sha(R.safe(parent,'deliver/verified.json'))
         and model['scan']==24 and model['field']==inv['field'] and model['verified_sha256']==src['verified']
         and model['mesh_sha256']==src['mesh'] and model['field_sha256']==src['field'],'clean parent')
    src.update(calibrated_turn=meta,clean_receipt=link)
    return src,photos,proof


def reference(out,original,write):
    """Retimestamp the identical 240 H.264 access units, then check all decoded pixels."""
    path,dst = R.safe(out,'ours.mp4'),R.safe(out,'reference.mp4')
    need(R.sha(path)==original['sha256'],'presentation changed')
    if write:
        with R.av.open(str(path)) as f, R.av.open(str(dst),'w',format='mp4',
                options={'movflags':'faststart','video_track_timescale':'16000'}) as g:
            stream = R.packets(f,R.HD)
            output = g.add_stream_from_template(stream)
            output.time_base = Fraction(1,16000)
            i = 0
            for p in f.demux(stream):
                if p.dts is None:
                    continue
                need(p.pts==p.dts and p.pts*p.time_base==Fraction(i,30),'source timestamp')
                p.pts = p.dts = i*416
                p.duration,p.time_base,p.stream = 416,Fraction(1,16000),output
                g.mux(p)
                i += 1
            need(i==240,'retimed packets')
    with patch.object(R,'FPS',RATE):
        result = R.inspect(dst,[240],size=R.HD)
    need(result['blocks']==original['blocks'] and result['seconds']==Fraction(156,25),
         'packet or decoded RGB changed')
    result.update(fps=[500,13],seconds=6.24)
    print('CHECKED',dst.name,240,result['sha256'],'identical packets and RGB',flush=True)
    return result


def run(root,out,write):
    src,photos,videos = source(root)
    products = {k:W.movie(root,out,src,photos,videos[k],k,write) for k in ('mesh','pair')}
    products['reference'] = reference(out,products['mesh']['output'],write)
    info = dict(schema='R173-turn-presentation-v1',script=R.sha(HERE),widereel=WIDE,reel=W.REEL,
                source=src,products=products,options=R.C.PARAMS,
                versions=dict(av=R.av.__version__,pillow=R.PIL.__version__,opencv=R.cv2.__version__,numpy=R.np.__version__),
                scope='Foreground display only. reference.mp4 retimes ours.mp4 without changing H.264 frame payloads.')
    p = R.safe(out,'manifest.json')
    if write:
        R.save(p,info)
    need(info==R.read(p),'presentation manifest changed')
    return R.sha(p)


def main(argv=None):
    with patch.object(W,'run',run):
        W.main(argv)


if __name__=='__main__':
    main()
