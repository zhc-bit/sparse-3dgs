"""White presentation copies from a verified r173_house V100 clip. CPU only.
make --clip DIR --out FRESH ; verify --clip DIR --out FRESH
Point REEL at r173_reel.py and X at the R173 video codec directory.
"""
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType
import argparse
import hashlib
import os
import tempfile

FILE = Path(__file__).absolute()
REEL = 'd7478c09fb04dfcecca372a3916be96ec20e1b57578a4c9f5724ec95ec350b21'
HOUSE = '2ec4deb0494b3de721632e66fa2ec6dceba9540f76d4bc51c4d87e6972f471f5'
FILM = '5fee2ce7875ce5d9e6773a3ab7d80944f1117db690e64fa165bb6262760be153'
ALPHA24 = ['cdef4dfb0c18627e6358d972ecfe06b4d11fcc63753cc7632b8c4961aa19250d',
           'e309a91685bc4781fad3a9597b31db6ecb59c07391566cf7cc6231bde0f4fb6c',
           '74ab3a24479b124addb2157d33099d0d46b8e576d8c07bb12201fc1240f075e9']


def load():
    path = Path(os.environ.get('REEL',FILE.with_name('r173_reel.py'))).absolute()
    raw = path.read_bytes()
    if path.resolve() != path or hashlib.sha256(raw).hexdigest() != REEL:
        raise ValueError('R173 reel pin')
    m = ModuleType('r173_reel')
    m.__file__ = str(path)
    exec(compile(raw,str(path),'exec'),vars(m))
    return m


R = load()
np, cv, need = R.np,R.cv2,R.need
RECT = {'mesh':(360,120,1200,900),'pair':(0,180,1920,720)}


def source(root):
    src,photos = R.inputs(root,None)
    def read(name):
        path = R.safe(root,name)
        need(R.sha(path) == src['receipts'][name], 'source changed')
        return R.read(path)
    inv = read('manifest/inventory.json')
    build = read('manifest/build.json')
    extra = read('manifest/v100.json')
    curve = read('cameras/local.json')
    need('foreground' in build and 'wide_display' in inv, 'requires foreground-selected wide clip')
    fg = build['foreground']
    recipe = inv['wide_display']
    need(extra['runtime']['script'] == FILM == recipe['source'] and extra['clip'].startswith('v100wide')
         and recipe == fg['recipe'] == extra['runtime']['wide_display'] and
         recipe['program'] == curve['script'] == HOUSE and recipe['background'] == 'white'
         and recipe['alpha_threshold'] == 128 and 0 <= recipe['tolerance_px'] <= 12 and
         recipe['sweep'] == curve['sweep'] and recipe['margin'] == curve['margin'] and
         curve['zoom'] == inv['zoom'] == 1 and curve['camera'] == inv['camera'], 'house recipe')
    need(set(fg['sources']) == set(map(str,R.VIEWS)) and fg['gaussians']['total'] == 1016064,
         'three silhouettes and original surfels')
    if src['scan'] == 24:
        need([fg['sources'][str(i)]['sha256'] for i in R.VIEWS] == ALPHA24,'scan24 source masks')
    for key in ('vertices','triangles','gaussians'):
        q = fg[key]
        need(0 < q['kept'] <= q['total'] and len(bytes.fromhex(q['id_sha256'])) == 32,key)
        if key != 'vertices':
            need(q['kept'] < q['total'], 'empty selection change')
    src.update(foreground=fg, clip=extra['clip'])
    return src,photos,read('deliver/verified.json')['videos']


def canvas(n,photos,tag):
    image = R.Image.new('RGB',R.HD,'white')
    pen = R.ImageDraw.Draw(image)
    ink,gray = (48,48,50),(94,94,98)
    def line(x,y,txt,size,bold=False):
        font = R.ImageFont.load_default(size=size)
        parts = txt.split(' · ')
        x -= (sum(map(font.getlength,parts))+(len(parts)-1)*size)/2
        color = ink if bold else gray
        for i,s in enumerate(parts):
            if i:
                cx,cy,r=x+size*.5,y-size*.34,max(2,size*.064)
                pen.ellipse((cx-r,cy-r,cx+r,cy+r),fill=color)
                x += size
            pen.text((x,y),s,font=font,fill=color,anchor='ls',stroke_width=int(bold))
            x += font.getlength(s)
    if tag == 'title':
        line(960,135,f'Pile · DTU {n}',62,True)
        line(960,204,'3 small-overlapping images',38)
        for i,photo in enumerate(photos):
            x = 54+612*i
            image.paste(R.Image.fromarray(photo).resize((588,440),R.Image.Resampling.LANCZOS),(x,275))
            line(x+294,786,f'Camera {R.VIEWS[i]}',36)
        line(960,962,'RGB and mesh · Foreground filtered for display',33)
    elif tag == 'mesh':
        line(960,88,'Ours',72,True)
        line(960,1060,f'Pile · DTU {n} · Foreground display',25)
    else:
        line(960,77,'Ours',62,True)
        line(480,150,'RGB',41,True)
        line(1440,150,'Mesh',41,True)
        line(960,1000,f'Pile · DTU {n} · Foreground filtered for display',31)
    return np.array(image)


def movie(root,out,src,photos,proof,tag,write):
    dst = R.safe(out,'ours.mp4' if tag == 'mesh' else 'overview.mp4')
    raw = R.safe(root,f'deliver/{tag}_local.mp4')
    need(R.sha(raw) == proof['sha256'],'source video')
    x,y,w,h = RECT[tag]
    frame = canvas(src['scan'],photos,tag)
    counts = [240] if tag == 'mesh' else [60,240]
    expected,actual = [],[]
    def thumb(rgb):
        return cv.resize(rgb,(64,36),interpolation=cv.INTER_AREA)
    with ExitStack() as stack:
        enc = R.C.Writer(stack,dst,R.HD) if write else None
        def emit(rgb):
            expected.append(thumb(rgb))
            if enc is not None:
                enc.write(rgb)
        if tag == 'pair':
            intro = canvas(src['scan'],photos,'title')
            for _ in range(60):
                emit(intro)
        def consume(rgb):
            frame[y:y+h,x:x+w] = cv.resize(rgb,(w,h),interpolation=cv.INTER_AREA)
            emit(frame)
        original = R.inspect(raw,[240],size=R.C.SIZES[tag],consume=consume)
        need(original['sha256'] == proof['sha256'] and original['blocks'][0]['decoded_sha256'] == proof['decoded'],
             'source no longer decodes like the verified clip')
        if enc is not None:
            enc.flush()
    result = R.inspect(dst,counts,size=R.HD,consume=lambda rgb:actual.append(thumb(rgb)))
    delta = np.abs(np.stack(expected).astype('f4')-np.stack(actual))
    last = delta[-240:]
    cells = dict(title=last[:,:y//30],footer=last[:,(y+h)//30:])
    if tag == 'mesh':
        cells.update(mesh=last[:,4:34,12:52])
    else:
        cells.update(photos=delta[:60],rgb=last[:,6:30,:32],mesh=last[:,6:30,32:])
    errors = {k:float(a.mean((1,2,3)).max()) for k,a in cells.items()}
    need(max(errors.values()) < 6.,('decode MAE',errors))
    print('CHECKED',dst.name,result['frames'],result['sha256'],errors,flush=True)
    return dict(source=original,output=result,rectangle=list(RECT[tag]),scale=.75,
                reference=R.digest(np.stack(expected)),max_sample_mae=errors)


def run(root,out,write):
    src,photos,videos = source(root)
    products = {tag:movie(root,out,src,photos,videos[tag],tag,write) for tag in ('mesh','pair')}
    info = dict(schema='R173-white-presentation-v1',script=R.sha(FILE),reel=REEL,source=src,products=products,
                versions=dict(av=R.av.__version__,pillow=R.PIL.__version__,opencv=cv.__version__,numpy=np.__version__),
                options=R.C.PARAMS,scope='Display only. Foreground selected in the source render. No new geometry or masks.')
    p = R.safe(out,'manifest.json')
    if write:
        R.save(p,info)
    need(info == R.read(p),'presentation manifest changed')
    return R.sha(p)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('phase',choices=('make','verify'))
    p.add_argument('--clip',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a = p.parse_args(argv)
    root,out = a.clip.absolute(),a.out.absolute()
    need(root.is_dir() and root.resolve()==root and out.resolve()==out and
         root != out and root not in out.parents and out not in root.parents,'separate paths')
    if os.name == 'nt':
        need(root.drive.upper() == out.drive.upper() == 'D:', 'D drive')
    else:
        v,j = Path(os.environ['V']),Path(os.environ['J'])
        need(v.name=='VRLab' and Path('/XYAIFS00/HOME') in v.parents and v.resolve()==v and
             j.parent==v and j.resolve()==j and root.parent==j/'out/video-v100' and
             j/'out/reels' in out.parents,'job paths')
    cv.setNumThreads(1)
    if a.phase == 'make':
        need(not out.exists(),'use a fresh --out')
        out.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=out.parent,prefix='.white-') as tmp:
            stage = Path(tmp)/'ready'
            stage.mkdir()
            pin = run(root,stage,True)
            need(not out.exists(),'publication conflict')
            stage.rename(out)
    else:
        pin = run(root,out,False)
    print(a.phase.upper(),out,pin,flush=True)


if __name__ == '__main__':
    main()
