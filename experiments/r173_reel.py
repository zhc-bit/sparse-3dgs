"""Verified HD overview and optional original-resolution packet-preserving copies.

make --out FRESH --clip PATH/scan24-p1-v100a [--clip ...] [--photos ROOT] [--native]
verify --out FRESH [--clip ...] [--photos ROOT]

Use the R173 codec next to this file or in X. No GPU or original field needed.
"""
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from contextlib import ExitStack
import argparse
import hashlib
import os
import sys
import tempfile

import PIL
from PIL import Image, ImageDraw, ImageFont

FILE = Path(__file__).absolute()
VIDEO = 'a0deab003c162aaba07dcd2f18e077c0071d4dee75bf46e82a0290f113d2e7de'
CODEC = 'db3d7fa18e8aaf9295ba234204f31bf3e2db6a2ec31711d1a7b9fa45aafa0b1d'
QUEUE = 'aa18e25dd38f1c38f137eaabda793882bcf4b4cdfd8f3f327aff9b3b39b0a854'
# r173_queue.verify_data identity, then SHA256 of the 1162x4662 BGR triptych
# recomputed from the verified release, pixel-equal to the three native crops.
SCANS = {
    24: ('011dce86edf96111fd86be09e84cda13799cc0573dec3b015165865c808e2dd9', '7d76ad48252587dbd7824105a0cc15c7d623b7c5925111c6c452ced268a5319f'),
    114: ('7035809d58e8142c46b8442e0e8c7adc314c660a601157855dba9a283919e7a1', '5f8793fe4353419e16524febda2927c58d606713c8a88097af0ff34bc88e55df'),
    55: ('082195fac921fef84e2fcb7522596a4b7093ae5d98060fffc86f8869d3b0b2db', 'd5173e7f6e9a958c811e6ec3a44279b1aca9e2be422104a45e2b97a5679e2c42'),
    69: ('246e8c44daaece4308646b0acc31fe7b41747b63ec55409531c7bea3b5c37b2a', '0d0c582ebba47274a9888d1df9b3d3351b9993106b1753ec9050a1460d1e4a29'),
    37: ('8349a67b5bac8dcf8b8bcda3a668d01913365c25682901a815f336a7f3c10137', 'd89e780f74f896bb79fd6e380c98795c90f3659480714efc924137ffed9180c4'),
    63: ('f46dd5a9344312bd98e1cec04679851709537e5e90d407adace77aa857211a8e', '7b18ef9cecdb2d401c2dcf8e3c6cd203842c5e2afbe3faf3461900b4e273a4bb'),
    110: ('27ab0794e627ab45ac09203cc5667dfed14c0c72a9dd899d335b02ff27a9746c', 'e115887bcf2f085d713db8843eb8ff6c5a2da7a41099100bbb3631df09545cb8'),
}
VIEWS = [22,25,28]
TITLE = 'DTU · 3 small-overlapping images'
LABEL = 'Local view · RGB (left) / Mesh (right)'


def digest(x):
    return hashlib.sha256(x).hexdigest()


def codec():
    path = Path(os.environ.get('X',FILE.parent))/'r173_video_codec.py'
    if not path.exists():
        path = FILE.with_name(path.name)
    src = path.read_bytes()
    if digest(src) != CODEC:
        raise ValueError('R173 codec identity')
    mod = ModuleType('r173_video_codec')
    mod.__file__ = str(path)
    exec(compile(src,str(path),'exec'),vars(mod))
    return mod


C = codec()
np, cv2, av = C.np, C.cv2, C.av
need, sha, sig, read, save = C.need, C.sha, C.sig, C.read, C.save
SIZE, FPS, LEAD, MOTION = C.SIZES['pair'], C.FPS, C.SEG, C.COUNT
N = LEAD+MOTION
HD = (1920,1080)


def safe(root, name):
    p = root/name
    need(p.is_absolute() and p.resolve() == p and root in p.parents, p)
    return p


def bgr(p):
    raw = p.read_bytes()
    need(raw.startswith(b'\x89PNG\r\n\x1a\n') and raw[24] == 8, '8-bit PNG expected')
    x = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    need(x is not None and x.dtype == np.uint8, p)
    return x


def photos(root, n, base=None):
    if base is None:
        raw = bgr(safe(root,'review/inputs.png'))
        origin = 'review/inputs.png'
    else:
        release = safe(base,f'scan{n}/images')
        full = safe(base,f'scan{n}/image')
        if release.is_dir():
            raw = np.hstack([bgr(safe(release,f'{i:04d}.png')) for i in VIEWS])
            origin = 'small_overlap'
        else:
            imgs = [bgr(safe(full,f'{i:06d}.png')) for i in VIEWS]
            need(all(x.shape == (1200,1600,3) for x in imgs),'native photos')
            raw = np.hstack([x[38:,46:] for x in imgs])
            origin = 'native crop'
    need(raw.shape == (1162,4662,3) and digest(raw) == SCANS[n][1], ('source photo identity',n))
    images = [np.ascontiguousarray(x[:,:,::-1]) for x in np.hsplit(raw,3)]
    return images, dict(origin=origin, release=SCANS[n][0], triptych_bgr=SCANS[n][1],
                        rgb={str(i):digest(x) for i,x in zip(VIEWS,images)}, crop=[46,38,1554,1162])


def card(n, images, hd=False, motion=False):
    """No scene pixels are overprinted. All labels are on the title canvas."""
    ink, muted, teal = (27,39,47), (76,93,104), (0,110,107)
    bg, rule = (248,248,245), (180,193,194)
    canvas = Image.new('RGB', HD if hd else SIZE, bg)
    draw = ImageDraw.Draw(canvas)
    def text(x,y,s,px,colour=ink,bold=0,anchor='ls'):
        font = ImageFont.load_default(size=px)
        draw.text((x,y),s,font=font,fill=colour,anchor=anchor,stroke_width=bold,stroke_fill=colour)
        return font.getlength(s)
    def dotted(x,y,left,right,px,colour,align_right=False):
        font = ImageFont.load_default(size=px)
        width = font.getlength(left)+px+font.getlength(right)
        x -= width if align_right else 0
        x += text(x,y,left,px,colour)
        cx,cy,r = x+px*.5, y-px*.34, px*.082
        draw.ellipse((cx-r,cy-r,cx+r,cy+r),fill=colour)
        text(x+px,y,right,px,colour)
    if hd:
        text(53,109,'PILE',45,teal,1)
        draw.line((190,61,190,116),fill=rule,width=3)
        end = text(221,113,f'Scene {n}',62,ink,1)+221
        if motion:
            text(end+48,108,'Local view',42,teal)
        dotted(1864,106,*TITLE.split(' · '),40,ink,True)
        if motion:
            text(480,1009,'RGB',56,ink,1,anchor='ms')
            text(1440,1009,'Mesh',56,ink,1,anchor='ms')
            for i,im in enumerate(images):
                origin = 732+156*i
                canvas.paste(Image.fromarray(im).resize((144,108), Image.Resampling.LANCZOS),(origin,916))
                text(origin+72,1060,str(VIEWS[i]),25,muted,anchor='ms')
            return np.array(canvas)
        for y in (177,900):
            draw.line((54,y,1866,y),fill=rule,width=2)
        for col,(camera,x) in enumerate(zip(VIEWS,images)):
            origin = 54+612*col
            canvas.paste(Image.fromarray(x).resize((588,440), Image.Resampling.LANCZOS),(origin,261))
            text(origin+294,781,f'Camera {camera}',39,muted,anchor='ms')
        dotted(54,1006,*LABEL.split(' · '),43,teal)
        return np.asarray(canvas)
    text(68,104,'PILE',53,teal,1)
    draw.line((226,53,226,107),fill=rule,width=3)
    text(268,109,f'Scene {n}',72,ink,1)
    dotted(2490,100,*TITLE.split(' · '),48,ink,True)
    draw.line((70,143,2490,143),fill=rule,width=2)
    for col,(camera,x) in enumerate(zip(VIEWS,images)):
        origin = 71+814*col
        canvas.paste(Image.fromarray(x).resize((790,591), Image.Resampling.LANCZOS),(origin,169))
        text(origin+395,817,f'Camera {camera}',40,muted,anchor='ms')
    draw.line((70,851,2490,851),fill=rule,width=2)
    dotted(70,924,*LABEL.split(' · '),44,teal)
    return np.asarray(canvas)


def inputs(root, photo_root):
    """Check the render, decision and trajectory without opening any field or GT."""
    pins = {}
    def record(name):
        data = safe(root,name).read_bytes()
        pins[name] = digest(data)
        return C.json.loads(data)
    m = record('deliver/manifest.json')
    v = record('deliver/verified.json')
    inv = record('manifest/inventory.json')
    build = record('manifest/build.json')
    p = record('review/preview.json')
    replay = record('review/median_replay.json')
    curve = record('cameras/local.json')
    n = m['scan']
    need(n in SCANS and m['sources'] == VIEWS and m['tag'] == 'PileCenter local display' and
         n == inv['scan'] and inv['source'] == SCANS[n][0] and inv['queue'] == QUEUE and
         inv['render'] == VIDEO and inv['codec'] == CODEC and inv['fps'] == FPS and inv['count'] == MOTION,
         'R173 scan or protocol')
    need(m['decoder_check'] == pins['deliver/verified.json'] and m['outputs'] == v['videos'] and
         set(m['outputs']) == set(C.SIZES) and v['codec'] == 'libx264' and v['options'] == C.PARAMS and
         m['preview_sha256'] == pins['review/preview.json'] and
         m['curve_sha256'] == pins['cameras/local.json'], 'video receipts')
    need(m['field'] == inv['field'] and m['verified_sha256'] == inv['verified'] and
         all(m[k+'_sha256'] == inv['files'][f] for k,f in [('field','field.json'),('mesh','surface.ply'),
                                                            ('median','median.npz')]), 'model binding')
    cameras, selected = curve['frames'], m['decision']
    poses = sig(cameras)
    need(len(cameras) == MOTION and [q['frame'] for q in cameras] == list(range(MOTION)) and
         all(q['time'] == [i,FPS] and q['size'] == [1600,1200] for i,q in enumerate(cameras)) and
         m['pose_list'] == poses == v['cameras'] and sig(curve) == p['curve'] == selected['trajectory']
         and selected['reason'].strip() and selected['preview'] == sig(p), 'camera decision')
    need(p['token'] == sig(dict(info=inv,build=build)) and
         v['token'] == sig(dict(inputs=p['token'], selected=selected, cameras=poses)) and
         [f['frame'] for f in p['frames']] == list(C.KEYS) and
         all(f['camera'] == sig(cameras[f['frame']]) for f in p['frames']) and
         p['replay'] == sig(replay) and [r['camera'] for r in replay] == VIEWS and
         all(r['exact'] and r['pixels_changed'] == 0 for r in replay), 'preview or median replay')
    if build['capability'] == [7,0]:
        extra = record('manifest/v100.json')
        final = record('deliver/v100.json')
        rt = extra['runtime']
        need(final == dict(runtime=pins['manifest/v100.json'],manifest=pins['deliver/manifest.json'],
                           build=pins['manifest/build.json']) and extra['scan'] == n and
             extra['model']['verified'] == m['verified_sha256'] and extra['model']['mesh'] == m['mesh_sha256']
             and 'V100' in build['gpu'] == rt['build']['name'] and build['ptx'] == rt['clay_ptx'] and
             build['rasterizer'] == rt['rasterizer'] and build['compact'] == rt['compact']['binary'],
             'V100 delivery')
    else:
        need(build['capability'] == [8,0] and 'A800' in build['gpu'] and
             not (root/'deliver/v100.json').exists() and not (root/'manifest/v100.json').exists(), 'GPU identity')
    for tag,size in C.SIZES.items():
        path = safe(root,f'deliver/{tag}_local.mp4')
        proof = v['videos'][tag]
        need(proof['frames'] == MOTION and proof['fps'] == FPS and proof['duration'] == 8 and
             proof['size'] == list(size) and 0 <= proof['max_sample_mae'] < 6, ('source format',tag))
        if tag == 'pair' or path.exists():
            need(sha(path) == proof['sha256'] and path.stat().st_size == proof['bytes'], ('video digest',tag))
    imgs,photo = photos(root,n,photo_root)
    source = v['videos']['pair']
    return dict(scan=n, camera_ids=VIEWS, photos=photo, receipts=pins, pose_list=poses,
                field=m['field_sha256'], mesh=m['mesh_sha256'], median=m['median_sha256'],
                verified=m['verified_sha256'], gpu=build['gpu'], pair=source['sha256'],
                decoded=source['decoded']), imgs


def packets(movie,size):
    s = movie.streams.video[0]
    need(len(movie.streams) == 1 and s.codec_context.name == 'h264' and s.pix_fmt == 'yuv420p' and
         (s.width,s.height) == size and s.average_rate == FPS and s.duration*s.time_base == Fraction(s.frames,FPS),
         'video format')
    s.thread_count = 2
    return s


def copy_blocks(stages, export,size=SIZE):
    """Closed-GOP MP4 concatenation. The input payload, frame order and cadence stay unchanged."""
    offset, target, header = 0,None,None
    with av.open(str(export),'w',format='mp4',options={'movflags':'faststart'}) as out:
        for path,count in stages:
            with av.open(str(path)) as f:
                stream = packets(f,size)
                if target is None:
                    target = out.add_stream_from_template(stream)
                    header = stream.codec_context.extradata
                need(stream.codec_context.extradata == header, 'incompatible H.264 headers; use original PyAV build')
                i = 0
                for packet in f.demux(stream):
                    if packet.dts is None:
                        continue
                    need((i or packet.is_keyframe) and packet.dts == packet.pts and
                         packet.pts*packet.time_base == Fraction(i,FPS), 'segment timing or start frame')
                    packet.dts = packet.pts = offset+i
                    packet.duration = 1
                    packet.time_base = Fraction(1,FPS)
                    packet.stream = target
                    out.mux(packet)
                    i += 1
                need(i == count == stream.frames, ('packet count',path))
                offset += count


def inspect(path, counts, reference=None, *,size=SIZE,consume=None):
    """Stream every H.264 packet and every decoded RGB frame, including joins."""
    with path.open('rb') as f:
        header = f.read(1 << 20)
    need(0 < header.find(b'moov') < header.find(b'mdat'), 'missing faststart')
    payloads, pixels = [], []
    starts = set(np.cumsum([0]+counts[:-1]).tolist())
    max_mae = 0.
    with av.open(str(path)) as f:
        s = packets(f,size)
        need(s.frames == sum(counts), 'stream frame count')
        for packet in f.demux(s):
            if packet.dts is not None:
                i = len(payloads)
                need(packet.dts == packet.pts and packet.pts*packet.time_base == Fraction(i,FPS) and
                     (i not in starts or packet.is_keyframe), ('GOP or packet timestamp',i))
                payloads.append(digest(bytes(packet)))
            for frame in packet.decode():
                i = len(pixels)
                need(frame.pts*frame.time_base == Fraction(i,FPS), ('decoded timestamp',i))
                rgb = frame.to_ndarray(format='rgb24')
                pixels.append(digest(rgb))
                if consume is not None:
                    consume(rgb)
                if reference is not None:
                    max_mae = max(max_mae,cv2.norm(rgb,reference,cv2.NORM_L1)/rgb.size)
    need(sum(counts) == len(payloads) == len(pixels) and max_mae < 6., 'missing frame or title decode error')
    blocks, pos = [], 0
    for count in counts:
        end = pos+count
        blocks.append(dict(count=count,packet_sha256=sig(payloads[pos:end]),decoded_sha256=sig(pixels[pos:end])))
        pos = end
    proof = dict(sha256=sha(path),bytes=path.stat().st_size,frames=pos,seconds=pos/FPS,
                 size=list(size),fps=FPS,blocks=blocks)
    if reference is not None:
        proof['max_title_mae'] = max_mae
    return proof


def single(n):
    return f'scan{n}.mp4'


def overview_source(path, n, imgs, writer=None):
    """One RGB scale of 3/4 on both axes. No crop, frame insertion, blend or overprint."""
    lead = card(n,imgs,hd=True)
    frame = card(n,imgs,hd=True,motion=True)
    refs = []
    def emit(x):
        refs.append(cv2.resize(x,(64,36),interpolation=cv2.INTER_AREA))
        if writer is not None:
            writer.write(x)
    def motion(x):
        cv2.resize(x,(1920,720),dst=frame[180:900],interpolation=cv2.INTER_AREA)
        emit(frame)
    for _ in range(LEAD):
        emit(lead)
    original = inspect(path,[MOTION],consume=motion)
    need(len(refs) == N,'layout length')
    return original,np.stack(refs),digest(lead)


def overview_check(path,refs):
    # 30 x 30 pixels per sample, with boundaries on the exact panel limits.
    actual = []
    def sample(rgb):
        actual.append(cv2.resize(rgb,(64,36),interpolation=cv2.INTER_AREA))
    proof = inspect(path,[LEAD,MOTION],size=HD,consume=sample)
    delta = np.abs(np.stack(actual).astype('f4')-refs)
    def worst(x):
        return float(x.mean((1,2,3)).max())
    errors = dict(title=worst(delta[:LEAD]),heading=worst(delta[LEAD:,:6]),footer=worst(delta[LEAD:,30:]),
                  rgb=worst(delta[LEAD:,6:30,:32]),mesh=worst(delta[LEAD:,6:30,32:]))
    need(max(errors.values()) < 6., ('HD source mismatch',errors))
    print('HD_CHECK',path.name,proof['frames'],errors,flush=True)
    return proof,errors


def overview_name(n,count):
    return single(n) if count > 1 else 'overview.mp4'


def check_summary(root,rows):
    expected = [b for r in rows for b in r['overview']['blocks']]
    output = inspect(safe(root,'overview.mp4'),[LEAD,MOTION]*len(rows),size=HD)
    need(output['blocks'] == expected, 'overview packet or RGB mismatch')
    print('OVERVIEW',output['frames'],output['seconds'],output['sha256'],flush=True)
    return output


def outputs(rows):
    items = {single(r['scan']):[r['title'],r['motion']] for r in rows}
    if len(rows) > 1:
        items['reel.mp4'] = [block for groups in items.values() for block in groups]
    return items


def check_movies(root, rows):
    result = {}
    for name,blocks in outputs(rows).items():
        proof = inspect(safe(root,name),[b['count'] for b in blocks])
        need(proof['blocks'] == blocks, ('packet or RGB mismatch',name))
        result[name] = proof
        print('DECODED',name,proof['frames'],proof['seconds'],proof['sha256'],flush=True)
    return result


def make(out,clips,base,native=False):
    need(clips and not out.exists(), 'supply --clip and a fresh --out directory')
    out.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.reel-') as work:
        scratch = Path(work)
        folder = scratch/'release'
        folder.mkdir()
        rows, stages = [], []
        for k,root in enumerate(clips):
            source,imgs = inputs(root,base)
            n = source['scan']
            need(not any(r['scan'] == n or r['source']['pair'] == source['pair'] for r in rows),
                 'duplicate scene or video')
            print('SOURCE',n,source['gpu'],source['pair'],flush=True)
            path = safe(root,'deliver/pair_local.mp4')
            if native:
                original = inspect(path,[MOTION])
            else:
                export = folder/overview_name(n,len(clips))
                with ExitStack() as stack:
                    writer = C.Writer(stack,export,HD)
                    original,refs,card_digest = overview_source(path,n,imgs,writer)
                    writer.flush()
            motion = original['blocks'][0]
            need(original['sha256'] == source['pair'] and motion['decoded_sha256'] == source['decoded'],
                 'input decode changed from signed R173 release; use the original PyAV build')
            row = dict(scan=n,source=source,motion=motion,
                       timeline_frames=dict(title=[k*N,k*N+LEAD],motion=[k*N+LEAD,(k+1)*N]))
            rows.append(row)
            if not native:
                proof,errors = overview_check(export,refs)
                row.update(overview=proof,region_max_mae=errors,preencode_samples=digest(refs),
                           card_rgb_sha256=card_digest)
                stages.append((export,N))
                continue
            rgb = card(n,imgs)
            first = scratch/f'lead{n}.mp4'
            with ExitStack() as stack:
                writer = C.Writer(stack,first,SIZE)
                for _ in range(LEAD):
                    writer.write(rgb)
                writer.flush()
            proof = inspect(first,[LEAD],reference=rgb)
            row.update(title=proof['blocks'][0],max_title_mae=proof['max_title_mae'],card_rgb_sha256=digest(rgb))
            pair = [(first,LEAD),(path,MOTION)]
            copy_blocks(pair,folder/single(n))
            stages.extend(pair)
        if native:
            if len(rows) > 1:
                copy_blocks(stages,folder/'reel.mp4')
            movies = check_movies(folder,rows)
        else:
            movies = {overview_name(r['scan'],len(rows)):r['overview'] for r in rows}
            if len(rows) > 1:
                copy_blocks(stages,folder/'overview.mp4',HD)
                movies['overview.mp4'] = check_summary(folder,rows)
        m = dict(schema='R173-presentation-v1',program=sha(FILE),codec=CODEC,native=native,
                 versions=dict(av=av.__version__,numpy=np.__version__,cv2=cv2.__version__,pillow=PIL.__version__),
                 title=TITLE,label=LABEL,options=C.PARAMS,scene_order=[r['scan'] for r in rows],
                 ranges='zero-based, end exclusive',scenes=rows,outputs=movies,
                 scope='Presentation only. Original H.264 motion packets preserved.' if native else
                       'Presentation only. Original trajectory and cadence. Pair scaled uniformly by 0.75 into y=[180,900).')
        save(folder/'manifest.json',m)
        need(read(folder/'manifest.json') == m and not out.exists(), 'publication conflict')
        folder.rename(out)
        print('PUBLISHED',out,sha(out/'manifest.json'),flush=True)


def verify(out,clips,base):
    p = safe(out,'manifest.json')
    m = read(p)
    rows = m['scenes']
    order = [r['scan'] for r in rows]
    need(m['program'] == sha(FILE) and m['codec'] == CODEC and m['schema'] == 'R173-presentation-v1' and
         m['title'] == TITLE and m['label'] == LABEL and order == m['scene_order'] and
         len(order) == len(set(order)) > 0 and (not clips or len(clips) == len(rows)), 'reel identity')
    native = m['native']
    movies = {}
    for k,r in enumerate(rows):
        n,src = order[k],r['source']
        need(n == src['scan'] and src['photos']['triptych_bgr'] == SCANS[n][1] and
             src['photos']['release'] == SCANS[n][0] and src['camera_ids'] == VIEWS and
             r['motion']['count'] == MOTION and r['motion']['decoded_sha256'] == src['decoded'] and
             r['timeline_frames'] == dict(title=[k*N,k*N+LEAD],motion=[k*N+LEAD,(k+1)*N]),'scene mapping')
        if native:
            need(r['title']['count'] == LEAD and r['max_title_mae'] < 6.,'title proof')
        else:
            name = overview_name(n,len(rows))
            export = safe(out,name)
            need(max(r['region_max_mae'].values()) < 6.,'HD quality proof')
        if clips:
            check, imgs = inputs(clips[k],base)
            path = safe(clips[k],'deliver/pair_local.mp4')
            if native:
                original = inspect(path,[MOTION])
                card_digest = digest(card(n,imgs))
            else:
                original,refs,card_digest = overview_source(path,n,imgs)
                movies[name],errors = overview_check(export,refs)
                need(digest(refs) == r['preencode_samples'] and errors == r['region_max_mae'], 'HD reference drift')
            need(check == src and original['blocks'][0] == r['motion'] and original['sha256'] == src['pair']
                 and card_digest == r['card_rgb_sha256'], ('source drift',n))
        elif not native:
            movies[name] = inspect(export,[LEAD,MOTION],size=HD)
        if not native:
            need(movies[name] == r['overview'],'HD scene changed')
    if native:
        movies = check_movies(out,rows)
    elif len(rows) > 1:
        movies['overview.mp4'] = check_summary(out,rows)
    need(movies == m['outputs'], 'release changed')
    print('VERIFIED',out,sha(p),'with original inputs' if clips else 'release only',flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('phase',choices=('make','verify'))
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--clip',type=Path,action='append',default=[])
    ap.add_argument('--photos',type=Path,help='root of scanN/images/0022.png or scanN/image/000022.png')
    ap.add_argument('--native',action='store_true',help='optional 2560x960 packet-copy alternative to the HD overview')
    a = ap.parse_args(argv)
    out = a.out.absolute()
    clips = [p.absolute() for p in a.clip]
    base = a.photos.absolute() if a.photos else None
    paths = [*clips]+([base] if base else [])
    need(not base or clips, '--photos only with --clip')
    need(out.resolve() == out and all(p.resolve(strict=True) == p and p.is_dir() and p != out and
         out not in p.parents and p not in out.parents for p in paths),'use disjoint, non-linked directories')
    if os.name == 'nt':
        need(all(p.drive.upper() == 'D:' for p in [out,*paths]),'local D drive')
    else:
        v, j = Path(os.environ['V']),Path(os.environ['J'])
        need(v.name == 'VRLab' and v.resolve(strict=True) == v and Path('/XYAIFS00/HOME') in v.parents
             and j.parent == v and j.resolve(strict=True) == j and j/'out/reels' in out.parents
             and all(p.parent in (j/'out/video',j/'out/video-v100') for p in clips)
             and (not base or j in base.parents),'job directories')
    cv2.setNumThreads(1)
    if a.phase == 'make':
        make(out,clips,base,a.native)
    else:
        need(not a.native,'verify reads the layout from manifest.json')
        verify(out,clips,base)


if __name__ == '__main__':
    main()
