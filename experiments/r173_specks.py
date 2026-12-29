"""Read-only comparison of two sealed R173 turn previews, before and after fixed 3D selection."""
from pathlib import Path
import argparse, hashlib, json, os, tempfile
import cv2 as cv
import numpy as np

KEYS = [0,30,60,90,120,150,180,210,239]
CUTS = (8,20,40)
HOUSE = '2ec4deb0494b3de721632e66fa2ec6dceba9540f76d4bc51c4d87e6972f471f5'
CLEAN = '8f6101fce0699a31df2e2b7359d270cf498f73eb8cf8834139658401d027ee54'


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sig(obj):
    return sha(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def raw(root,name):
    p = root/name
    need(root in p.parents and p.resolve()==p,'unsafe input')
    return p.read_bytes()


def preview(root):
    read = lambda name:json.loads(raw(root,name))
    info,build = read('manifest/inventory.json'),read('manifest/build.json')
    p,cam = read('review/preview.json'),read('cameras/local.json')
    replay = read('review/median_replay.json')
    need(p['token']==sig(dict(info=info,build=build)) and p['curve']==sig(cam) and
         p['replay']==sig(replay) and [r['camera'] for r in replay]==[22,25,28] and all(r['exact'] for r in replay)
         and len(cam['frames'])==240 and [r['frame'] for r in p['frames']]==KEYS,'preview seal')
    need(all(row['camera']==sig(cam['frames'][i]) and cam['frames'][i]['frame']==i
             for row,i in zip(p['frames'],KEYS)), 'frame order or camera')
    fg = build['foreground']
    need(info['wide_display']==fg['recipe'] and fg['recipe']['background']=='white' and
         fg['recipe']['program']==cam['script']==HOUSE,'white presentation identity')
    model = {k:info[k] for k in ('scan','verified','source','field','files','render','codec','wide_display')}
    need({'field.json','median.npz','surface.ply','geometry.npz','angles.bin'} <= model['files'].keys(),'files')
    return model,fg,p,sig(cam['frames'])


def bind(a,b):
    ma,fa,pa,xa = preview(a)
    mb,fb,pb,xb = preview(b)
    need(ma==mb and fa['sources']==fb['sources'],'different model, sources or display recipe')
    need(pa['curve']==pb['curve'] and xa==xb,'different camera path')
    cfg = fb['gaussians']['config']
    need(cfg['script']==CLEAN and cfg['house']==HOUSE and cfg['poses']==xa and
         all(fb[k]['before']==fa[k] and fb[k]['config']==cfg for k in ('vertices','gaussians')),
         'cleanup was not derived from this selection')
    delivered = (a/'deliver/manifest.json').exists()
    if delivered:
        data = raw(a,'deliver/manifest.json')
        m = json.loads(data)
        need(sha(data)==cfg['base_manifest'] and m['pose_list']==xa and m['verified_sha256']==ma['verified']
             and m['preview_sha256']==sha(raw(a,'review/preview.json')), 'base delivery mismatch')
    evidence = dict(scan=ma['scan'],verified=ma['verified'],files=ma['files'],poses=xa,curve=pa['curve'],
                    preview_sha256=[sha(raw(d,'review/preview.json')) for d in (a,b)],
                    base_manifest_checked=delivered,cleanup=cfg)
    return pa['frames'],pb['frames'],evidence


def pair(root,row):
    data = raw(root,"review/pair_%03d.png"%row['frame'])
    need(sha(data)==row['pair_png'],'changed pair PNG')
    image = cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_UNCHANGED)
    need(image is not None and image.shape==(960,2560,3) and image.dtype==np.uint8,'PNG layout')
    return np.hsplit(image,2)


def mask_stats(ink,cut):
    n,label,stats,_ = cv.connectedComponentsWithStats((ink>=cut).astype('u1'),connectivity=8)
    need(n>1,'no foreground')
    area = stats[:,cv.CC_STAT_AREA]
    main = 1+int(area[1:].argmax())
    body = (label==main).astype('u1')
    # Fill the external contour so that window holes never count as exterior.
    outline = cv.findContours(body,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    outside = cv.drawContours(np.ones_like(body),outline,-1,0,cv.FILLED)
    ids = (outside>0)&(label>0)
    nearest = np.full(n,np.inf)
    if ids.any():
        dist = cv.distanceTransform(outside,cv.DIST_L2,cv.DIST_MASK_PRECISE)
        np.minimum.at(nearest,label[ids],dist[ids])
    small = np.isfinite(nearest)&(area<=100)
    def count(m):
        return [int(m.sum()),int(area[m].sum())]
    return body.astype(bool),dict(main=int(area[main]),near=count(small&(nearest<3)),
           isolated=count(small&(nearest>=3)),far=count(small&(nearest>=8)),
           large=count(np.isfinite(nearest)&(area>100)))


def compare(x,y,cut):
    a,before = mask_stats(x,cut)
    b,after = mask_stats(y,cut)
    lost = int((a&~b).sum())
    return a,dict(before=before,after=after,lost=lost,lost_pct=100*lost/before['main'],
                  vanished=int((a&(y<cut)).sum()),gained=int((b&~a).sum()))


def crops(sheet,j,i,body,images,records):
    y,x = np.where(body)
    # Fixed before-only landmarks for both variants and both channels.
    areas = (y<=y.min()+6,x<=x.min()+6,x>=x.max()-6)
    anchors = []
    for zone,sel in enumerate(areas):
        k = np.argmin((x[sel]-np.median(x[sel]))**2+(y[sel]-np.median(y[sel]))**2)
        u,v = int(np.clip(x[sel][k]-100,0,1080)),int(np.clip(y[sel][k]-100,0,760))
        anchors.append([u,v,200,200])
        for side in range(2):
            for arm in range(2):
                dx,dy = 62+206*(6*side+2*zone+arm),60+j*206
                sheet[dy:dy+200,dx:dx+200] = images[arm][side][v:v+200,u:u+200]
                if j==0:
                    text = ('RGB','Mesh')[side]+' '+('roof','left','right')[zone]+' '+('A','B')[arm]
                    cv.putText(sheet,text,(dx,36),0,.68,(30,30,30),1,cv.LINE_AA)
    cv.putText(sheet,'%03d'%i,(5,166+j*206),0,.72,(30,30,30),2,cv.LINE_AA)
    records['crops_xywh'] = anchors


def run(a,b,out=None):
    cv.setNumThreads(1)
    first,last,proof = bind(a,b)
    print('BOUND scan',proof['scan'],'model',proof['verified'],'poses',proof['poses'],
          'base_manifest_checked',proof['base_manifest_checked'],flush=True)
    sheet = np.full((60+206*9,62+206*12,3),236,'u1') if out else None
    rows = []
    for j,(x,y) in enumerate(zip(first,last)):
        images = [pair(a,x),pair(b,y)]
        row = dict(frame=x['frame'])
        for side,name in enumerate(('RGB','Mesh')):
            ink = [255-im[side].min(axis=2) for im in images]
            row[name] = {}
            for t in CUTS:
                body,row[name][str(t)] = compare(*ink,t)
                if sheet is not None and side==1 and t==20:
                    crops(sheet,j,row['frame'],body,images,row)
        rows.append(row)
    print('Frame | RGB A->B (islands/px) lost% vanished | Mesh A->B (islands/px) lost% vanished   cut=20 gap>=3')
    def fmt(q):
        data = ['%d/%d'%tuple(q[k]['isolated']) for k in ('before','after')]
        return '%9s->%-9s %7.3f %7d'%(*data,q['lost_pct'],q['vanished'])
    for r in rows:
        print('%5d'%r['frame'],*(fmt(r[k]['20']) for k in ('RGB','Mesh')),sep=' | ')
    summary = []
    for t in CUTS:
        for key in ('RGB','Mesh'):
            q = [r[key][str(t)] for r in rows]
            item = dict(cut=t,channel=key)
            for cat in ('isolated','near','far','large'):
                item[cat] = [np.sum([r[k][cat] for r in q],axis=0).tolist() for k in ('before','after')]
            m = int(np.argmax([r['lost_pct'] for r in q]))
            item.update(max_loss_pct=q[m]['lost_pct'],frame=KEYS[m],max_lost_px=max(r['lost'] for r in q),
                        max_vanished_px=max(r['vanished'] for r in q))
            print('SUM',t,key,'isolated',item['isolated'],'far',item['far'],'large',item['large'],
                  'max_loss %.4f%% @%03d'%(item['max_loss_pct'],item['frame']))
            summary.append(item)
    note = ('A=before B=after. White deficit=max channel difference from 255. [islands,pixels], '
            '8-connected area <=100, nearest exterior pixel-centre gap >=3 px (far >=8 subset). '
            'Main loss includes detached pixels, vanished excludes them. Attached burrs and internal holes '
            'are not specks. Nine preview frames only, no geometry or temporal quality claim.')
    print(note)
    result = dict(program=sha(Path(__file__).read_bytes()),binding=proof,summary=summary,frames=rows,note=note)
    if out:
        ok,png = cv.imencode('.png',sheet)
        need(ok,'contact encode')
        result['contact_sha256'] = sha(png)
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            folder = Path(tmp)/'stage'
            folder.mkdir()
            (folder/'contact.png').write_bytes(png.tobytes())
            (folder/'stats.json').write_text(json.dumps(result,allow_nan=False,indent=2),encoding='utf8')
            need(not out.exists(),'output exists')
            folder.rename(out)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--before',required=True,type=Path)
    p.add_argument('--after',required=True,type=Path)
    p.add_argument('--out',type=Path,help='optional fresh directory under J/out')
    args = p.parse_args(argv)
    roots = [d.absolute() for d in (args.before,args.after)]
    roots = [d.parent if d.name=='review' else d for d in roots]
    need(roots[0]!=roots[1] and all(d.is_dir() and d.resolve()==d for d in roots),'preview folders')
    out = args.out.absolute() if args.out else None
    if out:
        j = Path(os.environ['J'])
        need(j.is_absolute() and j.resolve()==j and j.is_dir() and j/'out' in out.parents and
             not out.exists() and out.resolve()==out and all(r not in out.parents for r in roots),
             'use separate new directory under J/out')
    return run(*roots,out)


if __name__=='__main__':
    main()
