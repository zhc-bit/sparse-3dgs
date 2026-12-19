"""Verify the actual upstream receipts after training.
align_charts runs in-process. Its effective command is the original started
event in round2-align.jsonl, not a subprocess invocation.
"""
import argparse,json,sys
from pathlib import Path
from . import r44_mipmatch as M,r44_mipdata as data,r43_record as rec
import numpy as np
def seal(scene,pin):
    src,v=M.sources(scene,pin);root=M.path(scene)
    sfm=root/'sfm';model=root/'model'
    req=dict(scene=scene,lock=pin,source=rec.sha(src/'verified.json'),upstream=M.up.OFFICIAL_SHA,
             adapter=rec.sha(Path(M.up.__file__).resolve()),driver=rec.sha(Path(M.__file__).resolve()))
    files=[model/M.PLY,model/'cfg_args',sfm/'cameras.json']
    for stage,out in [('sfm',sfm),('align',sfm),('refine',model)]:
        meta=out/('round2-'+stage+'.json')
        history=meta.with_suffix('.jsonl')
        events=[json.loads(s) for s in history.read_text().splitlines()]
        r=rec.read(meta);fp=r['fingerprint']
        assert fp['stage']==stage and fp['official']==req['upstream'] and fp['adapter']==req['adapter']
        assert events[0]['action']=='started' and events[0]['fingerprint']==fp and events[-1]['action']=='complete'
        assert r['artifacts']==M.outputs(stage,out)==events[-1]['artifacts']
        assert Path(events[0]['command'][0])==M.REPO/'scripts'/(M.up.SCRIPTS[stage]+'.py')
        assert '--output_path' in events[0]['command'] and str(out)==events[0]['command'][events[0]['command'].index('--output_path')+1]
        files.extend([meta,history])
        if stage=='align':
            assert [q['action'] for q in events]==['started','complete']
            assert fp['sfm']==rec.sha(sfm/'round2-sfm.json')
            assert events[0]['command']==[str(M.REPO/'scripts/align_charts.py'),'--source_path',str(sfm),'--mast3r_scene',str(sfm),'--output_path',str(sfm)]
        else:
            a=out/('actual-'+stage+'.json')
            argv=rec.read(a)['argv'];files.append(a)
            command,=[q['argv'] for q in events if q['action']=='subprocess']
            if stage=='refine':
                assert command==argv+['--checkpoint_iterations',*map(str,range(1000,7000,1000))]
                assert argv[argv.index('--iterations')+1]=='7000' and '--use_mip_filter' in argv
                assert fp['charts']==rec.sha(sfm/'charts_data.npz') and fp['cameras']==rec.sha(sfm/'cameras.json')
            else:
                assert fp['manifest']==rec.sha(src/'input.json') and command==argv
                assert '--use_all_images' in argv and '--use_calibrated_poses' in argv
                assert argv[argv.index('--scene_path')+1]==str(src)
    pos=rec.read(sfm/'cameras.json')
    assert [Path(x).name for x in pos['filepaths']]==[f'{j:06d}.png' for j in range(data.N)]
    err=float(np.abs(np.linalg.inv(np.array([q['E'] for q in v]))-np.array(pos['cams2world'])).max())
    assert err<1.e-3
    with (model/M.PLY).open('rb') as f:
        lines=f.read(4096).split(b'end_header')[0].decode('ascii').splitlines()
    num,=[int(x.split()[-1]) for x in lines if x.startswith('element vertex ')]
    assert num>0
    rec.seal(root,req,files,pose_max_abs_error=err,vertices=num,verifier=rec.sha(Path(__file__).resolve()))
    rec.verify(root,req)
    print('MODEL'+str(data.N),scene,'M0',num,err,rec.sha(root/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scene',required=True,choices=data.SCENES);p.add_argument('--pin',required=True)
    a=p.parse_args();M.configure();seal(a.scene,a.pin)
