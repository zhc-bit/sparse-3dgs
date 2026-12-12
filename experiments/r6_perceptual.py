"""R6: LPIPS-Squeeze v0.1 for frozen RGB replay. No network calls."""
import hashlib, io, os, sys, zipfile
from pathlib import Path
import numpy as np
import torch
from . import r6_library as L
from . import real_anchor_surface as s

def main():
    dst=L.R/'perceptual'
    module=L.checked(L.R2/'src/MAtCha-official/2d-gaussian-splatting')
    sys.path.insert(0,str(module))
    from lpipsPyTorch.modules import lpips
    wheel=L.checked(dst/'lpips-0.1.4-py3-none-any.whl')
    with zipfile.ZipFile(wheel) as z:
        payload=z.read('lpips/weights/v0.1/squeeze.pth')
    file=L.checked(dst/'checkpoints/squeezenet1_1-b8a52dc0.pth')
    assert s.sha(file).startswith('b8a52dc0')
    weights=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True)
    torch.hub.set_dir(str(dst))
    lpips.get_state_dict=lambda *args: {k.replace('lin','').replace('model.',''):v for k,v in weights.items()}
    torch.hub.download_url_to_file=lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('offline only'))
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    metric=lpips.LPIPS(net_type='squeeze',version='0.1').eval().cuda()
    def image(x):
        return (torch.as_tensor(x,dtype=torch.float32,device='cuda').permute(2,0,1).unsqueeze(0)*2-1)
    records=[]
    with torch.inference_mode():
        for n in L.N:
            d=L.R/'rgb'/f'scan{n}'
            meta=s.read(d/'heldout-rgb.json')
            with np.load(s.verified(d/'heldout-rgb.npz',meta['npz_sha256']))as a:
                for cid in L.HELD:
                    key=f'view{cid}_'
                    target=image(a[key+'gt_uint8']/255.)
                    assert float(metric(target,target).item())==0
                    for arm,scores in meta['arms'].items():
                        x=image(a[key+arm+'_pred_float32'])
                        assert x.min()>=-1 and x.max()<=1
                        val=float(metric(x,target).item())
                        assert np.isfinite(val)
                        records.append(dict(scan=n,view=cid,arm=arm,lpips_squeeze=val,
                            source=meta['npz_sha256'],psnr_scene=scores['equal_view_psnr_db'],ssim_scene=scores['equal_view_ssim']))
            L.table(dst/'rgb-views.csv',records)
    results=[]
    for arm in sorted(set(r['arm'] for r in records)):
        group=[r for r in records if r['arm']==arm]
        assert len(group)==16
        row=dict(arm=arm,**{k:float(np.mean([r[k] for r in group]))for k in ['lpips_squeeze','psnr_scene','ssim_scene']})
        print(row,flush=True)
        results.append(row)
    L.table(dst/'average.csv',results)
    s.put(dst/'report.json',dict(code=s.sha(Path(__file__)),weights=s.sha(file),
        wheel=s.sha(wheel),head=hashlib.sha256(payload).hexdigest(),summary=results,records=len(records),
        evaluator='MAtCha LPIPS squeeze v0.1, RGB 256, [-1,1], no TF32; exact-zero self tests.'))
if __name__=='__main__':main()

