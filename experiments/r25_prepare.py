"""25A0. Download each public NVIDIA file inside the round directory.
Integrity is pinned to the official Git blob or LFS SHA. Never import during download.
"""
import os,hashlib,json,concurrent.futures,subprocess,time
from pathlib import Path
REV='d4830559772a5795c9d136302c5b197d6418d3fb'
BLOBS=[{"rfilename":".gitattributes","blobId":"a6344aac8c09253b3b630fb776ae94478aa0275b","size":1519},{"rfilename":"LICENSE.txt","blobId":"e1ac3481890baf3aeaa168a8c50cb19ccd3750fb","size":15848},{"rfilename":"NOTICE","blobId":"69672322a47182950202e052bc2c2aeba121324d","size":128},{"rfilename":"README.md","blobId":"db93b80d4557e157c4d59ea5c2bd0d9632345e26","size":12400},{"rfilename":"model_index.json","blobId":"85f50327e225d939cae313227c9959e045bbf12a","size":598},{"rfilename":"scheduler/scheduler_config.json","blobId":"86ec537eb6f4fcbe2475ad8c2cc5d5f115f5147f","size":700},{"rfilename":"text_encoder/config.json","blobId":"383e0f993481f10641c825603f890db53fb351c7","size":607},{"rfilename":"text_encoder/model.safetensors","blobId":"2a15244d500b3f15e33c70fb298b91591701efd0","size":1361596304,"lfs":{"sha256":"67e013543d4fac905c882e2993d86a2d454ee69dc9e8f37c0c23d33a48959d15","size":1361596304,"pointerSize":135}},{"rfilename":"tokenizer/merges.txt","blobId":"76e821f1b6f0a9709293c3b6b51ed90980b3166b","size":524619},{"rfilename":"tokenizer/special_tokens_map.json","blobId":"eaf8780e3c90b1af01a8574bf8596a9acebe6858","size":574},{"rfilename":"tokenizer/tokenizer_config.json","blobId":"5cbae76df7b04817c22e55b65d8dc90888687ca6","size":885},{"rfilename":"tokenizer/vocab.json","blobId":"469be27c5c010538f845f518c4f5e8574c78f7c8","size":1059962},{"rfilename":"unet/config.json","blobId":"8d8f6965cd1d3d9fc2c4c2d02b8b0819c45e3b51","size":1856},{"rfilename":"unet/diffusion_pytorch_model.safetensors","blobId":"9e325096828a404e19e44407caada06cd29ec4f8","size":3463726504,"lfs":{"sha256":"cf723d40f29c6915b6ac2aac3c1dab4fe685afe35a41e725ad63a34124c0ec46","size":3463726504,"pointerSize":135}},{"rfilename":"unet/unet_2d_condition.py","blobId":"e13fb3572a2d5a7db3e32d4050e3e27e91b9a27c","size":69247},{"rfilename":"vae/autoencoder_kl.py","blobId":"f0c8fe0d862e853376f7288bfe6299a9f629a904","size":24456},{"rfilename":"vae/config.json","blobId":"cfcd37ca7188dbdea03a1b369c8d850bee1fd765","size":702},{"rfilename":"vae/diffusion_pytorch_model.safetensors","blobId":"8ecad911525d979ea3c4ea44bbaac0954a3fe2ba","size":338717612,"lfs":{"sha256":"d3aa93824c839302d1103d72b0ea933df65206945b0e93140328562fffa6cf65","size":338717612,"pointerSize":134}}]
PIPE='43f8f31942fd34d5267d89c4f9ebed4796db8920'
BASE=Path(os.environ['R25']).resolve()
assert BASE==Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round25/job-13132146')
DEST=BASE/'model'/'difix_ref'
def check(path,row):
    if not path.is_file() or path.is_symlink():return None
    if row.get('size',path.stat().st_size)!=path.stat().st_size:return None
    sha=hashlib.sha256()
    git=hashlib.sha1(b'blob '+str(path.stat().st_size).encode()+b'\0')
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):
            sha.update(b)
            if 'lfs' not in row:git.update(b)
    if 'lfs' in row:ok=sha.hexdigest()==row['lfs']['sha256']
    else:ok=git.hexdigest()==row['blobId']
    if ok:return sha.hexdigest()
def fetch(row):
    f=row['rfilename'];path=DEST/f;temp=path.with_name(path.name+'.part')
    path.parent.mkdir(parents=True,exist_ok=True)
    for p in (path,temp):assert p.resolve()==p
    sha=check(path,row);t=time.monotonic()
    if not sha:
        assert not path.exists(),str(path)
        url=('https://hf-mirror.com/nvidia/difix_ref/resolve/'+REV+'/'+f if 'size' in row else
             'https://ghfast.top/https://raw.githubusercontent.com/nv-tlabs/Difix3D/main/src/pipeline_difix.py')
        for i in range(3):
            if check(temp,row):break
            flags=['-C','-'] if temp.exists() and 'lfs' in row and temp.stat().st_size<row['size'] and i<2 else []
            print('GET',f,i,flags,flush=True)
            p=subprocess.run(['curl','-q','-fsSL','--connect-timeout','9','--max-time','300' if 'lfs' in row else '45',*flags,url,'-o',str(temp)])
            if p.returncode==0 and check(temp,row):break
            print('RETRY',f,p.returncode,temp.stat().st_size if temp.exists() else 0,flush=True)
            time.sleep(1+i)
        sha=check(temp,row)
        if not sha:print('FAIL',f,flush=True);return None
        os.replace(temp,path)
    print('VERIFIED',f,path.stat().st_size,sha,round(time.monotonic()-t,1),flush=True)
    return dict(path=f,sha256=sha,size=path.stat().st_size)
if __name__=='__main__':
    rows=sorted(BLOBS,key=lambda x:-x['size'])
    rows.insert(0,dict(rfilename='pipeline_difix.py',blobId=PIPE))
    with concurrent.futures.ThreadPoolExecutor(4) as exe:
        entries=list(exe.map(fetch,rows))
    assert all(entries),[z['rfilename'] for z,y in zip(rows,entries) if not y]
    tmp=DEST/'seal.tmp'
    tmp.write_text(json.dumps(dict(repo='nvidia/difix_ref',ref=REV,pipe=PIPE,files=entries),indent=2))
    os.replace(tmp,DEST/'verified.json')
    print('COMPLETE',REV,len(entries),sum(a['size'] for a in entries),flush=True)
