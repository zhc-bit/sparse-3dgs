"""Five-view MAtCha using original JPEG bytes. See the registered R185J comparison.

Only the R185 *adapter* is specialized here. Official MAtCha source, training
settings, image selection, and the completed R185 directories are untouched.
"""
from pathlib import Path
from hashlib import sha256

PARENT = "f22dc7e1dd03f5782c9824d099da3f6c9323cfafe5922d675e3ef7cd97e195fc"


def adapter():
    src = Path(__file__).resolve().with_name("r185_matcha.py")
    raw = src.read_bytes()
    if sha256(raw).hexdigest() != PARENT:
        raise RuntimeError("unexpected R185 adapter")
    code = raw.decode("utf8")
    edits = [
        ("{i:06d}.png", "{i:06d}.jpg"),
        ("choices=['posed','unposed']", "choices=['unposed']"),
        ("'R185-MAtCha' if posed else 'R185-Unposed'", "'R185J-Unposed'"),
        ("lossless decoded PNG", "original JPEG bytes, parent " + PARENT),
        ("                rgb.save(out,compress_level=1)",
         "                with out.open('xb') as fd:\n"
         "                    fd.write(img.read_bytes())\n"
         "            need(sha(out)==p['sha256'] and image.format=='JPEG','not original JPEG')"),
    ]
    for old,new in edits:
        if code.count(old) != 1:
            raise RuntimeError("R185 adapter layout: "+old)
        code=code.replace(old,new)
    namespace = dict(__file__=__file__,__name__="frozen_r185j")
    exec(compile(code, str(src)+"[jpeg]", "exec"),namespace)
    return namespace


if __name__=="__main__":
    adapter()["main"]()
