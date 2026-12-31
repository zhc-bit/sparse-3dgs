"""TNT five-view JPEG audit. Usage: python -Bu r185j_score.py Truck [--poses-only].

Reuse the frozen RGB-only scorer in memory. Read and write only R185J-Unposed
attempts and evaluations (the raw RGB manifest and laser data stay shared).
"""
import hashlib
from pathlib import Path


BASE = "588942d90d7b7eef8ee835c9afc431c5bec64ee43372a0ff62559d558f2c6491"
HERE = Path(__file__).absolute()
SCORE = HERE.with_name("r185_eval_unposed.py")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_driver():
    data = SCORE.read_bytes()
    if SCORE.resolve() != SCORE or digest(data) != BASE:
        raise ValueError("unexpected R185 scorer")
    src = data.decode("utf-8")
    edits = [
        ("R185-Unposed", "R185J-Unposed", 4),
        ("R185_UNPOSED_", "R185J_UNPOSED_", 2),
        ('"R185_CAM"', '"R185J_CAM"', 1),
        ('"%06d.png"', '"%06d.jpg"', 1),
        ("r185_eval_unposed.py Truck", "r185j_score.py Truck", 1),
        ('==rec["source"][q["name"]], "mismatched RGB"',
         '==rec["source"][q["name"]]==p["sha256"], "not a byte-identical JPEG"', 1),
        ('    save(out/"prepared.json",info)',
         '    info.update(jpeg_driver=PROOF,log_path=str(out/"run.log"),'
         'reconstruction_driver_sha256=cfg.get("driver"))\n    save(out/"prepared.json",info)', 1),
        ('    out.mkdir(parents=True)',
         '    out.mkdir(parents=True)\n    save(out/"driver.json",PROOF)', 1),
    ]
    for old,new,n in edits:
        if src.count(old) != n:
            raise ValueError("unexpected substitution count: "+old)
        src = src.replace(old,new)
    if "R185-Unposed" in src or src.count("out/R185J-Unposed") != 2:
        raise ValueError("JPEG evaluation is not isolated")
    proof = dict(base=str(SCORE),base_sha256=BASE,driver=str(HERE),
                 driver_sha256=digest(HERE.read_bytes()),effective_sha256=digest(src.encode()),
                 edits=edits,input="5 original JPEG files renamed only, byte-identical")
    print("R185J_DRIVER",proof["driver_sha256"],BASE,proof["effective_sha256"],flush=True)
    ns = dict(__name__="r185j_driver",__file__=str(HERE),PROOF=proof)
    exec(compile(src,"<r185j:"+proof["effective_sha256"]+">","exec"),ns)
    return ns


if __name__=="__main__":
    load_driver()["main"]()
