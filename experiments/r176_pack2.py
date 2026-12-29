"""V2 writer; mixed raw/V1/V2 reader. No deletion or migration.

  pack|verify|restore --receipt PATH --sha256 SHA [original pack arguments]
  rescore|summary|unified|dispatch|expand [original archived arguments]
  dispatch179 [original R179 arguments] --archived

Requires V J PACK2_176_SHA PACK176 PACK176_SHA POINTORDER176 POINTORDER176_SHA
and the original launch variables. Reader routes also require ARCHIVED176 and
ARCHIVED176_SHA. POINTORDER176_LIMIT_MIB defaults to 8192. The --limit-mib
option of pack/restore is the original on-disk write limit. Use Python -Bu.
"""
import hashlib
import os
from pathlib import Path
import re
import sys
from types import FunctionType, ModuleType, SimpleNamespace as NS

HERE = Path(__file__).absolute()
PACK = "e80eb9b61739c33b69170b091ddc29fef47a32120978c72ad578d92b558af70b"
ORDER = "9e2136101d747ccca15b2f9e37f4d6f566a459a52ed7beb6159093c1e0166ae1"
ARCHIVED = "16809a19b2835b166850d7050d7ca3b071e750dad8a0677667a961ea4da981e4"
DISPATCH = "94d1e9632ec5a6bfad66e16d5abf6719c4f449bae5480f0eb2b62078ea51e678"
SCHEMA = "r176.pack.2"


def need(ok,message):
    if not ok:
        raise ValueError(str(message))


def check(j,path,h):
    need(path.is_absolute() and j in path.parents and path.resolve(strict=True)==path
         and not path.is_symlink() and re.fullmatch("[a-f0-9]{64}",h),("program",path))
    code = path.read_bytes()
    need(hashlib.sha256(code).hexdigest()==h,("program changed",path))
    return code


def load(j,path,h):
    m = ModuleType(path.stem)
    m.__file__ = str(path)
    exec(compile(check(j,path,h),str(path),"exec"),vars(m))
    return m


def release(j,archived=False):
    v = Path(os.environ["V"])
    need(__debug__ and sys.byteorder=="little" and j==Path(os.environ["J"]) and
         j.is_absolute() and j.resolve(strict=True)==j and v.name=="VRLab" and j.parent==v,
         "workspace or Python flags")
    need((sys.platform=="linux" and v.parts[:3]==("/","XYAIFS00","HOME")) or
         (os.name=="nt" and j.drive.upper()=="D:" and
          ("reports","round176","pointorder") in list(zip(j.parts,j.parts[1:],j.parts[2:]))),
         "allocation")
    paths = {HERE:os.environ["PACK2_176_SHA"]}
    pins = dict(PACK176=PACK,POINTORDER176=ORDER)
    if archived:
        pins["ARCHIVED176"] = ARCHIVED
    for k,h in pins.items():
        need(os.environ[k+"_SHA"]==h,k)
        f = Path(os.environ[k])
        need(f not in paths,"script aliases")
        paths[f] = h
    for path,h in paths.items():
        check(j,path,h)
    return paths


def bind(fn,**refs):
    """Rebind selected names for a single call path; never change source globals."""
    clone = FunctionType(fn.__code__,dict(fn.__globals__,**refs),fn.__name__,
                         fn.__defaults__,fn.__closure__)
    clone.__kwdefaults__ = fn.__kwdefaults__
    return clone


def wrapped(e):
    # Keep the original pack accounting and diagnostic fields separate from
    # the exactly checked, unmodified point-order entry.
    item = {k:e[k] for k in ("name","file","original_bytes","original_sha256","bytes","sha256")}
    stats = dict(codec=e["codec"],raw=e["raw_count"],retained=e["data_down"]["shape"][0])
    return dict(item,block_types=stats,pointorder=e)


def reader(j):
    """Call under the existing score lock. Reuse the original manifest index."""
    files = release(j)
    p = load(j,Path(os.environ["PACK176"]),PACK)
    o = load(j,Path(os.environ["POINTORDER176"]),ORDER)
    limit = int(os.environ.get("POINTORDER176_LIMIT_MIB","8192"))
    need(p.SCHEMA=="r176.pack.1" and o.PACK==PACK and p.KEYS==("mesh","s2d","d2s")
         and 0<limit<=14336,"unsupported release or memory setting")

    def unchanged(c):
        need(c.j==j and release(j)==files,"changed job or deployment")

    def write(c,key,path,level,budget):
        if key!="d2s":
            return p.write_blob(c,key,path,level,budget)
        return wrapped(o.write_blob(p,c,path,level,budget,limit_mib=limit))

    def decoder(q):
        def recover(c,key,d,entry,writer=None):
            if key!="d2s":
                return p.recover(c,key,d,entry,writer=writer)
            e = entry["pointorder"]
            need(entry==wrapped(e),"d2s accounting")
            return o.recover(p,c,d,e,writer=writer,mesh_entry=q["entries"]["mesh"],limit_mib=limit)
        return recover

    def inspect(c,manifest,archive_sha,*,published=True):
        unchanged(c)
        q = p.read(p.safe(c.cp.parent,manifest),archive_sha)
        if q["schema"]==p.SCHEMA:
            run = p.inspect
        else:
            need(q["schema"]==SCHEMA,"unknown archive schema")
            run = bind(p.inspect,HERE=HERE,SCHEMA=SCHEMA,recover=decoder(q))
        # Frozen inspect requires exact manifest twins, verifies all three
        # hashes through the original unified verifier, checks any live PLY,
        # and rechecks both completion receipts and the manifest on return.
        result,again = run(c,manifest,archive_sha,published=published)
        need(again==q and result==c.r["result"],"changed archive or result")
        unchanged(c)
        return result,q

    def pack(c,level,room):
        unchanged(c)
        stage = bind(p.pack,HERE=HERE,SCHEMA=SCHEMA,write_blob=write,inspect=inspect)
        h,q = stage(c,level,room)
        # The original staging pass already decoded every member. Verify again
        # against the published index, including the full d2s and data_down.
        result,final = inspect(c,c.cp,h)
        need(q==final and result==c.r["result"],"published archive check")
        return h,q

    def restore(c,q,parts,room):
        unchanged(c)
        h = p.sha(c.cp)
        need(p.read(c.cp,h)==q,"published manifest changed")
        # Called only after complete verification by the CLI. Verify here too
        # so direct API callers cannot bypass the preflight.
        inspect(c,c.cp,h)
        if q["schema"]==p.SCHEMA:
            p.restore(c,q,parts,room)
        else:
            bind(p.restore,recover=decoder(q))(c,q,parts,room)
        inspect(c,c.cp,h)

    def verify_folder(job,u,root,record,req):
        need(job==j and p.sha(p.safe(j,u.THIS))==p.UNIFIED and req["program"]==p.UNIFIED,
             "foreign score job")
        done = p.safe(j/"out",root/"complete.json")
        twin = p.safe(root,Path(record["attempt"])/"complete.json")
        stamp = p.sha(done)
        need(twin.parent.parent==root and p.sha(twin)==stamp and p.read(done,stamp)==record
             and record["request"]==req,"receipt pair")
        cp = p.index(j,stamp)
        archive = p.sha(cp) if cp.exists() else None
        result = bind(p.verify_folder,inspect=inspect)(job,u,root,record,req)
        need(result==record["result"] and release(j)==files and p.sha(done)==p.sha(twin)==stamp
             and (p.sha(cp) if cp.exists() else None)==archive,"score or release changed")
        return result

    # The CLI's own pin remains that of the original pack module. The new
    # driver and codec are pinned independently by release().
    command = bind(p.main,pack=pack,inspect=inspect,restore=restore)
    return NS(index=p.index,layout=p.layout,inspect=inspect,pack=pack,restore=restore,
              verify_folder=verify_folder,main=command,p=p,order=o)


def bridge(j):
    """Archived compatibility routes, lazily loading NumPy only in the reader."""
    files = release(j,archived=True)
    w = load(j,Path(os.environ["ARCHIVED176"]),ARCHIVED)
    need(w.PACK==PACK,"archived release")
    def setup(job,mode):
        need(job==j and release(j,archived=True)==files,"changed archive deployment")
        c = w.setup(j,mode)
        need(c.entry not in files and c.pack_path==Path(os.environ["PACK176"]),"entry alias")
        c.files.update({str(path):h for path,h in files.items()})
        w.verify_release(c)
        return c

    def lazy(job,path,h):
        need(job==j and path==Path(os.environ["PACK176"]) and h==PACK,"reader request")
        return reader(j)

    a = NS(**vars(w))
    a.setup = setup
    a.verifier = bind(w.verifier,load=lazy)
    a.proxy = bind(w.proxy,verifier=a.verifier)
    a.adapt_reader = bind(w.adapt_reader,proxy=a.proxy)
    a.adapt_unified = bind(w.adapt_unified,verifier=a.verifier)
    a.adapt_expand = bind(w.adapt_expand,proxy=a.proxy)
    # Both CPU dispatch commands must re-enter this script; other commands,
    # including readout and model checks, stay with their original programs.
    a.adapt_dispatch = bind(w.adapt_dispatch,HERE=HERE)
    a.invoke = bind(w.invoke,adapt_reader=a.adapt_reader,adapt_unified=a.adapt_unified,
                    adapt_dispatch=a.adapt_dispatch,adapt_expand=a.adapt_expand)
    a.main = bind(w.main,HERE=HERE,setup=a.setup,invoke=a.invoke)
    return a


def dispatch179(j):
    """Extend only the archived-loader binding inside the pinned R179 install."""
    files = release(j,archived=True)
    need(os.environ["DISPATCH179_SHA"]==DISPATCH,"dispatch release")
    y = load(j,Path(os.environ["DISPATCH179"]),DISPATCH)
    need(y.ARCHIVED==ARCHIVED,"R179 archive dependency")
    def route(job,path,h):
        if h!=ARCHIVED:
            return y.load(job,path,h)
        need(job==j and path==Path(os.environ["ARCHIVED176"]),"R179 archive path")
        return bridge(j)

    def install(c):
        need(c.j==j and c.a.archived,"dispatch179 requires --archived")
        bind(y.install,load=route)(c)
        need(c.archive and c.archive[1].target is c.d and
             c.archive[1].files[str(HERE)]==files[HERE],"R179 reader binding")
        extra = dict(r176_pack2=(HERE,files[HERE]),
                     r176_pointorder=(Path(os.environ["POINTORDER176"]),ORDER))
        need(not set(extra).intersection(c.code),"R179 driver alias")
        c.code.update(extra)
        c.event("archive2",{k:[str(p),h] for k,(p,h) in extra.items()})
    return NS(main=bind(y.main,install=install),install=install)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if not args or args[0] in ("-h","--help"):
        print(__doc__)
        return 0 if args else 2
    j = Path(os.environ["J"])
    files = release(j,archived=args[0] not in ("pack","verify","restore"))
    if args[0] in ("pack","verify","restore"):
        api = reader(j)
        def verified(c,manifest,h,*,published=True):
            result,q = api.inspect(c,manifest,h,published=published)
            print("SCHEMA176",q["schema"],h,"published" if published else "staging",
                  file=sys.stderr,flush=True)
            return result,q
        def staging(c,level,room):
            h,q = api.pack(c,level,room)
            print("SCHEMA176",q["schema"],h,"staging+published",file=sys.stderr,flush=True)
            return h,q
        rc = bind(api.main,inspect=verified,pack=staging)(args)
    elif args[0]=="dispatch179":
        need("--archived" in args[1:],"dispatch179 requires --archived")
        rc = dispatch179(j).main(args[1:])
    else:
        rc = bridge(j).main(args)
    for path,h in files.items():
        check(j,path,h)
    return rc


if __name__=="__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("PACK2_176 REJECT",type(error).__name__,str(error),file=sys.stderr)
        sys.exit(2)
