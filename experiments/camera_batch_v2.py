"""Resume the same MAtCha comparison with certified per-scene chart cameras and a new budget receipt."""
import argparse
import os
from pathlib import Path
import sys
from time import time_ns

from e1.io import read_json, sha, write_json
from . import camera_geometry_v2, matcha_batch as batch, stability


class CameraScene(batch.SceneRun):
    def certificate(self):
        proof=self.scene/"camera_replay_v2/verified.json"
        if not proof.exists():
            attempt=proof.parent/"attempt1.json"
            if not attempt.exists() or not read_json(attempt).get("passed"):
                attempt=proof.parent/f"capture-{time_ns()}.json"
                self.invoke("capture_chart_cameras","chart_camera_replay",
                            ["--repo",self.a.repo,"--input",self.inp,"--scene",self.native,"--out",attempt])
            camera_geometry_v2.load_camera_proof(attempt,self.native,self.inp)
            os.link(attempt,proof)
        camera_geometry_v2.load_camera_proof(proof,self.native,self.inp)
        return proof

    def invoke(self,label,module,args,features=False):
        if module=="matcha_charts":
            module="camera_tools_v2"
        elif module=="matcha_full":
            module="camera_full_v2"
        super().invoke(label,module,args,features)

    def run(self,stage):
        if stage in ("capture","charts","budget","shared","score"):
            self.certificate()
        if stage!="capture":
            super().run(stage)


def freeze(a):
    base=a.root/"runs/round2_matcha_camera_v2"
    code=Path(__file__).resolve().parent
    sources=[*code.glob("matcha_*.py"),*code.glob("camera_*v2.py"),code/"chart_camera_replay.py",code/"score_existing.py"]
    frozen={p.name:sha(p) for p in sorted(sources)}
    old=a.root/"runs/round2_matcha/protocol.json"
    spec=dict(method="native-chart-pose-replay-v2",code=frozen,original_protocol_sha256=sha(old),
              scans=list(batch.INDEPENDENT),development=list(batch.DEV),calibration_scan=a.dev_scan,
              groups=list(batch.GROUPS),maximum_initial_count=100000,metric_depth_tolerance_um=2.)
    with batch.shared_record(base,"protocol"):
        target=base/"protocol.json"
        if target.exists() and read_json(target)!=spec:
            raise ValueError("The v2 protocol changed. Use a separate run directory.")
        if not target.exists():
            write_json(target,spec)
    return base,sha(target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stages",nargs="+",choices=("capture","charts","budget","shared","score"),required=True)
    p.add_argument("--scans",nargs="+",type=int,choices=batch.DEV+batch.INDEPENDENT,required=True)
    p.add_argument("--dev-scan",type=int,choices=batch.DEV,default=24)
    for name in ("root","repo","allowed-root","matcha-python","features-python"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--evaluator",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    a.root=a.root.resolve(strict=True)
    a.allowed_root=a.allowed_root.resolve(strict=True)
    if a.allowed_root not in a.root.parents or a.allowed_root not in a.repo.resolve(strict=True).parents:
        p.error("Run and official code must be below the permitted server root")
    base,protocol=freeze(a)
    failed=[]
    for scan in sorted(dict.fromkeys(a.scans),key=lambda s:s!=a.dev_scan):
        r=CameraScene(a,scan,base,protocol)
        stage=None
        try:
            with stability.writer(r.scene/"batch-lock"):
                for stage in a.stages:
                    r.run(stage)
                batch.event(r.events,scan=scan,stages=a.stages,status="v2_requested_stages_complete")
        except Exception as exc:
            batch.event(r.events,scan=scan,stage=stage,status="v2_batch_failed",error=str(exc))
            failed.append(scan)
        finally:
            batch.summarize(a,base,protocol)
    if failed:
        sys.exit("Failed scans: "+str(failed))


if __name__=="__main__":
    main()
