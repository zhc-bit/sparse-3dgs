"""Offline inventory for an allocated Linux GPU node. No installation or model execution.

python -m e1.preflight
python -m e1.preflight --expect-gpus 4 --gpu-smoke
python -m e1.preflight --checkpoint /models/256_cami2v.pt --verify-sha

CUDA_VISIBLE_DEVICES is respected for all PyTorch calls. nvidia-smi may see more
physical cards than the allocation. Optional smoke tests allocate tiny tensors
on each visible GPU sequentially. Successful kernels do not imply a full clip fits.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

SHA256 = "d2535497c3079465a139264e4f6a099d9603f5df1d8714f0220b59d55bb267a9"


def hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def version(dist):
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def run(cmd):
    if not shutil.which(cmd[0]):
        return {"available": False}
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20, errors="replace")
        return {"exit": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except OSError as exc:
        return {"error": str(exc)}
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}


def smoke(torch, i):
    from torch.nn import functional as F
    results = {}
    with torch.cuda.device(i), torch.inference_mode():
        device = torch.device("cuda", i)
        def matrix():
            a = torch.ones((64, 64), dtype=torch.float16, device=device)
            return torch.all((a @ a) == 64)
        def masked_sdpa():
            q = torch.zeros((1, 2, 32, 64), device=device, dtype=torch.float16)
            mask = torch.ones(1, 1, 32, 32, dtype=torch.bool, device=device).tril()
            out = F.scaled_dot_product_attention(q, q, torch.ones_like(q), attn_mask=mask)
            return torch.allclose(out, torch.ones_like(out), atol=0.005, rtol=0)
        def f_mha():
            import xformers.ops as xops
            q = torch.zeros((1, 32, 2, 64), device=device, dtype=torch.float16)
            out = xops.memory_efficient_attention(q, q, torch.ones_like(q))
            return torch.allclose(out, torch.ones_like(out), atol=0.005, rtol=0)
        for name, fn in (("fp16_gemm", matrix), ("masked_sdpa", masked_sdpa),
                         ("xformers_unmasked", f_mha)):
            try:
                ok = bool(fn())
                torch.cuda.synchronize(i)
                results[name] = {"passed": ok}
            except Exception as e:
                results[name] = {"passed": False, "error": str(e)[:1800]}
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expect-gpus", type=int, help="require at least this many CUDA-visible cards")
    p.add_argument("--gpu-smoke", action="store_true", help="exercise FP16 GEMM, masked SDPA, xFormers attention")
    p.add_argument("--checkpoint", type=Path, help="local official 256_cami2v.pt")
    p.add_argument("--verify-sha", action="store_true", help="stream the complete file and compare official SHA-256")
    a = p.parse_args()
    if a.expect_gpus is not None and a.expect_gpus < 1:
        p.error("--expect-gpus must be positive")
    if a.verify_sha and not a.checkpoint:
        p.error("--verify-sha requires --checkpoint")
    failures = []
    r = {"python": sys.version.split()[0], "os": platform.platform(),
         "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
         "nvidia_smi_physical": run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total,memory.free",
                                     "--format=csv,noheader"]), "nvcc": run(["nvcc","--version"]),
         "installed_versions": {x: version(x) for x in (
             "torch","torchvision","xformers","numpy","open-clip-torch","omegaconf","pytorch-lightning","diffusers","transformers","kornia","opencv-python","opencv-python-headless")},
         "extension_discovery_only": {x: importlib.util.find_spec(x) is not None for x in (
             "diff_surfel_rasterization","simple_knn","diff_gaussian_rasterization")},
         "gpus": [], "requested_failures": failures,
         "scope": "Small operator checks only. No renderer forward/backward or full model run."}
    if a.checkpoint:
        info = {"path": str(a.checkpoint), "expected_sha256": SHA256}
        try:
            if not a.checkpoint.is_file():
                raise FileNotFoundError(str(a.checkpoint))
            info["bytes"] = a.checkpoint.stat().st_size
            if a.verify_sha:
                info["sha256"] = hash_file(a.checkpoint)
                if info["sha256"] != SHA256:
                    failures.append("checkpoint digest mismatch")
        except OSError as e:
            info["error"] = str(e)
            failures.append("checkpoint inaccessible")
        r["official_256_cami2v_pt"] = info
    try:
        import torch
        r["torch_cuda_build"] = torch.version.cuda
        r["torch_compiled_arches"] = torch.cuda.get_arch_list()
        r["cuda_available"] = torch.cuda.is_available()
        for i in range(torch.cuda.device_count() if r["cuda_available"] else 0):
            pr = torch.cuda.get_device_properties(i)
            g = {"logical_index": i, "name": pr.name, "sm": [pr.major, pr.minor],
                 "is_sm70": (pr.major, pr.minor) == (7,0), "total_mib": pr.total_memory // 2**20}
            with torch.cuda.device(i):
                g["free_mib"] = torch.cuda.mem_get_info()[0] // 2**20
            r["gpus"].append(g)
            if a.gpu_smoke:
                g["operators"] = smoke(torch, i)
                if not all(v["passed"] for v in g["operators"].values()):
                    failures.append("operator check failed on logical GPU " + str(i))
    except Exception as e:
        r["cuda_probe_error"] = repr(e)
        if a.gpu_smoke or a.expect_gpus:
            failures.append("CUDA device probe incomplete")
    if a.expect_gpus and len(r["gpus"]) < a.expect_gpus:
        failures.append("fewer visible GPUs than requested")
    if a.gpu_smoke and not r["gpus"]:
        failures.append("no GPU available for smoke tests")
    print(json.dumps(r, indent=2, ensure_ascii=True))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
