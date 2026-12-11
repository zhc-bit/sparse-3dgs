"""Prepare an isolated optional-prefix build of the frozen MAtCha rasterizer."""

import argparse
import difflib
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path


OFFICIAL = 'b119fd96e484fc81eb40623c1ea92ad3dbd3c21e'
SUB = Path('2d-gaussian-splatting/submodules/diff-surfel-rasterization')
KERNEL = 'cuda_rasterizer/'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(s, old, new, expected=1):
    if s.count(old) != expected:
        raise ValueError(f'Expected {expected} pinned occurrences of {old!r}; found {s.count(old)}')
    return s.replace(old, new)


def regex(s, old, new, expected=1):
    value, count = re.subn(old, new, s)
    if count != expected:
        raise ValueError(f'Expected {expected} pinned matches for {old!r}; found {count}')
    return value


GATE = r'''
#define PREFIX_LOWER_OFFSET 7
#define PREFIX_UPPER_OFFSET 8

// A hard measurement uses < lower and <= upper.  A compact smoothstep
// is used only for training, keeping exact support outside the transition.
__device__ __forceinline__ float prefixGate(
    float z, float threshold, float half_width, bool strict_lower)
{
    if (half_width <= 0.f)
        return (strict_lower ? z < threshold : z <= threshold) ? 1.f : 0.f;
    const float p = fminf(1.f, fmaxf(0.f, .5f + (threshold-z)/(2.f*half_width)));
    return p*p*(3.f-2.f*p);
}

__device__ __forceinline__ float prefixGateDz(float z, float threshold, float half_width)
{
    if (half_width <= 0.f)
        return 0.f;
    const float p = fminf(1.f, fmaxf(0.f, .5f + (threshold-z)/(2.f*half_width)));
    return -3.f * p * (1.f-p) / half_width;
}
'''

CUDA_FIELDS = 'const float* prefix_bounds,\n\tfloat prefix_half_width'
TORCH_FIELDS = 'const torch::Tensor& prefix_bounds,\n\tconst float prefix_half_width'
CHECK = '''  const bool use_prefix = prefix_bounds.numel() != 0;
  TORCH_CHECK(std::isfinite(prefix_half_width) && prefix_half_width >= 0.f, "invalid prefix transition");
  if (use_prefix) {
    TORCH_CHECK(prefix_bounds.device() == means3D.device() && prefix_bounds.scalar_type() == at::kFloat &&
      prefix_bounds.is_contiguous() && prefix_bounds.dim() == 3 &&
      prefix_bounds.size(0) == 2 && prefix_bounds.size(1) == H && prefix_bounds.size(2) == W,
      "prefix bounds must be contiguous CUDA float32 [2, H, W] on the Gaussian device");
  }
  const float* prefix_ptr = use_prefix ? prefix_bounds.data_ptr<float>() : nullptr;
'''


def patch_files(base):
    def read(name):
        return (base/name).read_text(encoding='utf-8')

    changes = {}
    f = KERNEL+'auxiliary.h'
    changes[f] = replace(read(f),'#define DISTORTION_OFFSET 6','#define DISTORTION_OFFSET 6\n'+GATE)

    f = KERNEL+'forward.cu'
    s = regex(read(f),r'(\tfloat\* (?:__restrict__ )?out_others)\)',r'\1,\n\t'+CUDA_FIELDS+')',2)
    s = replace(s,'\tfloat C[CHANNELS] = { 0 };', '''\tfloat C[CHANNELS] = { 0 };
    const bool trace_prefix = inside && prefix_bounds && prefix_bounds[pix_id] > 0.f;
    const float lower = trace_prefix ? prefix_bounds[pix_id] : 0.f;
    const float upper = trace_prefix ? prefix_bounds[pix_id + H*W] : 0.f;
    const float event_half_width = fminf(prefix_half_width, .5f*(upper-lower));
    float cumulative_lower = 0.f, cumulative_upper = 0.f;''')
    s = replace(s,'\t\t\tfloat w = alpha * T;', '''\t\t\tfloat w = alpha * T;
            if (trace_prefix) {
                cumulative_lower += w * prefixGate(depth, lower, event_half_width, true);
                cumulative_upper += w * prefixGate(depth, upper, event_half_width, false);
            }''')
    s = replace(s,'\t\tout_others[pix_id + DISTORTION_OFFSET * H * W] = distortion;',
       '''\t\tout_others[pix_id + DISTORTION_OFFSET * H * W] = distortion;
        if (prefix_bounds) {
            out_others[pix_id + PREFIX_LOWER_OFFSET * H * W] = cumulative_lower;
            out_others[pix_id + PREFIX_UPPER_OFFSET * H * W] = cumulative_upper;
        }''')
    changes[f] = regex(s,r'(\t\tout_others)(\s*\);)',r'\1, prefix_bounds, prefix_half_width\2')
    f = KERNEL+'forward.h'
    changes[f] = replace(read(f),'float* out_others);','float* out_others,\n\t\t'+CUDA_FIELDS+');')

    f = KERNEL+'backward.cu'
    s = regex(read(f),r'(\tfloat\* (?:__restrict__ )?dL_dcolors)\)',r'\1,\n\t'+CUDA_FIELDS+')',2)
    s = replace(s,'\tfloat accum_rec[C] = { 0 };', '''\tfloat accum_rec[C] = { 0 };
    const bool trace_prefix = inside && prefix_bounds && prefix_bounds[pix_id] > 0.f;
    const float lower = trace_prefix ? prefix_bounds[pix_id] : 0.f;
    const float upper = trace_prefix ? prefix_bounds[pix_id + H*W] : 0.f;
    const float event_half_width = fminf(prefix_half_width, .5f*(upper-lower));
    const float dLower = trace_prefix ? dL_depths[pix_id + PREFIX_LOWER_OFFSET*H*W] : 0.f;
    const float dUpper = trace_prefix ? dL_depths[pix_id + PREFIX_UPPER_OFFSET*H*W] : 0.f;
    float suffix_lower = 0.f, suffix_upper = 0.f;''')
    s = replace(s,'\t\t\tdL_dalpha *= T;', '''            if (trace_prefix && (dLower != 0.f || dUpper != 0.f)) {
                const float lo_gate = prefixGate(c_d, lower, event_half_width, true);
                const float hi_gate = prefixGate(c_d, upper, event_half_width, false);
                // The suffix weights start with transmittance 1 immediately after this sample.
                // The existing multiplication by T below applies the actual prefix.
                if (opa * G < 0.99f)
                    dL_dalpha += dLower * (lo_gate - suffix_lower) + dUpper * (hi_gate - suffix_upper);
                dL_dz += w * (dLower * prefixGateDz(c_d, lower, event_half_width)
                             + dUpper * prefixGateDz(c_d, upper, event_half_width));
                suffix_lower = alpha * lo_gate + (1.f-alpha) * suffix_lower;
                suffix_upper = alpha * hi_gate + (1.f-alpha) * suffix_upper;
            }

\t\t\tdL_dalpha *= T;''')
    changes[f] = regex(s,r'(\t\tdL_dcolors)(\s*\);)',r'\1, prefix_bounds, prefix_half_width\2')
    f = KERNEL+'backward.h'
    changes[f] = replace(read(f),'float* dL_dcolors);','float* dL_dcolors,\n\t\t'+CUDA_FIELDS+');')

    f = KERNEL+'rasterizer.h'
    s = replace(read(f),'int* radii = nullptr,\n\t\t\tbool debug = false);','int* radii,\n\t\t\t'
                    +CUDA_FIELDS+',\n\t\t\tbool debug);')
    changes[f] = replace(s,'float* dL_drot,\n\t\t\tbool debug);','float* dL_drot,\n\t\t\t'+CUDA_FIELDS+',\n\t\t\tbool debug);')
    f = KERNEL+'rasterizer_impl.cu'
    s = regex(read(f),r'(\tbool debug\))', '\t'+CUDA_FIELDS+',\n'+r'\1',2)
    s = replace(s,'out_others), debug)','out_others, prefix_bounds, prefix_half_width), debug)')
    changes[f] = replace(s,'dL_dcolor), debug)','dL_dcolor, prefix_bounds, prefix_half_width), debug)')

    f = 'rasterize_points.h'
    changes[f] = replace(read(f),'\tconst bool debug);','\t'+TORCH_FIELDS+',\n\tconst bool debug);',2)
    f = 'rasterize_points.cu'
    s = replace(read(f),'#include <torch/extension.h>','#include <torch/extension.h>\n#include <cmath>')
    s = replace(s,'\tconst bool debug)','\t'+TORCH_FIELDS+',\n\tconst bool debug)',2)
    s = replace(s,'  const int W = image_width;','  const int W = image_width;\n'+CHECK)
    s = replace(s,'  const int W = dL_dout_color.size(2);','  const int W = dL_dout_color.size(2);\n'+CHECK)
    s = replace(s,'torch::full({3+3+1, H, W}', 'torch::full({use_prefix ? 9 : 7, H, W}')
    # Calls end in either "radii, debug" or a dedicated "debug" argument.
    changes[f] = regex(s,r'(radii\.contiguous\(\)\.data<int>\(\),\s*)(debug\);)',r'\1prefix_ptr, prefix_half_width, \2')
    changes[f] = regex(changes[f],r'(dL_drotations\.contiguous\(\)\.data<float>\(\),\s*)(debug\);)',r'\1prefix_ptr, prefix_half_width, \2')

    f = 'diff_surfel_rasterization/__init__.py'
    s = replace(read(f),'from typing import NamedTuple','from typing import NamedTuple, Optional')
    s = replace(s,'        # Restructure arguments the way that the C++ lib expects them',
         '''        prefix = raster_settings.prefix_bounds
        if prefix is None:
            prefix = means3D.new_empty((0,))
        elif prefix.requires_grad:
            raise ValueError('Prefix bounds are frozen measurements, not parameters')
        # Restructure arguments the way that the C++ lib expects them''')
    s = replace(s,'            raster_settings.prefiltered,\n            raster_settings.debug',
                 '            raster_settings.prefiltered,\n            prefix,\n            raster_settings.prefix_half_width,\n            raster_settings.debug')
    s = replace(s,'geomBuffer, binningBuffer, imgBuffer)\n        return color','geomBuffer, binningBuffer, imgBuffer, prefix)\n        return color')
    s = replace(s,'binningBuffer, imgBuffer = ctx.saved_tensors','binningBuffer, imgBuffer, prefix = ctx.saved_tensors')
    s = replace(s,'                imgBuffer,\n                raster_settings.debug)',
                 '                imgBuffer,\n                prefix,\n                raster_settings.prefix_half_width,\n                raster_settings.debug)')
    changes[f] = replace(s,'    debug : bool\n','    debug : bool\n    prefix_bounds: Optional[torch.Tensor] = None\n    prefix_half_width: float = 0.0\n')
    return changes


def build(official, out):
    official = official.resolve(strict=True)
    root = (official/SUB).resolve(strict=True)
    revision = subprocess.check_output(['git','-C',str(official),'rev-parse','HEAD'],text=True).strip()
    if revision != OFFICIAL or out.exists():
        raise ValueError('Use the pinned official checkout and a new isolated output tree')
    changes = patch_files(root)
    out.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(root,out,ignore=shutil.ignore_patterns('.git','build','*.egg-info','__pycache__','*.so','*.pyd'))
    record = dict(official_git_sha=revision,builder_sha256=digest(Path(__file__)), files={})
    diff = []
    for name, data in sorted(changes.items()):
        target = out/name
        source = (root/name).read_text(encoding='utf-8')
        diff += list(difflib.unified_diff(source.splitlines(True),data.splitlines(True),f'a/{name}',f'b/{name}'))
        target.write_bytes(data.encode('utf-8'))
        record['files'][name] = dict(sha256_upstream=digest(root/name),sha256_edited=digest(target))
    (out/'prefix.patch').write_text(''.join(diff),encoding='utf-8')
    (out/'prefix-build.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    build(a.official,a.out.resolve())

