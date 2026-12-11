"""Run the unchanged C4-v2 local exporter on a verified C5/C6 parent mesh."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from . import dtu
from . import gaussian_front_probe as official_render
from . import r4_c4_connected_patch as exporter
from . import r4_c4_local_mesh as local
from . import real_anchor_surface as surface
from .r4_evidence_intervals import SERVER_ROOT, inside


REPLACED = ('median_m', 'alpha')
RASTER_CONTRACT = ('mapped_valid', 'raster_rays', 'raster_xy', 'raster_factor',
                   'raster_offset_m', 'native_render_wh')
FRAME = ('position', 'rotation', 'fx', 'fy', 'width', 'height')


def staging_context(r3, evidence, scan, allowed):
    _, old_mesh, views, _, old_inputs, ec_digest = local.load_frozen(r3, evidence, scan, allowed)
    source = inside(r3 / 'inputs' / f'scan{scan}', allowed)
    note = surface.read(inside(source / 'inputs.json', allowed))
    e_index_path = inside(evidence / 'evidence_intervals.json', allowed)
    idx = surface.read(e_index_path)
    entry = idx['scans'][str(scan)]
    e_receipt = surface.verified(inside(evidence / entry['file'], allowed), ec_digest)
    return SimpleNamespace(source=source, note=note, index=idx, e_receipt=e_receipt, views=views,
                           old_mesh=old_mesh, old_inputs=old_inputs, ec_digest=ec_digest,
                           allowed=allowed, scan=scan, source_evidence_index_sha256=surface.sha(e_index_path))


def checked_sha(path, allowed, expected):
    resolved = inside(path, allowed)
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError(f'Provide a lowercase SHA-256 for {resolved.name}')
    return surface.verified(resolved, expected)


def camera_sources(ctx, r3, model, repo, iteration, mesh, mesh_sha, cloud_sha):
    if (subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() != official_render.PIN
            or subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()):
        raise ValueError('Require the same pinned official MAtCha checkout as the R3 camera replay')
    if iteration < 1:
        raise ValueError('Expected an explicit positive saved iteration')
    allowed = ctx.allowed
    cloud = checked_sha(model / f'point_cloud/iteration_{iteration}/point_cloud.ply', allowed, cloud_sha)
    mesh = checked_sha(mesh, allowed, mesh_sha)
    cfg_path = inside(model / 'cfg_args', allowed)
    cfg = official_render.model_config(cfg_path)
    if cfg.images != 'images':
        raise ValueError('Expected the original native image directory in the variant config')
    trained_path = inside(model / 'cameras.json', allowed)
    trained = surface.read(trained_path)
    if sorted(int(Path(c['img_name']).stem) for c in trained) != list(surface.VIEWS):
        raise ValueError('Variant camera list differs from the three frozen training cameras')
    source = r3 / 'e2' / f'scan{ctx.scan}'
    monitor = ctx.note['identity']
    note = checked_sha(source / 'input/input.json', allowed, monitor['input_sha256'])
    data = surface.read(note)
    if tuple(data['inputs'][key] for key in ('cameras.npz', *(f'image/{v:06d}.png' for v in surface.VIEWS))) != dtu.HASHES[ctx.scan]:
        raise ValueError('DTU scan and input frame IDs do not match the sealed camera protocol')
    rows = {int(item['view']): item for item in data['views']}
    if sorted(rows) != list(surface.VIEWS):
        raise ValueError('Input manifest contains additional or missing cameras')
    bundle = checked_sha(source / 'input/cameras.npz', allowed, data['outputs']['cameras.npz'])
    native = inside(source / 'native', allowed)
    sfm_path = inside(native / 'round2-sfm.json', allowed)
    sfm = surface.read(sfm_path)
    if sfm['fingerprint']['official'] != official_render.PIN:
        raise ValueError('Native SfM camera receipt uses a different upstream implementation')
    bins = tuple(checked_sha(native / p, allowed, sfm['artifacts'][p])
                 for p in ('sparse/0/images.bin', 'sparse/0/cameras.bin'))
    spec = dict(scan=ctx.scan, iteration=iteration, cloud_path=str(cloud), cloud_sha256=cloud_sha,
                global_mesh_path=str(mesh), global_mesh_sha256=mesh_sha,
                current_cfg_sha256=surface.sha(cfg_path), current_training_cameras_sha256=surface.sha(trained_path),
                r3_inputs_sha256=ctx.old_inputs, r3_global_mesh_sha256=ctx.old_mesh,
                frozen_r3_training_cameras_sha256=monitor['cameras_sha256'],
                r3_view_sha256={k: v['sha256'] for k, v in ctx.note['views'].items()},
                r3_rectified_images_sha256={k: v for k, v in sfm['artifacts'].items() if k.startswith('images/')},
                frozen_rgb_and_camera_receipt_sha256=surface.sha(note),
                r3_sfm_receipt_sha256=surface.sha(sfm_path),
                frozen_colmap_extrinsics_sha256=surface.sha(bins[0]), frozen_colmap_intrinsics_sha256=surface.sha(bins[1]),
                real_evidence_receipt_sha256=ctx.ec_digest, real_evidence_index_sha256=ctx.source_evidence_index_sha256,
                renderer_revision=official_render.PIN, adapter_sha256=surface.sha(Path(__file__)),
                replaced_observations=list(REPLACED), unused_archived_observation='expected_m remains historical and is unused by C4-v2',
                crop_rule='Calibrated R3 central 256 grid using exact archived integer raster pixels and rays')
    return SimpleNamespace(spec=spec, cloud=cloud, mesh=mesh, cfg=cfg, rows=rows, trained=trained,
                           bundle=bundle, native=native, bins=bins, sfm=sfm)


def fresh_maps(ctx, source, repo):
    import cv2
    import torch
    from .r3_surface_inputs import remap
    from .training_frame_probe import calibrated_target

    sys.path.insert(0, str(repo / '2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel, render
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
    from scene.dataset_readers import readColmapCameras
    from utils.camera_utils import camera_to_JSON, loadCam

    ext = read_extrinsics_binary(str(source.bins[0]))
    intr = read_intrinsics_binary(str(source.bins[1]))
    if not torch.cuda.is_available():
        raise RuntimeError('Pinned MAtCha rendering requires CUDA')
    with torch.no_grad(), np.load(source.bundle, allow_pickle=False) as cams:
        cloud = GaussianModel(source.cfg.sh_degree)
        cloud.load_ply(str(source.cloud))
        bg = torch.full((3,), float(source.cfg.white_background), dtype=torch.float32, device='cuda')
        pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, depth_ratio=1., debug=False)
        for idx, cid in enumerate(surface.VIEWS):
            row = source.rows[cid]
            if row['crop'] != [200, 0, 1200]:
                raise ValueError('Unexpected calibrated raw crop')
            selected = {j: item for j, item in ext.items() if int(Path(item.name).stem) == cid}
            item, = selected.values()
            rel = Path('images') / Path(item.name).name
            checked_sha(source.native / rel, ctx.allowed, source.sfm['artifacts'][rel.as_posix()])
            info, = readColmapCameras(selected, intr, str(source.native / source.cfg.images))
            recorded, = [c for c in source.trained if int(Path(c['img_name']).stem) == cid]
            camera = camera_to_JSON(recorded['id'], info)
            for name in FRAME:
                np.testing.assert_allclose(camera[name], recorded[name], atol=1.e-6, rtol=1.e-7)
            loaded = loadCam(source.cfg, recorded['id'], info, 1.)
            result = render(loaded, cloud, pipe, bg)
            values = {name: result[key][0].detach().cpu().numpy()
                      for name, key in (('median_m', 'surf_depth'), ('alpha', 'rend_alpha'))}
            matrix = cams[f'world_mat_{idx}'].astype(np.float32) @ cams[f'scale_mat_{idx}'].astype(np.float32)
            K = cv2.decomposeProjectionMatrix(matrix[:3, :4])[0]
            K /= K[2, 2]
            rectified, wh = calibrated_target(K, 1200, 1200)
            if wh != (camera['width'], camera['height']):
                raise ValueError('Official native raster geometry changed')
            pose = np.asarray(row['world_to_camera_m'])
            np.testing.assert_array_equal(pose, ctx.views[cid]['w2c'])
            np.testing.assert_allclose(row['K_depth'], ctx.views[cid]['K'], atol=1.e-4, rtol=0)
            grid = remap((loaded.image_width, loaded.image_height), wh, K, rectified, camera,
                         [float(loaded.focal_x), float(loaded.focal_y)], pose, values)
            print(f'VARIANT renderer scan{ctx.scan} view{cid} raster={wh}', flush=True)
            yield cid, grid


def update_observations(original, fresh):
    for key in RASTER_CONTRACT:
        np.testing.assert_equal(original[key], fresh[key], err_msg=f'Frozen raster map changed: {key}')
    result = dict(original)
    for key in REPLACED:
        plane = fresh[key]
        if plane.shape != original[key].shape or plane.dtype != original[key].dtype:
            raise ValueError(f'Unexpected plane layout: {key}')
        result[key] = plane
    return result


def derive(ctx, stage, mesh, spec, render_maps):
    """Create an isolated read-only-source overlay consumed by the unmodified C4-v2 API."""
    raw = stage / 'derived-r3'
    ev = stage / 'derived-evidence'
    dst = raw / 'inputs' / f'scan{ctx.scan}'
    edst = ev / f'scan{ctx.scan}'
    note_path = dst / 'inputs.json'
    e_receipt = edst / 'evidence.json'
    done_path = stage / 'variant-inputs.json'
    if done_path.exists():
        done = surface.read(inside(done_path, ctx.allowed))
        if done['identity'] != spec:
            raise ValueError('Variant overlay exists for a different renderer or mesh')
        surface.verified(inside(note_path, ctx.allowed), done['derived_input_manifest_sha256'])
        surface.verified(inside(ev / 'evidence_intervals.json', ctx.allowed), done['derived_evidence_index_sha256'])
        local.load_frozen(raw, ev, ctx.scan, ctx.allowed)
        return raw, ev
    dst.mkdir(parents=True, exist_ok=True)
    edst.mkdir(parents=True, exist_ok=True)
    new_entries = {}
    for cid, fresh in render_maps():
        key = str(cid)
        prior = ctx.note['views'][key]
        f = checked_sha(surface.source_path(ctx.source, prior['file']), ctx.allowed, prior['sha256'])
        with np.load(f, allow_pickle=False) as z:
            arrays = {name: z[name] for name in z.files}
        material = update_observations(arrays, fresh)
        derived = dst / f'view{cid}.npz'
        surface.npz_atomic(derived, **material)
        new_entries[key] = dict(prior, file=derived.name, sha256=surface.sha(derived), source_sha256=prior['sha256'],
                                replaced_planes=list(REPLACED))
    if sorted(map(int, new_entries)) != list(surface.VIEWS):
        raise ValueError('The new renderer did not deliver all three frozen cameras')
    identity = dict(ctx.note['identity'], variant_renderer=spec)
    note = dict(ctx.note, identity=identity, mesh=str(mesh), mesh_sha256=spec['global_mesh_sha256'], views=new_entries,
                evidence='Original calibrated E_R unchanged. Median depth and opacity re-rendered from the explicit current Gaussian model.')
    surface.put(note_path, note)
    saved = surface.read(ctx.e_receipt)
    for item in saved['views'].values():
        old = checked_sha(ctx.e_receipt.parent / item['file'], ctx.allowed, item['sha256'])
        new = edst / old.name
        if old.name != item['file']:
            raise ValueError('Unexpected archived evidence path')
        part = new.with_suffix('.partial')
        part.unlink(missing_ok=True)
        shutil.copyfile(old, part)
        surface.verified(part, item['sha256'])
        part.replace(new)
    evidence_identity = dict(saved['identity'], manifest_sha256=surface.sha(note_path),
                             R3_view_hashes={k: v['sha256'] for k, v in new_entries.items()},
                             source_receipt_sha256=ctx.ec_digest, source_manifest_sha256=ctx.old_inputs,
                             archive_relation='E_R view NPZs are byte-identical to the original sealed files')
    receipt = dict(saved, identity=evidence_identity)
    surface.put(e_receipt, receipt)
    summary = dict(ctx.index, scans={str(ctx.scan): dict(file=e_receipt.relative_to(ev).as_posix(),
                                                         sha256=surface.sha(e_receipt), **receipt)})
    e_index = ev / 'evidence_intervals.json'
    surface.put(e_index, summary)
    local.load_frozen(raw, ev, ctx.scan, ctx.allowed)
    surface.put(done_path, dict(identity=spec, derived_input_manifest_sha256=surface.sha(note_path),
                                derived_evidence_index_sha256=surface.sha(e_index),
                                derived_views_sha256={k: v['sha256'] for k, v in new_entries.items()}))
    return raw, ev


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('r3', 'evidence', 'model', 'official', 'mesh', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('mesh-sha256', 'cloud-sha256'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--iteration', type=int, required=True)
    p.add_argument('--scan', type=int, required=True, choices=surface.DEV)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--allowed-root', type=Path, default=SERVER_ROOT)
    args = p.parse_args()
    allowed = args.allowed_root.resolve(strict=True)
    r3, e, model, repo = (inside(x, allowed) for x in (args.r3, args.evidence, args.model, args.official))
    out = args.out.resolve()
    if (allowed not in out.parents or any(q == out or q in out.parents for q in (r3, e, model, repo))
            or args.threads < 1):
        p.error('Use a separate R4 output under the allowed root and positive threads')
    stage = (out / 'staging' / f'scan{args.scan}').resolve()
    if out not in stage.parents:
        p.error('Stage directory escapes experiment output')
    stage.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (stage / 'variant.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        ctx = staging_context(r3, e, args.scan, allowed)
        source = camera_sources(ctx, r3, model, repo, args.iteration, args.mesh, args.mesh_sha256, args.cloud_sha256)
        r3_variant, e_variant = derive(ctx, stage, source.mesh, source.spec, lambda: fresh_maps(ctx, source, repo))
        result = exporter.run(r3_variant, e_variant, out, args.scan, allowed, args.threads)
        print(f'VARIANT local export scan{args.scan}: {result["action"]}, '
              f'area_m2={result["removed_area_m2"]:.8g}, parent={result["parent_mesh_sha256"]}', flush=True)


if __name__ == '__main__':
    main()

