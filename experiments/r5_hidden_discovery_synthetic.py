"""Fixed synthetic test for hidden existence, pose-dependent readout and input protection."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rays(camera):
    u, v = np.meshgrid(np.arange(camera['width']), np.arange(camera['height']))
    cx, cy = camera['principal_px']
    f = camera['focal_px']
    return np.stack(((u - cx) / f, (v - cy) / f), axis=-1)


def shade(xy, texture, label):
    if texture == 'smooth':
        scalar = .50 + .16 * np.cos(4 * xy[..., 0]) * np.sin(6 * xy[..., 1])
    else:
        parity = np.floor(xy[..., 0] * 28) + np.floor(xy[..., 1] * 28)
        scalar = np.where(parity % 2, .82, .22)
    color = np.array([.70, .95, .55]) if label == 1 else np.array([.95, .55, .75])
    return np.rint(255 * scalar[..., None] * color).astype(np.uint8)


def render(direction, origin, front, rear, texture, intrusion=None):
    origin = np.asarray(origin, dtype=float)
    dims = direction.shape[:-1]
    z = np.full(dims, np.inf)
    labels = np.zeros(dims, dtype=np.uint8)
    rgb = np.broadcast_to(np.array([10, 15, 20], dtype=np.uint8), (*dims, 3)).copy()
    for label, surface in ((1, front), (2, rear), (3, intrusion)):
        if surface is None:
            continue
        depth = surface['z']
        location = origin + depth * direction
        inside = (np.abs(location - surface['center']) <= surface['half_extent']).all(axis=-1)
        replace = inside & (depth < z)
        z[replace] = depth
        labels[replace] = label
        rgb[replace] = shade(location[replace], texture, label)
    return rgb, z, labels


def marker_ray(point, origin, front, camera):
    xy, z = point[:2], point[2]
    origin = np.asarray(origin)
    direction = (xy - origin) / z
    image = np.asarray(camera['principal_px']) + direction * camera['focal_px']
    crosses = origin + direction * front['z']
    front_blocks = (np.abs(crosses - front['center']) <= front['half_extent']).all()
    assert not front_blocks and (image >= 0).all() and (image < [camera['width'], camera['height']]).all()
    return image


def triangulate(images, origins, camera):
    # Independent normal equations for minimum squared distances to 3D rays.
    directions = (images - np.asarray(camera['principal_px'])) / camera['focal_px']
    directions = np.c_[directions, np.ones(len(directions))]
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    metric = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    centers = np.c_[origins, np.zeros(len(origins))]
    return np.linalg.solve(metric.sum(0), np.einsum('nij,nj->i', metric, centers))


def run(case, texture, camera, criteria):
    dirs = rays(camera)
    front, rear = case['front'], case['rear']
    metrics = {}
    for name in ('input', 'small_query', 'revealing_query'):
        outputs = []
        for origin in case[name + '_origins']:
            empty = render(dirs, origin, front, None, texture)
            filled = render(dirs, origin, front, rear, texture)
            outputs.append(dict(
                origin=origin,
                changed_rgb_pixels=int((empty[0] != filled[0]).any(axis=-1).sum()),
                visible_rear_pixels=int((filled[2] == 2).sum()),
                empty_false_rear_pixels=int((empty[2] == 2).sum())))
        metrics[name] = outputs
    assert all(r['changed_rgb_pixels'] == 0 and r['visible_rear_pixels'] == 0 for r in metrics['input'])
    assert all(r['changed_rgb_pixels'] == 0 and r['visible_rear_pixels'] == 0 for r in metrics['small_query'])
    assert all(r['changed_rgb_pixels'] >= criteria['min_reveal_pixels'] and r['visible_rear_pixels'] >= criteria['min_reveal_pixels']
               and r['empty_false_rear_pixels'] == 0 for r in metrics['revealing_query'])
    # Only the first actually measured surface in each original view defines the certified free prefix.
    # The hidden rear hypothesis lies outside the certified domain, including when it is false.
    early = dict(z=front['z'] - .18, center=front['center'], half_extent=[.075, .058])
    protect = []
    for origin in case['input_origins']:
        _, parent, parent_labels = render(dirs, origin, front, None, texture)
        _, new_hidden, _ = render(dirs, origin, front, rear, texture)
        _, new_intrusion, _ = render(dirs, origin, front, None, texture, early)
        measured = parent_labels == 1
        lower = parent[measured] - criteria['free_prefix_margin_m']
        protect.append(dict(measured_input_rays=int(measured.sum()),
                            later_false_proposal_violations=int((new_hidden[measured] < lower).sum()),
                            earlier_intrusion_violations=int((new_intrusion[measured] < lower).sum())))
    assert all(x['later_false_proposal_violations'] == 0 and x['earlier_intrusion_violations'] > 0 for x in protect)

    target = np.array([*rear['center'], rear['z']])
    origins = np.array(case['revealing_query_origins'], dtype=float)
    pixels = np.stack([marker_ray(target, c, front, camera) for c in origins])
    solved = triangulate(pixels, origins, camera)
    wrong = triangulate(pixels, origins * criteria['wrong_camera_scale'], camera)
    error = float(np.linalg.norm(solved - target))
    wrong_error = float(np.linalg.norm(wrong - target))
    assert error <= criteria['max_localization_error_m']
    assert wrong_error > criteria['max_localization_error_m']
    # Ideal structure-label readout is scored only in the known revealed domain.
    # A predicted rear layer in the empty world is a false proposal until the query.
    return dict(geometry=case['name'], texture=texture, views=metrics, metric_localization=dict(
                    matched_marker_uv_px=pixels.tolist(), reconstructed_xyz_m=solved.tolist(),
                    correct_pose_error_mm=1000 * error, wrong_translation_scale_error_mm=1000 * wrong_error),
                input_guard=protect, finite_mode_results=dict(
                    before_query='absent and present both compatible; empty-world rear proposal survives guard',
                    after_small_query='abstain because the hidden region remains occluded',
                    after_revealing_query_empty='reject false rear proposal',
                    after_revealing_query_present='select present and localize hidden marker'))


def main():
    frozen, expected, destination = map(Path, (sys.argv[1], sys.argv[2], sys.argv[3]))
    digest = sha(frozen)
    assert digest == str(expected).lower(), 'Frozen camera/policy protocol hash mismatch'
    protocol = json.loads(frozen.read_text(encoding='utf-8'))
    rows = [run(c, t, protocol['camera'], protocol['criteria']) for c in protocol['cases'] for t in protocol['texture_modes']]
    results = dict(protocol_sha256=digest, runner_sha256=sha(Path(__file__)),
                   scope=protocol['scope'], marker_correspondence='oracle, not inferred from RGB',
                   tests=len(rows), rows=rows)
    with destination.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write('\n')
    for row in rows:
        v=row['views']['revealing_query']
        print(row['geometry'], row['texture'], [r['visible_rear_pixels'] for r in v],
              round(row['metric_localization']['wrong_translation_scale_error_mm'], 3))
    print('Verified 6 synthetic pairs, no P1 credit', sha(destination))


if __name__ == '__main__':
    main()

