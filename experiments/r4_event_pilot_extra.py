"""Additional controlled R4-B checks, independent of the original five cases."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from . import r4_event_pilot as original


def face_components(triangles):
    pending = set(range(len(triangles)))
    vertices = [set(map(tuple, triangle)) for triangle in triangles]
    components = []
    while pending:
        queue = [min(pending)]
        pending.remove(queue[0])
        group = []
        while queue:
            face = queue.pop()
            group.append(face)
            edges = [j for j in pending if len(vertices[face] & vertices[j]) >= 2]
            pending.difference_update(edges)
            queue.extend(edges)
        components.append(sorted(group))
    return components


def disconnected_layer():
    left = original.sheet((-.25, -.05), (-.18, .18), 1.2)
    right = original.sheet((.05, .25), (-.18, .18), 1.2)
    rear = original.sheet((-.40, .40), (-.32, .32), 1.45)
    mesh = np.concatenate((left, right, rear))
    bridge = original.sheet((-.05, .05), (-.18, .18), 1.2)
    bridged = np.concatenate((mesh, bridge))
    rows = []
    for cam in original.VIRTUAL_CAMERAS:
        points = np.array([[-.055, 0., 1.2], [.055, 0., 1.2], [0., 0., 1.45]])
        uvs = np.asarray([original.project(p, cam) for p in points])
        if not ((uvs >= 0) & (uvs < original.IMAGE_SIZE)).all():
            raise ValueError('A disconnected-layer test readout leaves the crop')
        zl, zr, zgap = [original.first_hit(mesh, pixel, cam) for pixel in uvs]
        gap_if_joined = original.first_hit(bridged, uvs[2], cam)
        same_band = abs(zl - zr) <= 2. * original.ANCHOR_HALF_INTERVAL_M
        gap_verified = (zgap - max(zl, zr) > original.MIN_DEPTH_GAP_M and
                        abs(gap_if_joined - zgap) > original.MIN_DEPTH_GAP_M)
        if not same_band or not gap_verified:
            raise ValueError('Known same-depth islands or measured gap were misread')
        rows.append(dict(camera_x_m=cam, left_depth_m=zl, right_depth_m=zr, gap_depth_m=zgap,
                         gap_if_bridged_m=gap_if_joined, compatible_layer_band=same_band, retain_gap=gap_verified))
    connectivity = face_components(mesh)
    if connectivity != [[0, 1], [2, 3], [4, 5]]:
        raise ValueError('Synthetic layer study does not have disconnected foreground supports and a separate rear layer')
    return dict(name='same_layer_disconnected_without_a_bridge', topology_components=connectivity,
                views=rows, conclusion='Two supports agree on depth while a real gap exposes a different layer.')


def texture_only():
    front = original.sheet((-.50, .50), (-.40, .40), 1.2)
    pixels = [(x, y) for x in range(81, 177, 12) for y in range(81, 177, 12)]
    stats = []
    for cam in original.VIRTUAL_CAMERAS:
        depth_reference = np.asarray([original.first_hit(front, uv, cam) for uv in pixels])
        depth_changed_texture = np.asarray([original.first_hit(front.copy(), uv, cam) for uv in pixels])
        xy = (np.asarray(pixels) - original.CENTER_PX) * depth_reference[:, None] / original.FOCAL_PX
        xy[:, 0] += cam
        phase = xy @ np.array([29., 47.])
        before = .5 + .32 * np.sin(phase)
        after = np.clip(.35 + .53 * np.cos(phase + 1.17), 0, 1)
        max_change = float(np.max(abs(depth_changed_texture - depth_reference)))
        photo_change = float(np.mean(abs(before - after)))
        action = max_change > original.MIN_DEPTH_GAP_M
        if action or photo_change < .15:
            raise ValueError('Texture nuisance fixture failed or changed geometry')
        stats.append(dict(camera_x_m=cam, ray_samples=len(pixels), intensity_mae=photo_change,
                          max_depth_change_mm=1000. * max_change, request_geometry_edit=action))
    return dict(name='texture_only_nuisance', views=stats,
                limitation='Exact correspondence and first-hit readout; no photometric robustness claim.')


MARKER_SIZE = 19
NOISE_STD = .035
MIN_CORRELATION = .60


def marker():
    i, j = np.indices((MARKER_SIZE, MARKER_SIZE)) - MARKER_SIZE // 2
    sharp = (np.sin(.9*i + .3*j) + .8*np.cos(.73*j) + .4*np.sin(.6*i - .4*j)) / 2.2
    return .32 * sharp * np.exp(-(i*i + j*j) / 42.)


def render_marker(position, rng):
    from scipy.ndimage import map_coordinates

    y, x = np.indices((original.IMAGE_SIZE, original.IMAGE_SIZE), dtype=float)
    image = .47 + .018*np.sin(.067*x - .092*y) + rng.normal(0., NOISE_STD, y.shape)
    if position is not None:
        radius = MARKER_SIZE // 2
        conditions = np.stack((y - position[1] + radius, x - position[0] + radius))
        image += .82 * map_coordinates(marker(), conditions, order=1, mode='constant')
    return np.clip(image, 0., 1.)


def estimate_marker(image):
    template = marker()
    template -= template.mean()
    window = np.ones_like(template)
    local_sum = fftconvolve(image, window, mode='valid')
    local_squares = fftconvolve(image**2, window, mode='valid')
    denom = np.sqrt(np.maximum(local_squares - local_sum**2 / template.size, 1.e-12) * np.sum(template**2))
    similarity = fftconvolve(image, template[::-1, ::-1], mode='valid') / denom
    y, x = np.unravel_index(np.argmax(similarity), similarity.shape)
    peak = float(similarity[y, x])
    if peak < MIN_CORRELATION:
        return None, peak

    def parabola(line, n):
        if n == 0 or n >= len(line) - 1:
            return 0.
        curvature = line[n-1] + line[n+1] - 2. * line[n]
        if curvature >= -1.e-8:
            return 0.
        return float(np.clip(.5 * (line[n-1] - line[n+1]) / curvature, -.5, .5))

    dx, dy = parabola(similarity[y], x), parabola(similarity[:, x], y)
    radius = MARKER_SIZE // 2
    return np.asarray([x + radius + dx, y + radius + dy]), peak


def noisy_correspondence():
    broad = (-.30, .30), (-.24, .24)
    flat = original.sheet(*broad, 1.2)
    curved = original.sheet(*broad, lambda x,y: 1.2 - .12*np.maximum(0., 1.-(x/.16)**2)*np.maximum(0., 1.-(y/.12)**2), n=13)
    front = original.sheet((-.28,.28),(-.16,.16),.92)
    rows = []
    rng = np.random.default_rng(4122026)
    for truth, hidden in ((0, False), (1, False), (0, True), (1, True)):
        alternatives = [(flat,np.array([0.,0.,1.2])),(curved,np.array([0.,0.,1.08]))]
        if hidden:
            alternatives = [(np.concatenate((front, surface)), xyz) for surface, xyz in alternatives]
        votes = [0, 0]
        frames = []
        for cam in original.VIRTUAL_CAMERAS:
            predictions = [original.event_readout(mesh, xyz, cam) for mesh, xyz in alternatives]
            uvs = np.array([p['event_uv_px'] for p in predictions])
            true_uv = uvs[truth] if predictions[truth]['visible'] else None
            estimated, confidence = estimate_marker(render_marker(true_uv, rng))
            both_visible = all(p['visible'] for p in predictions)
            gap = float(np.linalg.norm(uvs[0] - uvs[1]))
            error = None if estimated is None or true_uv is None else float(np.linalg.norm(estimated - true_uv))
            matches = []
            if estimated is not None and both_visible and gap >= original.MIN_PROJECTION_GAP_PX:
                matches = np.flatnonzero(np.linalg.norm(uvs - estimated, axis=1) <= original.READOUT_TOLERANCE_PX).tolist()
            if len(matches) == 1:
                votes[matches[0]] += 1
            frames.append(dict(camera_x_m=cam, marker_visible=true_uv is not None, both_candidates_visible=both_visible,
                               correlation=confidence, center_error_px=error, tracks=matches, predicted_gap_px=gap))
        accepted = [i for i in range(2) if votes[i] >= original.REQUIRED_VIEWS and votes[1-i] == 0]
        decision = accepted[0] if len(accepted) == 1 else None
        if decision != (None if hidden else truth):
            raise ValueError(f'Noisy marker produced the wrong controlled decision for truth={truth} hidden={hidden}')
        rows.append(dict(hidden=hidden, truth=truth, decision=decision, votes=votes, views=frames))
    return dict(name='estimated_marker_correspondence_under_image_noise', cases=rows,
                noise_std=NOISE_STD, min_correlation=MIN_CORRELATION,
                scope='A deliberately distinctive known reference template with estimated 2D centres. Synthetic front occlusion.' )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    results = [disconnected_layer(), texture_only(), noisy_correspondence()]
    payload = dict(synthetic_only=True, g1_status='not_evaluated', original_five_cases_unchanged=True,
                   evidence=[hashlib.sha256(x.read_bytes()).hexdigest()
                             for x in (Path(__file__), Path(original.__file__))], results=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    for x in results:
        print(x['name'], 'passed', flush=True)
    y = results[-1]['cases']
    errors = [v['center_error_px'] for c in y for v in c['views'] if v['center_error_px'] is not None]
    print('Estimated patch centres', len(errors), 'max localisation error px', round(max(errors), 4),
          'decisions', [c['decision'] for c in y], flush=True)


if __name__ == '__main__':
    main()
