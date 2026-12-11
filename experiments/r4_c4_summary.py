"""Compare sealed C4 and baseline mesh scores on identical held-out DTU rays."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


SCANS = (24, 37, 40, 106)
HELD_OUT = (23, 24, 26, 27)
CAPS = (20, 50, 100, 200)
BASELINES = ('gaussian', 'anchor_gaussian', 'area_top_k', 'hits_top_k')
PRIMARY = 'hits_top_k'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError(f'Invalid expected SHA-256: {value!r}')
    return value


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'Expected a finite number, got {value!r}')
    return value


def unroll(score, scan):
    """Rebuild fixed denominators and cap penalties from individual views."""
    inputs = score['inputs']
    if inputs['scan'] != scan or not set(HELD_OUT).issubset(inputs['views']):
        raise ValueError(f'Invalid held-out view or scene assignment for scan{scan}')
    protocol = score['protocol']
    if (protocol['shape'] != [256, 256] or tuple(protocol['caps_mm']) != CAPS
            or protocol['valid'] != 'finite positive PFM only'
            or protocol['miss'] != 'cap for every valid ray'):
        raise ValueError(f'Unsupported scorer protocol for scan{scan}')
    views = {key: row for key, row in score['views'].items() if row['role'] == 'held_out'}
    if set(views) != {str(x) for x in HELD_OUT}:
        raise ValueError(f'Different scoring view set for scan{scan}')
    scene = score['held_out']
    numerator = ('valid', 'before_hit', 'after_hit', 'before_within20', 'after_within20',
                 'paired', 'both_miss', 'lost', 'gained', 'rescued_20', 'new_severe_20',
                 'lost_previously_within20', 'gained_within20')
    for key in numerator:
        for row in (scene, *(v['metrics'] for v in views.values())):
            if type(row[key]) is not int or not 0 <= row[key] <= row['valid']:
                raise ValueError(f'Invalid ray count for scan{scan}: {key}')
        if scene[key] != sum(v['metrics'][key] for v in views.values()):
            raise ValueError(f'Scene count does not sum over views for scan{scan}: {key}')
    if (not scene['valid'] or scene['before_hit'] != scene['paired'] + scene['lost']
            or scene['after_hit'] != scene['paired'] + scene['gained']
            or scene['valid'] != sum(scene[k] for k in ('paired', 'lost', 'gained', 'both_miss'))
            or scene['before_within20'] > scene['before_hit']
            or scene['after_within20'] > scene['after_hit']):
        raise ValueError(f'Inconsistent hit matrix or correct-ray counts for scan{scan}')
    arrays = {}
    for arm in ('before', 'after'):
        arrays[arm] = {}
        for cap in CAPS:
            label = str(cap)
            total = sum(finite(v['metrics']['fixed_denominator_sums_mm'][label][arm])
                        for v in views.values())
            val = total / scene['valid']
            if not 0 <= val <= cap + 1.e-8 or not math.isclose(
                    finite(scene['fixed_denominator_mm'][label][arm]), val, abs_tol=1.e-9):
                raise ValueError(f'Scene L{cap} differs from view sums for scan{scan}')
            arrays[arm][cap] = val
    origin = {
        'scorer_sha256': digest(inputs['code_sha256']),
        'camera_sha256': digest(inputs['camera_sha256']),
        'parent_sha256': digest(inputs['meshes']['before']['sha256']),
        'protocol': protocol,
        'views': {
            k: dict(pfm_sha256=digest(v['pfm_sha256']), valid=v['metrics']['valid'],
                    parent_hits=v['metrics']['before_hit'],
                    parent_correct=v['metrics']['before_within20'],
                    parent_sums={str(c): v['metrics']['fixed_denominator_sums_mm'][str(c)]['before']
                                 for c in CAPS})
            for k, v in views.items()
        },
    }
    return origin, scene, arrays, digest(inputs['meshes']['after']['sha256'])


def area_record(removed, original):
    removed, original = finite(removed), finite(original)
    if not 0 <= removed <= original + 1.e-10 or original <= 0:
        raise ValueError('Invalid physical removal area or parent surface area')
    return dict(removed_area_m2=removed, parent_area_m2=original,
                removed_area_pct=100. * removed / original)


def official_row(data, mesh_hash, scan):
    inputs = data.get('inputs')
    if inputs:
        if inputs['scan'] != scan:
            raise ValueError(f'Official metric has wrong scene for scan{scan}')
        found = inputs['mesh']
    else:
        found = data['mesh_sha256']
    if digest(found) != mesh_hash:
        raise ValueError(f'Official metric mesh hash does not match first-hit mesh for scan{scan}')
    keys = ('accuracy_mm', 'completeness_mm', 'chamfer_mm')
    values = {k: finite(data[k]) for k in keys}
    if any(v < 0 for v in values.values()):
        raise ValueError(f'Negative DTU distance for scan{scan}')
    return values


def row_metrics(arm, scan, hit, losses, mesh, area, official):
    damage = hit['new_severe_20'] + hit['lost_previously_within20']
    val = hit['valid']
    previous = hit['before_within20']
    metrics = losses['after']
    return dict(
        scan=scan, arm=arm, mesh_sha256=mesh, valid_rays=val,
        **{f'L{cap}_mm': metrics[cap] for cap in CAPS},
        L200_gain_vs_original_mm=losses['before'][200] - metrics[200],
        coverage_pct=100. * hit['after_hit'] / val,
        rescue_gt20_rays=hit['rescued_20'],
        correct_new_severe_rays=hit['new_severe_20'],
        correct_became_missing_rays=hit['lost_previously_within20'],
        before_correct_rays=previous, correct_rays_damaged=damage,
        damage_pct_all_valid=100. * damage / val,
        damage_pct_previously_correct=100. * damage / previous if previous else None,
        gained_rays=hit['gained'], lost_rays=hit['lost'],
        both_hit=hit['paired'], both_miss=hit['both_miss'],
        **(area or dict(removed_area_m2=None, parent_area_m2=None, removed_area_pct=None)),
        **(official or dict(accuracy_mm=None, completeness_mm=None, chamfer_mm=None)),
    )


def original_metrics(scan, hit, losses, mesh, area, official):
    counts = dict(hit, after_hit=hit['before_hit'], paired=hit['before_hit'],
                  both_miss=hit['valid'] - hit['before_hit'], rescued_20=0, new_severe_20=0,
                  lost_previously_within20=0, gained=0, lost=0)
    return row_metrics('original', scan, counts, dict(losses, after=losses['before']), mesh, area, official)


def c4_area(data, scan, parent, after, parent_area):
    if data['scan'] != scan or digest(data['parent_mesh_sha256']) != parent:
        raise ValueError(f'C4 manifest has another parent or scene for scan{scan}')
    found = data.get('output_mesh_sha256', data.get('edited_mesh_sha256'))
    if digest(found) != after:
        raise ValueError(f'C4 manifest has another output mesh for scan{scan}')
    baseline_area = data.get('original_area_m2', data.get('parent_area_m2', parent_area))
    if not math.isclose(finite(baseline_area), parent_area, rel_tol=1.e-6, abs_tol=1.e-10):
        raise ValueError(f'C4 manifest parent area differs from archived face rankings for scan{scan}')
    return area_record(data['removed_area_m2'], parent_area)


def compare_scenes(rows, expected):
    pair = [(x['scan'], x, y) for x in rows for y in rows
            if x['arm'] == 'C4' and y['arm'] == PRIMARY and x['scan'] == y['scan']]
    values = [(n, a, b) for n, a, b in sorted(pair, key=lambda r: r[0])]
    if not values:
        return dict(paired_scenes=[], complete=False)

    def stats(data):
        a = statistics.mean(x['L200_mm'] for _, x, _ in data)
        b = statistics.mean(y['L200_mm'] for _, _, y in data)
        return dict(C4_L200_mm=a, comparator_L200_mm=b,
                    gain_mm=b - a, gain_relative_pct=100. * (b - a) / b if b else None,
                    damage_delta_pp=statistics.mean(x['damage_pct_all_valid'] - y['damage_pct_all_valid']
                                                    for _, x, y in data),
                    damaged_rays_delta=sum(x['correct_rays_damaged'] - y['correct_rays_damaged']
                                           for _, x, y in data),
                    scenes_improved=sum(x['L200_mm'] < y['L200_mm'] for _, x, y in data))

    overall = stats(values)
    complete = {n for n, _, _ in values} == set(expected) == set(SCANS)
    passed = (overall['gain_relative_pct'] is not None and overall['gain_relative_pct'] >= 10
              and overall['scenes_improved'] >= 3 and overall['damage_delta_pp'] <= .5)
    return dict(comparator=PRIMARY, paired_scenes=[n for n, _, _ in values], complete=complete,
                scene_equal=overall,
                per_scene=[dict(scan=n, **stats([(n, x, y)])) for n, x, y in values],
                leave_one_scene={str(n): stats([r for r in values if r[0] != n])
                                 for n, _, _ in values} if len(values) > 1 else {},
                fixed_top_k_thresholds_met=passed if complete else None,
                note='G2 remains a diagnostic: top-K and C4 removal areas can differ; thin-layer protection, '
                     'area-matched comparisons and full protocol acceptance are separate.')


def checked_candidates(baselines, c4, out, scans):
    rows, missing, provenance = [], [], {}
    for scan in scans:
        scene = f'scan{scan}'
        folder = baselines / 'follow-up' / scene
        meta = folder / 'face-variants' / 'manifest.json'
        official = baselines / 'official-face-cache' / f'{scene}.json'
        if not meta.is_file():
            missing.append(dict(scan=scan, field='archived face manifest', path=str(meta)))
            continue
        arch = read(meta)
        if arch['inputs']['scan'] != scan:
            raise ValueError(f'Archived face manifest scene differs: {scene}')
        cd = read(official) if official.is_file() else {}
        original_hash = digest(arch['inputs']['mesh_sha256'])
        surface_area = finite(arch['source_area_m2'])
        origin = None
        provenance[scene] = dict(baseline_manifest_sha256=sha(meta),
                                 baseline_official_sha256=sha(official) if cd else None,
                                 scores={})
        for arm in (*BASELINES, 'C4'):
            score = c4 / scene / 'first-hit.json' if arm == 'C4' else folder / f'face-{arm}.json'
            if not score.is_file():
                missing.append(dict(scan=scan, field=f'{arm} first-hit', path=str(score)))
                continue
            key, hit, losses, after = unroll(read(score), scan)
            provenance[scene]['scores'][arm] = dict(path=str(score), sha256=sha(score))
            if key['parent_sha256'] != original_hash or (origin is not None and origin != key):
                raise ValueError(f'Archives must use identical original mesh, cameras, scoring code and PFM rays: {scene} {arm}')
            if origin is None:
                original_cd = official_row(cd['original'], original_hash, scan) if 'original' in cd else None
                rows.append(original_metrics(scan, hit, losses, original_hash,
                                             area_record(0, surface_area), original_cd))
                origin = key
                provenance[scene]['shared_denominator'] = origin
            if arm == 'C4':
                manifest = c4 / scene / 'manifest.json'
                c4official = c4 / scene / 'official' / 'metrics.json'
                area = c4_area(read(manifest), scan, original_hash, after, surface_area) if manifest.is_file() else None
                if area is None:
                    missing.append(dict(scan=scan, field='C4 removed area', path=str(manifest)))
                else:
                    provenance[scene]['c4_edit_manifest_sha256'] = sha(manifest)
                dtu = official_row(read(c4official), after, scan) if c4official.is_file() else None
                if dtu is None and after == original_hash and 'original' in cd:
                    dtu = official_row(cd['original'], original_hash, scan)
                if dtu is None:
                    missing.append(dict(scan=scan, field='C4 official DTU', path=str(c4official)))
            else:
                arm_meta = arch['arms'][arm]
                if digest(arm_meta['mesh_sha256']) != after:
                    raise ValueError(f'Face-edit manifest hash does not match scored mesh for {scene} {arm}')
                area = area_record(arm_meta['removed_area_m2'], surface_area)
                dtu = official_row(cd[arm], after, scan) if arm in cd else None
                if dtu is None:
                    missing.append(dict(scan=scan, field=f'{arm} official DTU', path=str(official)))
            rows.append(row_metrics(arm, scan, hit, losses, after, area, dtu))
    out.mkdir(parents=True, exist_ok=True)
    report = dict(scenes_requested=list(scans), evidence=provenance, rows=rows, missing=missing,
                  C4_vs_frozen_coverage_top_k=compare_scenes(rows, scans))
    if rows:
        table = out / 'by_scene.csv'
        tmp = table.with_suffix('.tmp')
        with tmp.open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(table)
    target = out / 'summary.json'
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(target)
    print(json.dumps(dict(C4_vs_frozen_coverage_top_k=report['C4_vs_frozen_coverage_top_k'],
                          missing=missing, summary=str(target)), indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baselines', type=Path, required=True, help='R4 audit root with follow-up and official-face-cache directories')
    p.add_argument('--c4-root', type=Path, required=True, help='C4 root with scanN/{first-hit.json,manifest.json,official/metrics.json}')
    p.add_argument('--out', type=Path, required=True, help='Separate result directory')
    p.add_argument('--scan', type=int, choices=SCANS, nargs='+', default=SCANS)
    args = p.parse_args()
    if len(set(args.scan)) != len(args.scan):
        p.error('--scan must not repeat a scene')
    checked_candidates(args.baselines.resolve(strict=True), args.c4_root.resolve(), args.out.resolve(), args.scan)


if __name__ == '__main__':
    main()

