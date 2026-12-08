"""Compare replayed metrics with the frozen experiments without mutating either."""
import argparse
from pathlib import Path
import math

from e1.io import read_json, write_json

SCANS = [24, 37, 40, 106]


def collect(runs):
    out = {}
    for module in ('dtu_e1', 'weighted', 'crosscam', 'photo_gate', 'audit_gt'):
        for scan in SCANS:
            stats = read_json(runs / module / f'scan{scan}/summary.json')['results']
            for tag, row in stats.items():
                for key in ('mae_mm', 'med_mm', 'p90_mm', 'within10', 'improve5', 'damage5',
                            'n', 'stl_oneway_mm', 'no_anchor_mae'):
                    if key in row:
                        out[f'{module}/{scan}/{tag}/{key}'] = row[key]
    timing = read_json(runs / 'timing/summary.json')
    for row in timing['aggregate']:
        for key in ('recall', 'pos_false_m2', 'empty_false_m2', 'paired_micro_f1', 'protected'):
            out[f"timing/{row['family']}/{row['method']}/{key}"] = row[key]
    routes = read_json(runs / 'routes/summary.json')
    hull = read_json(runs / 'hull/summary.json')
    if len(routes) != 32 or len(hull) != 64 or len(timing['rows']) != 32:
        raise ValueError('incomplete ablation')
    for row in routes:
        prefix = f"routes/{row['family']}/{row['case']}"
        for rule, direction in row['selected'].items():
            out[f'{prefix}/choice/{rule}'] = direction
        for direction, metrics in row['outcomes'].items():
            for key in ('recovered_m2', 'false_m2', 'gt_m2', 'mae', 'protected'):
                out[f'{prefix}/{direction}/{key}'] = metrics[key]
    for fam, case, policy, raw, strict in hull:
        for key in ('recovered_m2', 'false_m2', 'valid_true_m2'):
            out[f'hull/{fam}/{case}/{policy}/{key}'] = strict[key]
    return out


def compare(old, new):
    if old.keys() != new.keys():
        raise ValueError(f"mismatched metric keys: {sorted(old.keys() ^ new.keys())[:10]}")
    diff = {}
    for key, a in old.items():
        b = new[key]
        if isinstance(a, str):
            same = a == b
        else:
            same = math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-6)
        if not same:
            diff[key] = [a, b]
    return diff


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--replay', required=True, type=Path)
    args = ap.parse_args()
    old = collect(args.root / 'runs')
    new = collect(args.replay)
    diff = compare(old, new)
    print(len(old), 'comparisons,', len(diff), 'mismatches')
    write_json(args.replay / 'comparison.json',
               dict(total=len(old), differences=diff, abs_tol=1e-6, rel_tol=1e-6))
    if diff:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
