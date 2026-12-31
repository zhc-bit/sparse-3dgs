"""Post-seal only. Full-source Pile mesh, DTU seed 23, 25 untouched native cameras.

python -Bu r181_score.py 24 5 [--mode views|geo|both] [--attempt PATH]
Use env48.sh, export J, R, and expose the relevant prior modules on PYTHONPATH.
For 3 use the R168A full Pile reference. For 5/10 read r181_joint's frozen run.
No reference images, metrics or ground truth are imported by reconstruction.
"""
import argparse
import csv
import gc
import os
from pathlib import Path
from statistics import mean
from types import SimpleNamespace as NS
from unittest.mock import patch

ORDER = [22, 25, 28, 4, 38, 0, 8, 44, 18, 40]
DEV = (24, 37, 40, 106)
SCANS = DEV + (55, 63, 65, 69, 83, 97, 105, 110, 114, 118, 122)
REF = "552d9dbe63667d2cfe0739ff37195beae27ee27a05df82671258eea62d5f76e9"


def inspect(rec, home, job, scan, count, attempt):
    """Bind field and unmerged mesh to one sealed result before loading targets."""
    if count == 3 and attempt is None:
        root = job / 'results/R168A'
        pin = rec.read(root/'all-sealed.json', REF)[str(scan)]
        scene = root/f'scan{scan}'
        proof = rec.read(scene/'sealed.json', pin)
        assert proof['request']['scan'] == scan
        folder = scene/'Pile'
        entry = rec.read(folder/'verified.json', proof['cells']['Pile'])
        assert entry['request']['tag'] == 'Pile'
        field_sha = entry['field']['sha']
        mesh = folder/'surface.ply'
        mesh_sha = entry['mesh']['sha']
    else:
        root = home/f'out/R177/scan{scan}-n{count}'
        if attempt is None:
            (seal,) = sorted(root.glob('nearest/attempt-*/complete.json'))
            attempt = seal.parent
        assert attempt.parent.parent == root and attempt.name.startswith('attempt-')
        seal = attempt/'complete.json'
        pin = rec.sha(seal)
        doc = rec.read(seal, pin)
        cfg, proof = doc['config'], doc['proof']
        assert cfg['scan'] == scan and cfg['N'] == count
        assert cfg.get('sources', count) == count and cfg.get('optics', 'Pile') == 'Pile'
        if count > 3:
            assert cfg['strategy'] == 'nearest' and attempt.parent.name == 'nearest'
        folder = attempt/'Pile'
        field_sha = proof['field_sha']
        assert proof['mesh']['field'] == field_sha
        entries = proof['mesh']['sources']
        assert [s['camera'] for s in entries] == ORDER[:count]
        assert all(s['vertices'] > 0 and s['faces'] > 0 for s in entries)
        mesh = folder / ('surface_all.ply' if count > 3 else 'surface.ply')
        part = proof['mesh']['all']
        for k in ('vertices', 'faces'):
            assert part[k] == sum(s[k] for s in entries)
        mesh_sha = part['sha']
        assert rec.read(attempt/'graph.json')['source'] == ORDER[:count]
        if 'files' in doc:
            for f in ('graph.json', 'Pile/field.json', 'Pile/'+mesh.name):
                rec.match(attempt/f, doc['files'][f])
    rec.match(mesh, mesh_sha)
    field = rec.read(folder/'field.json', field_sha)
    assert field['count'] == 504*672*count and field['degree'] == 3
    if field.get('format') == 'R177-SH3-v2':
        assert field['camera_ids'] == ORDER[:count]
    else:
        assert count == 3
    for key in ('geometry.npz', 'angles.bin'):
        rec.match(folder/key, field['files'][key])
    trial = dict(scan=scan, model=field_sha, geometry=field['geometry'], mesh=mesh_sha)
    return folder, mesh, trial, pin, field


def run(a):
    from experiments import r43_record as rec, r46_fifteen_eval as engine
    # Old driver names its sole logical partition '0'. Keep the actual CUDA
    # mask untouched, then explicitly assign this scan to the requested card.
    with patch.object(engine, 'GPU', '0'):
        import r48_eval as ev
    import torch
    from experiments.r46_kviews import M
    home = rec.checked(Path(os.environ['R']))
    job = rec.checked(Path(os.environ['J']))
    assert __debug__ and home.parent == rec.ROOT and home.is_dir() and ev.J == job
    assert engine.GPU in ('0', '1') and os.environ['CUDA_VISIBLE_DEVICES'] == engine.GPU
    n, N = a.scan, a.views
    assert len(set(engine.TEST)) == 25 and not set(engine.TEST).intersection(ORDER)
    folder, mesh, trial, pin, field = inspect(rec, home, job, n, N, a.attempt)
    code = rec.sha(Path(__file__).absolute())
    output = home/'scores'/code[:12]/f'scan{n}-n{N}'/pin[:12]
    plan = dict(scan=n, views=N, cameras=ORDER[:N], test=list(engine.TEST), seed=23, code=code,
                mesh=str(mesh), trial=trial, source_pin=pin, scorer=rec.sha(Path(ev.__file__)),
                evaluator=rec.sha(Path(engine.__file__)), method='Pile', mesh_sources=N)
    rec.put(output/'plan.json', plan)
    print('START181_SCORE', n, N, a.mode, output, flush=True)
    engine.OUT = output
    engine.READ = output/'views'
    engine.GEO = output/'fixed23'
    engine.PART = {engine.GPU: (n,)}
    engine.BASE = engine.L.BASE = ev.A.J = home

    def prediction(scan, h):
        assert scan == n and h == pin
        return trial, folder

    def query(scan, h, arm):
        assert scan == n and arm == 'K5' and pin == h
        return rec.match(mesh, trial['mesh'])

    engine.prediction, engine.query = prediction, query
    original_bank = engine.bank

    def bank(scan):
        # Camera and image verification for the final five scans is scoped
        # to the old read-only truth archive, never the new output root.
        with patch.object(engine.L, 'BASE', engine.TRUTH.parent):
            return original_bank(scan)

    engine.bank = bank
    old_fetch = M.fetched

    def fetch(d, h):
        assert d == folder and h == trial['model']
        if field.get('format') != 'R177-SH3-v2':
            return old_fetch(d, h)
        import r177_appearance as app
        ctx = NS(R=rec, A=NS(D=M))
        geo, reader, manifest = app.restore(ctx, d, h)
        return NS(geo=geo, run=reader.color, manifest=manifest)

    row = dict(scan=n, views=N, model=trial['model'], mesh=trial['mesh'], sources=N,
               points=field['count'], method='Pile', seed=23)
    if a.mode in ('views', 'both'):
        with patch.object(M, 'fetched', fetch):
            engine.views(n, pin)
        view_dir = engine.READ/f'scan{n}'
        seal = rec.verify(view_dir)
        assert seal['request']['trial'] == trial and seal['request']['test'] == plan['test']
        with (view_dir/'metrics.csv').open() as f:
            data = list(csv.DictReader(f))
        assert len(data) == 50
        for part in ('fg', 'whole'):
            subset = [s for s in data if s['part'] == part]
            assert sorted(int(s['camera']) for s in subset) == list(engine.TEST)
            for key in ('psnr', 'ssim', 'hit5', 'miss_rate', 'L5', 'L20', 'L200', 'mean_alpha'):
                row[part+'_'+key] = mean(float(s[key]) for s in subset)
            row[part+'_hit1'] = mean(int(s['within1'])/int(s['n']) for s in subset)
        row['held_sha'] = rec.sha(view_dir/'verified.json')
        rec.table(output/'held.csv', [row])
        print('VIEWS181', n, N, row['fg_psnr'], row['whole_psnr'], row['whole_hit1'],
              row['whole_hit5'], row['whole_L20'], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    if a.mode in ('geo', 'both'):
        stats = ev.measured(output, n, pin)
        assert stats['scan'] == n and stats['mesh'] == trial['mesh']
        geo = {k:stats[k] for k in ('keep', 'd2s_keep', 's2d_keep', 'F1', 'F5', 'cap20')}
        geo['proof_sha'] = rec.sha(engine.GEO/f'scan{n}/K5/proof.json')
        rec.table(output/'geometry.csv', [dict(scan=n, views=N, mesh=trial['mesh'], **geo)])
        row.update(geo)
        print('GEO181', n, N, *geo.values(), flush=True)
    rec.match(mesh, trial['mesh'])
    rec.match(folder/'field.json', trial['model'])
    target = output/(a.mode+'-score.csv')
    rec.table(target, [row])
    rec.put(output/(a.mode+'-done.json'), dict(csv=rec.sha(target), plan=rec.sha(output/'plan.json')))
    print('DONE181_SCORE', n, N, target, rec.sha(target), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan', type=int, choices=SCANS)
    parser.add_argument('views', type=int, choices=(3, 5, 10))
    parser.add_argument('--mode', choices=('views', 'geo', 'both'), default='both')
    parser.add_argument('--attempt', type=Path)
    run(parser.parse_args())
