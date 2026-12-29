"""R177B. Fuse independent per-neighbour photo sweeps on a source ray.
Only existing fold + reverse checks enter this module. No voting by duplicate
camera IDs, no label input, no multiplicity weighting for a valid observation.
"""
import torch


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def cycle_mask(forward_fold, reverse_fold, diff_mm):
    """Per-edge masks AFTER separate forward and reverse searches and reprojection."""
    require(forward_fold.shape == reverse_fold.shape == diff_mm.shape, 'cycle shape')
    require(forward_fold.dtype == reverse_fold.dtype == torch.bool, 'fold mask type')
    require(diff_mm.is_floating_point(), 'metric cycle distance')
    return forward_fold & reverse_fold & (diff_mm >= 0.) & (diff_mm < 1.5)


def sorted_support(d, valid):
    """Unique maximal-cardinality set with axial span <= 1.75 mm.
    In the sorted valid sequence any maximal such set is contiguous. Enumerate
    the best right boundary for each left endpoint without an H x W x K x K tensor.
    Tie counts refer to distinct supports, including overlapping intervals.
    """
    x, order = d.masked_fill(~valid, torch.inf).sort(dim=0, stable=True)
    best = torch.zeros_like(x[0], dtype=torch.int32)
    ties = torch.zeros_like(best)
    left = torch.zeros_like(best)
    for start in range(len(x)):
        # Avoid inf-inf and do boundary subtraction in the original precision.
        finite = torch.isfinite(x[start])
        origin = torch.where(finite, x[start], 0.)
        size = ((x[start:]-origin) <= 1.75).sum(dim=0, dtype=torch.int32)
        win = size > best
        ties = torch.where(win, 1, ties+((size > 0) & (size == best)).int())
        left = torch.where(win, start, left)
        best = torch.maximum(size, best)
    rows = torch.arange(len(x), device=x.device, dtype=torch.int32).view(-1, *([1]*(x.ndim-1)))
    use = (rows >= left) & (rows < left+best) & (ties == 1)
    support = torch.zeros_like(valid).scatter_(0, order, use)
    return support, best, ties


@torch.no_grad()
def window(d, valid, cameras, angle_degrees=None):
    """d and valid have shape (distinct neighbours, ...), d is in millimetres."""
    require(d.shape == valid.shape and d.ndim >= 1 and d.device == valid.device, 'measurement shapes')
    require(d.is_floating_point() and valid.dtype == torch.bool, 'measurement dtypes')
    require(len(d) == len(cameras) == len(set(cameras)) and len(d) > 0, 'duplicate or missing camera ID')
    require(bool((~valid | (torch.isfinite(d) & (d.abs() <= 12.00001))).all()), 'invalid accepted measurement')
    x = torch.where(valid, d, 0.)
    available = valid.sum(dim=0, dtype=torch.int32)
    if len(d) == 2:
        # Same arithmetic and cutoff as the original down(...).fuse("cycle").
        a, b = valid
        conflict = a & b & ((x[0]-x[1]).abs() > 1.75)
        accepted = (a | b) & ~conflict
        estimate = torch.where(accepted, (x[0]*a+x[1]*b)/(a.float()+b.float()).clamp_min(1.), 0.)
        support = valid & accepted
        best = available-conflict.int()
        ties = (available > 0).int()+conflict.int()
    else:
        support, best, ties = sorted_support(x, valid)
        accepted = ties == 1
        # Canonical camera order makes the floating-point sum permutation invariant.
        idx = sorted(range(len(cameras)), key=lambda i: cameras[i])
        estimate = torch.where(support, x, 0.)[idx].sum(0)/best.clamp_min(1)
    count = support.sum(0, dtype=torch.int32)
    # Never weight the data term by count. Keep all diagnostics separate.
    dev = torch.where(support, x-estimate, 0.)
    result = dict(cycle=estimate, cycle_valid=accepted, available=available,
                  no_consistent_pair=(available > 1) & (best < 2),
                  tied_maxima=(best >= 2) & (ties > 1), max_cardinality=best,
                  best_ties=ties, support=support, count=count,
                  rms_mm=(dev.square().sum(0)/count.clamp_min(1)).sqrt())
    if angle_degrees is not None:
        require(angle_degrees.shape == x.shape and angle_degrees.device == x.device, 'angle shape')
        require(bool((~support | (torch.isfinite(angle_degrees) & (angle_degrees >= 0.)
                                 & (angle_degrees <= 180.))).all()), 'angle outside 0..180')
        result['mean_angle_deg'] = torch.where(support, angle_degrees, 0.).sum(0)/count.clamp_min(1)
    return result


@torch.no_grad()
def dual_window(major, minor):
    """The 7x7 selection is final wherever accepted. Only then fill 5x5 gaps."""
    primary, other = major['cycle_valid'], minor['cycle_valid']
    require(primary.shape == other.shape and primary.dtype == other.dtype == torch.bool, 'window masks')
    fill = (~primary) & other
    ok = primary | fill
    return dict(cycle=torch.where(fill, minor['cycle'], major['cycle']),
                cycle_valid=ok, weight=ok.float(), filled=fill,
                width=primary.to(torch.uint8)*7 + fill.to(torch.uint8)*5,
                count=torch.where(fill, minor['count'], major['count']),
                rms_mm=torch.where(fill, minor['rms_mm'], major['rms_mm']))


@torch.no_grad()
def fuse_bank(bank, source, neighbors):
    """Input is r33_challenge.cycle's completed bank, with independent reverse edges.
    This function does not infer a reverse measurement or remove the original fold gate.
    """
    require(source not in neighbors and len(neighbors) == len(set(neighbors)) > 0, 'bad neighbourhood')
    need = [(source, other) for other in neighbors]
    require(all((j, i) in bank and (i, j) in bank and bank[i, j] is not bank[j, i] for i, j in need),
            'independent reverse edge missing')
    for i, j in need:
        edge = bank[i, j]
        require(bool((~edge['cycle'] | (edge['folded'] & (edge['fb'] >= 0.) & (edge['fb'] < 1.5))).all()),
                'invalid cycle check')
    return window(torch.stack([bank[e]['d'] for e in need]), torch.stack([bank[e]['cycle'] for e in need]), neighbors)

