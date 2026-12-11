"""Small CPU kernel for compact, pinned R5 edits on a shared parent chart.

UV is normalized to [0, 1]^2; positions and control coefficients are in metres.
This kernel has no renderer, geometry IO, optimizer, or acceptance transaction.
"""

from dataclasses import dataclass

import numpy as np


CONTROL_COUNT = 16


def quadratic_basis(t):
    """Open quadratic B-spline with knots [0, 0, 0, 0.5, 1, 1, 1]."""
    t = np.asarray(t, dtype=float)
    s = np.minimum(t, 1.0 - t)
    zero = np.zeros_like(s)
    values = np.stack(((1.0 - 2.0 * s) ** 2, 4.0 * s - 6.0 * s ** 2, 2.0 * s ** 2, zero),
                      axis=-1)
    slope = np.stack((-4.0 * (1.0 - 2.0 * s), 4.0 - 12.0 * s, 4.0 * s, zero), axis=-1)
    left = (t <= 0.5)[..., None]
    return np.where(left, values, values[..., ::-1]), np.where(left, slope, -slope[..., ::-1])


def compact_basis(uv):
    """Return the 16 chart values, plus derivatives w.r.t. u and v."""
    uv = np.asarray(uv, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
        raise ValueError("Expected finite chart samples of shape (N, 2)")
    supported = ((0.0 <= uv) & (uv <= 1.0)).all(axis=1)
    t = np.clip(uv, 0.0, 1.0)
    value, slope = quadratic_basis(t)
    envelope = 16.0 * (t * (1.0 - t)) ** 2
    envelope_slope = 32.0 * t * (1.0 - t) * (1.0 - 2.0 * t)
    windowed = value * envelope[..., None]
    windowed_slope = slope * envelope[..., None] + value * envelope_slope[..., None]
    windowed[~supported], windowed_slope[~supported] = 0.0, 0.0

    def tensor(u, v):
        return (u[:, :, None] * v[:, None, :]).reshape(len(uv), CONTROL_COUNT)

    u, v = windowed[:, 0], windowed[:, 1]
    du, dv = windowed_slope[:, 0], windowed_slope[:, 1]
    return tensor(u, v), tensor(du, v), tensor(u, dv)


def pin_nullspace(pins, *, rcond=1.e-10):
    """Map free coordinates to 16 controls with exact zero residual at each pin."""
    basis, _, _ = compact_basis(pins)
    if not 0.0 < rcond < 1.0:
        raise ValueError("Pin rank tolerance must be strictly between zero and one")
    _, singular, right = np.linalg.svd(basis, full_matrices=(len(basis) < CONTROL_COUNT))
    rank = int(np.sum(singular > singular[0] * rcond)) if len(singular) else 0
    return right[rank:].T.copy()


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length <= 0.):
        raise ValueError("Zero or non-finite direction")
    return v / length


@dataclass(frozen=True)
class SurfaceDifferential:
    xyz: np.ndarray
    du: np.ndarray
    dv: np.ndarray

    def __post_init__(self):
        shape = self.xyz.shape
        if (len(shape) != 2 or shape[1] != 3
                or any(a.shape != shape or not np.isfinite(a).all() for a in (self.xyz, self.du, self.dv))):
            raise ValueError("Parent positions and tangents must be finite and in the same (N, 3) layout")

    @property
    def normal(self):
        cross = np.cross(_unit(self.du), _unit(self.dv))
        if np.any(np.linalg.norm(cross, axis=1) <= 1.e-10):
            raise ValueError("Chart tangents are nearly collinear")
        return _unit(cross)


def deform(parent, uv, controls_m, axis):
    """Apply one scalar control net along a fixed chart-local world direction."""
    direction = np.asarray(axis, dtype=float)
    controls = np.asarray(controls_m, dtype=float)
    if direction.shape != (3,) or controls.shape != (CONTROL_COUNT,) or not np.isfinite(controls).all():
        raise ValueError("Expected a 3-vector chart axis and a finite, 16-entry control vector")
    axis = _unit(direction)
    b, bu, bv = compact_basis(uv)
    if len(b) != len(parent.xyz):
        raise ValueError("Parent and chart samples must correspond row by row")
    if not np.any(controls):
        return SurfaceDifferential(parent.xyz.copy(), parent.du.copy(), parent.dv.copy())
    return SurfaceDifferential(
        parent.xyz + (b @ controls)[:, None] * axis,
        parent.du + (bu @ controls)[:, None] * axis,
        parent.dv + (bv @ controls)[:, None] * axis,
    )


@dataclass(frozen=True)
class AttachedSurfels:
    centers: np.ndarray
    tangent_axes: np.ndarray
    scales: np.ndarray
    association_offset_m: np.ndarray
    accepted: np.ndarray


def transport_surfels(parent, updated, centers, tangent_axes, scales, *, max_parent_offset_m):
    """Transport existing offsets and tangent covariance through the chart differential.

    The input axes have shape (N, 2, 3), orthonormal in world space. Rows outside the
    association tolerance stay unchanged. At identical chart samples all original
    values, including axis order, signs and precision, are copied exactly.
    """
    n = len(parent.xyz)
    centers, tangent_axes, scales = map(np.asarray, (centers, tangent_axes, scales))
    if (updated.xyz.shape != parent.xyz.shape or centers.shape != (n, 3)
            or tangent_axes.shape != (n, 2, 3) or scales.shape != (n, 2)
            or not all(a.dtype.kind == "f" and np.isfinite(a).all() for a in (centers, tangent_axes, scales))
            or np.any(scales <= 0.) or not np.isfinite(max_parent_offset_m) or max_parent_offset_m < 0.):
        raise ValueError("Invalid associated surfel arrays or association tolerance")
    identity = np.eye(2)
    if not np.allclose(tangent_axes @ tangent_axes.transpose(0, 2, 1), identity, atol=1.e-5, rtol=0.):
        raise ValueError("Surfel tangent axes must be orthonormal")
    offset = centers - parent.xyz
    distance = np.linalg.norm(offset, axis=1)
    accepted = distance <= max_parent_offset_m
    same_geom = np.all((parent.xyz == updated.xyz) & (parent.du == updated.du)
                       & (parent.dv == updated.dv), axis=1)
    moved = accepted & ~same_geom
    new_centers, new_tangent_axes, new_scales = centers.copy(), tangent_axes.copy(), scales.copy()
    if np.any(moved):
        old_normal = parent.normal[moved]
        new_normal = updated.normal[moved]
        source = np.stack((parent.du[moved], parent.dv[moved], old_normal), axis=2)
        target = np.stack((updated.du[moved], updated.dv[moved], new_normal), axis=2)
        differential = np.linalg.solve(source.transpose(0, 2, 1), target.transpose(0, 2, 1)).transpose(0, 2, 1)
        new_centers[moved] = updated.xyz[moved] + np.einsum("nij,nj->ni", differential, offset[moved])
        old_axes = tangent_axes[moved].transpose(0, 2, 1)
        transported = differential @ old_axes
        axes, stretching, _ = np.linalg.svd(transported * scales[moved, None, :], full_matrices=False)
        # Orient axes consistently with the original tangent plane after stretching.
        flipped_first = np.einsum("ni,ni->n", axes[:, :, 0], transported[:, :, 0]) < 0.
        axes[flipped_first, :, 0] *= -1.
        moved_orientation = np.cross(transported[:, :, 0], transported[:, :, 1])
        flipped_second = np.einsum("ni,ni->n", np.cross(axes[:, :, 0], axes[:, :, 1]),
                                    moved_orientation) < 0.
        axes[flipped_second, :, 1] *= -1.
        new_tangent_axes[moved] = axes.transpose(0, 2, 1)
        new_scales[moved] = stretching
    return AttachedSurfels(new_centers, new_tangent_axes, new_scales, distance, accepted)


def projection_and_jacobian(world_xyz, uv, intrinsic, world_to_camera, axis):
    """Return projected pixels and their analytical (2N, 16) Jacobian in px/m."""
    xyz = np.asarray(world_xyz, dtype=float)
    n = len(xyz)
    k = np.broadcast_to(np.asarray(intrinsic, dtype=float), (n, 3, 3))
    pose = np.broadcast_to(np.asarray(world_to_camera, dtype=float), (n, 4, 4))
    b, _, _ = compact_basis(uv)
    unit = _unit(np.asarray(axis, dtype=float))
    if (len(b) != n or xyz.shape != (n, 3) or unit.shape != (3,)
            or not all(np.isfinite(x).all() for x in (xyz, k, pose))
            or not np.allclose(k[:, 2], [0., 0., 1.]) or not np.allclose(pose[:, 3], [0., 0., 0., 1.])):
        raise ValueError("Expected corresponding observations, pinhole intrinsics and rigid poses")
    rot = pose[:, :3, :3]
    if not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1.e-6, rtol=0.) or np.any(
            np.linalg.det(rot) <= 0.):
        raise ValueError("Observation rotations must be right-handed and orthonormal")
    camera_xyz = np.einsum("nij,nj->ni", rot, xyz) + pose[:, :3, 3]
    pixels_h = np.einsum("nij,nj->ni", k, camera_xyz)
    if np.any(pixels_h[:, 2] <= 1.e-9):
        raise ValueError("Projection Jacobian is undefined for points behind the camera")
    derivative = np.einsum("nij,j->ni", k @ rot, unit)
    z = pixels_h[:, [2]]
    projection = pixels_h[:, :2] / z
    pixel_slope = (derivative[:, :2] - projection * derivative[:, [2]]) / z
    jacobian = (pixel_slope[..., None] * b[:, None, :]).reshape(2 * n, CONTROL_COUNT)
    return projection, jacobian


@dataclass(frozen=True)
class WeakDirections:
    controls: np.ndarray
    singular_values: np.ndarray
    selected_singular_values: np.ndarray
    rank: int


def weak_directions(jacobian, pinned_basis, *, maximum_singular_value,
                    whitener=None, max_directions=3, rcond=1.e-10):
    """Rank response in the allowed subspace; correlation weighting is caller-supplied.

    With no whitener singular values are px/m. A vector whitener scales observation
    rows and a matrix can whiten correlated track blocks. Null directions express
    the sampled observations' inability to identify local geometry.
    """
    j = np.asarray(jacobian, dtype=float)
    basis = np.asarray(pinned_basis, dtype=float)
    if (j.ndim != 2 or j.shape[1] != CONTROL_COUNT or basis.ndim != 2
            or basis.shape[0] != CONTROL_COUNT or not np.isfinite(j).all()
            or not np.isfinite(basis).all() or not isinstance(max_directions, int)
            or not 0 <= max_directions <= 3 or not np.isfinite(maximum_singular_value)
            or maximum_singular_value < 0. or not 0. < rcond < 1.):
        raise ValueError("Invalid Jacobian, pinned basis, direction limit or rank threshold")
    if not np.allclose(basis.T @ basis, np.eye(basis.shape[1]), rtol=0., atol=1.e-8):
        raise ValueError("The allowed coefficient basis must be orthonormal")
    measured = j @ basis
    if whitener is not None:
        weight = np.asarray(whitener, dtype=float)
        if not np.isfinite(weight).all():
            raise ValueError("Invalid non-finite observation whitener")
        if weight.shape == (len(j),):
            measured = measured * weight[:, None]
        elif weight.ndim == 2 and weight.shape[1] == len(j):
            measured = weight @ measured
        else:
            raise ValueError("Observation whitener has the wrong shape")
    d = measured.shape[1]
    _, singular, right = np.linalg.svd(measured, full_matrices=(len(measured) < d))
    spectrum = np.zeros(d)
    spectrum[:len(singular)] = singular
    rank = int(np.sum(spectrum > spectrum[0] * rcond)) if d else 0
    choice = np.flatnonzero(spectrum <= maximum_singular_value)[::-1][:max_directions]
    return WeakDirections(basis @ right[choice].T, spectrum, spectrum[choice], rank)

