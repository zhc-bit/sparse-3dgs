"""Preserve read-only Gaussian rows and their restored Adam moments in an R5 trial."""

from __future__ import annotations

from dataclasses import dataclass

import torch


ADAM_MOMENTS = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
INTEGER_TYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def require_fixed_topology(training_options, first_update, last_update):
    """Reject a window that can enter MAtCha's densification or opacity-reset block."""
    if first_update < 1 or last_update < first_update:
        raise ValueError("Invalid continuation window")
    if first_update < training_options.densify_until_iter:
        raise ValueError("The projected continuation must disable native densification and opacity reset")


def identical_bytes(a, b):
    """Include signed zero and NaN bit patterns in the comparison."""
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and a.device == b.device
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def adam_step(state):
    value = state["step"]
    return int(value.item() if isinstance(value, torch.Tensor) else value)


@dataclass
class _Group:
    name: str
    parameter: torch.Tensor
    shape: torch.Size
    frozen_ids: torch.Tensor
    parent_param: torch.Tensor
    parent_moments: dict
    initial_step: int | None
    opened: bool


class ProjectedAdamRows:
    """Apply stock Adam on supported rows while preserving other rows exactly.

    MAtCha has one row-major Gaussian tensor per Adam group. The class assumes
    row identity stays fixed throughout the trial. In a partly opened group,
    the scalar Adam step advances for the group while moment rows stay frozen.
    The caller owns checkpoint rollback and post-step geometry and safety checks.
    """

    def __init__(self, optimizer, active_rows, *, groups=None, mip_filter=None):
        if not isinstance(optimizer, torch.optim.Adam):
            raise TypeError("Expected the native torch.optim.Adam optimizer")
        self.optimizer = optimizer
        self.updates = 0

        native_groups = optimizer.param_groups
        if (
            not native_groups
            or any(len(group["params"]) != 1 for group in native_groups)
            or any(not isinstance(group.get("name"), str) for group in native_groups)
        ):
            raise ValueError("Expected one named Gaussian tensor per Adam group")
        names = {group["name"] for group in native_groups}
        if len(names) != len(native_groups):
            raise ValueError("Gaussian Adam group names must be unique")
        opened_names = names if groups is None else set(groups)
        if not opened_names <= names:
            raise ValueError("An opened parameter group does not exist in the native optimizer")

        first = native_groups[0]["params"][0]
        if first.ndim < 1 or not len(first):
            raise ValueError("Expected a nonempty Gaussian tensor with a row axis")
        self.n_rows = len(first)
        self.device = first.device
        selected = torch.as_tensor(active_rows, device=self.device)
        if selected.ndim != 1 or (selected.numel() and selected.dtype not in INTEGER_TYPES):
            raise ValueError("Supported Gaussian identifiers must be one-dimensional integer row indices")
        selected = selected.to(dtype=torch.long)
        if (selected < 0).any() or (selected >= self.n_rows).any():
            raise ValueError("Supported Gaussian identifier outside the parent cloud")
        self.active_ids = torch.unique(selected, sorted=True)
        if len(self.active_ids) != len(selected):
            raise ValueError("Duplicate Gaussian identifier in the intervention support")
        inactive = torch.ones(self.n_rows, device=self.device, dtype=torch.bool)
        inactive[self.active_ids] = False
        self.inactive_ids = torch.where(inactive)[0]
        full_ids = torch.arange(self.n_rows, device=self.device)

        self._groups = []
        for group in native_groups:
            parameter = group["params"][0]
            name = group["name"]
            if parameter.ndim < 1 or len(parameter) != self.n_rows or parameter.device != self.device:
                raise ValueError(f"{name} does not have the parent Gaussian row layout")
            opened = name in opened_names and bool(self.active_ids.numel())
            frozen_ids = self.inactive_ids if opened else full_ids
            state = optimizer.state.get(parameter, {})
            wanted_keys = {"step", "exp_avg", "exp_avg_sq"}
            if group.get("amsgrad"):
                wanted_keys.add("max_exp_avg_sq")
            if (opened or state) and set(state) != wanted_keys:
                raise ValueError(f"{name} lacks valid restored native Adam state")
            moments = {}
            for key in ADAM_MOMENTS:
                if key not in state:
                    continue
                moment = state[key]
                if moment.shape != parameter.shape or moment.device != parameter.device:
                    raise ValueError(f"{name}/{key} does not have the native row layout")
                moments[key] = moment.detach().index_select(0, frozen_ids)
            self._groups.append(_Group(
                name, parameter, parameter.shape, frozen_ids,
                parameter.detach().index_select(0, frozen_ids), moments,
                adam_step(state) if state else None, opened,
            ))
        self._parent_mip = None
        self._mip_shape = None
        if mip_filter is not None:
            self._check_mip(mip_filter)
            self._mip_shape = mip_filter.shape
            self._parent_mip = mip_filter.detach().index_select(0, self.inactive_ids)

    def _check_mip(self, mip_filter):
        if (
            mip_filter.ndim < 1
            or len(mip_filter) != self.n_rows
            or mip_filter.device != self.device
            or (self._mip_shape is not None and mip_filter.shape != self._mip_shape)
        ):
            raise ValueError("Mip filter does not have the parent Gaussian row layout")

    @torch.no_grad()
    def project_mip_filter_(self, mip_filter):
        """Restore the render-time filter of inactive rows after native recomputation."""
        if self._parent_mip is None:
            raise ValueError("No parent mip filter was captured")
        self._check_mip(mip_filter)
        mip_filter.index_copy_(0, self.inactive_ids, self._parent_mip)

    def _check_layout(self, optimizer):
        if optimizer is not self.optimizer or len(optimizer.param_groups) != len(self._groups):
            raise RuntimeError("Gaussian optimizer changed after the support was frozen")
        for group, saved in zip(optimizer.param_groups, self._groups):
            if (
                group.get("name") != saved.name
                or len(group["params"]) != 1
                or group["params"][0] is not saved.parameter
                or saved.parameter.shape != saved.shape
            ):
                raise RuntimeError(f"Gaussian parameter layout changed in {saved.name}")

    @torch.no_grad()
    def step(self, optimizer):
        """Run at the sole native optimizer step hook. Return True for an actual step."""
        self._check_layout(optimizer)
        updated = False
        for s in self._groups:
            grad = s.parameter.grad
            if not s.opened:
                s.parameter.grad = None
            elif grad is not None:
                if grad.is_sparse:
                    raise ValueError("Native Gaussian Adam requires dense gradients")
                grad.index_fill_(0, s.frozen_ids, 0)
                updated = True
        if not updated:
            return False
        try:
            optimizer.step()
        finally:
            # Historical non-zero momentum and optional weight decay otherwise
            # move an unsupported row even after its current gradient is zero.
            self._check_layout(optimizer)
            for s in self._groups:
                if s.opened:
                    s.parameter.index_copy_(0, s.frozen_ids, s.parent_param)
                    state = optimizer.state[s.parameter]
                    for name, parent in s.parent_moments.items():
                        state[name].index_copy_(0, s.frozen_ids, parent)
        self.updates += 1
        return True

    @torch.no_grad()
    def verify(self, optimizer, *, mip_filter=None):
        """Fail if any protected parameter or optimizer moment changed."""
        self._check_layout(optimizer)
        groups = {}
        for s in self._groups:
            if not identical_bytes(s.parent_param, s.parameter.detach().index_select(0, s.frozen_ids)):
                raise RuntimeError(f"Protected Gaussian parameters changed in {s.name}")
            state = optimizer.state.get(s.parameter, {})
            if (not state) != (s.initial_step is None):
                raise RuntimeError(f"Adam state creation changed in {s.name}")
            if state and set(state) != {"step", *s.parent_moments}:
                raise RuntimeError(f"Adam row state changed in {s.name}")
            for name, parent in s.parent_moments.items():
                if not identical_bytes(parent, state[name].index_select(0, s.frozen_ids)):
                    raise RuntimeError(f"Protected Adam moment changed in {s.name}/{name}")
            steps = adam_step(state) - s.initial_step if state else 0
            if not (0 <= steps <= (self.updates if s.opened else 0)):
                raise RuntimeError(f"Unexpected shared Adam step counter in {s.name}")
            groups[s.name] = dict(
                opened=s.opened, frozen_rows=len(s.frozen_ids),
                shared_adam_step_delta=steps, verified_parent_bytes=True,
            )
        if self._parent_mip is not None:
            if mip_filter is None:
                raise ValueError("Pass the final mip filter for verification")
            self._check_mip(mip_filter)
            if not identical_bytes(self._parent_mip, mip_filter.index_select(0, self.inactive_ids)):
                raise RuntimeError("Protected mip filter rows changed")
        return dict(
            gaussian_rows=self.n_rows, supported_rows=len(self.active_ids),
            updates=self.updates, groups=groups,
            verified_frozen_mip_filter=self._parent_mip is not None,
            topology_policy="fixed parent row identities and native parameter objects",
            step_counter_policy="Adam step is shared per tensor; frozen row moment tensors remain at parent values",
        )
