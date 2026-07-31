#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################

"""MPPI cost terms: human-ref MSE + collision artificial potential field."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from sim.state import SimState


class CostFunction(ABC):
    """Batch trajectory costs.

    states  : (N, T+1, 3)  poses from ego origin [x, y, theta]
    actions : (N, T, 3)    body velocities [vx, vy, wz]
    returns : (N,)         lower is better
    """

    @abstractmethod
    def __call__(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        sim_state: SimState,
        *,
        human_cmd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError


class ZeroCost(CostFunction):
    def __call__(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        sim_state: SimState,
        *,
        human_cmd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.zeros(states.shape[0], dtype=states.dtype, device=states.device)


class CompositeCost(CostFunction):
    """Weighted sum of cost terms."""

    def __init__(self, terms: Sequence[tuple[CostFunction, float]]) -> None:
        if not terms:
            raise ValueError("CompositeCost needs at least one term")
        self.terms = list(terms)

    def __call__(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        sim_state: SimState,
        *,
        human_cmd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        total = None
        for term, weight in self.terms:
            c = term(states, actions, sim_state, human_cmd=human_cmd)
            total = c * weight if total is None else total + c * weight
        assert total is not None
        return total


class RefMseCost(CostFunction):
    """MSE between planned body velocities and human reference."""

    def __call__(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        sim_state: SimState,
        *,
        human_cmd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ref = human_cmd if human_cmd is not None else sim_state.joystick
        ref = ref.to(device=actions.device, dtype=actions.dtype).reshape(1, 1, 3)
        err = actions - ref
        return (err * err).mean(dim=(-1, -2))


def chessboard_distance_transform(
    occ: torch.Tensor,
    *,
    max_cells: int,
) -> torch.Tensor:
    """Chessboard distance (cells) to nearest occupied pixel — fully torch / GPU.

    Only accurate up to ``max_cells`` (enough for APF influence radius ``d0``).
    ``occ``: (H, W), values > 0.5 are obstacles.
    """
    H, W = occ.shape
    device, dtype = occ.device, torch.float32
    big = float(max_cells + 1)
    dist = torch.full((H, W), big, device=device, dtype=dtype)
    seed = (occ > 0.5).to(dtype=dtype)
    if not bool(seed.any()):
        return dist
    dist = torch.where(seed > 0.5, torch.zeros_like(dist), dist)
    grown = seed.view(1, 1, H, W)
    for r in range(1, max_cells + 1):
        grown = F.max_pool2d(grown, kernel_size=3, stride=1, padding=1)
        newly = (grown.view(H, W) > 0.5) & (dist >= big)
        if not bool(newly.any()):
            break
        dist = torch.where(newly, torch.full_like(dist, float(r)), dist)
    return dist


class CollisionPotentialCost(CostFunction):
    """Repulsive artificial potential field on the ego occupancy grid.

    When the state grid is already radius-inflated, sample the **chassis center**
    only (point-robot). Footprint corners would double-count the body size.

    Classic APF::

        U(d) = 0.5 * eta * (1/d - 1/d0)^2    if d < d0
             = 0                              otherwise
    """

    def __init__(
        self,
        *,
        resolution: float = 0.05,
        d0: float = 0.35,
        eta: float = 4.0,
        eps: float = 1e-3,
        hit_penalty: float = 80.0,
        use_footprint: bool = False,
        robot_length: float = 0.8,
        robot_width: float = 0.5,
    ) -> None:
        self.resolution = float(resolution)
        self.d0 = float(d0)
        self.eta = float(eta)
        self.eps = float(eps)
        self.hit_penalty = float(hit_penalty)
        self.use_footprint = bool(use_footprint)
        self.robot_length = float(robot_length)
        self.robot_width = float(robot_width)
        self._cache_key: Optional[tuple] = None
        self._cache_dist: Optional[torch.Tensor] = None

    def _distance_m(self, grid: torch.Tensor) -> torch.Tensor:
        grid = grid.detach().float()
        key = (grid.device, grid.shape, int(grid.data_ptr()), float(grid.sum().item()))
        if self._cache_key == key and self._cache_dist is not None:
            return self._cache_dist

        max_cells = max(1, int(self.d0 / self.resolution) + 2)
        dist_cells = chessboard_distance_transform(grid, max_cells=max_cells)
        dist_m = dist_cells * self.resolution
        self._cache_key = key
        self._cache_dist = dist_m
        return dist_m

    def _footprint_offsets(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        hl = 0.5 * self.robot_length
        hw = 0.5 * self.robot_width
        return torch.tensor(
            [
                [0.0, 0.0],
                [hl, hw],
                [hl, -hw],
                [-hl, hw],
                [-hl, -hw],
            ],
            device=device,
            dtype=dtype,
        )

    def __call__(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        sim_state: SimState,
        *,
        human_cmd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        grid = sim_state.grid
        if not isinstance(grid, torch.Tensor):
            grid = torch.as_tensor(grid, dtype=torch.float32)
        grid = grid.to(device=states.device, dtype=torch.float32)

        dist_t = self._distance_m(grid)
        H, W = dist_t.shape
        half_r = 0.5 * (H - 1)
        half_c = 0.5 * (W - 1)
        res = self.resolution

        pose = states[:, 1:, :]
        x, y, th = pose[..., 0], pose[..., 1], pose[..., 2]

        if self.use_footprint:
            c, s = torch.cos(th), torch.sin(th)
            offs = self._footprint_offsets(states.device, states.dtype)
            ox = offs[:, 0].view(1, 1, -1)
            oy = offs[:, 1].view(1, 1, -1)
            wx = x.unsqueeze(-1) + ox * c.unsqueeze(-1) - oy * s.unsqueeze(-1)
            wy = y.unsqueeze(-1) + ox * s.unsqueeze(-1) + oy * c.unsqueeze(-1)
            rows = half_r - wx / res
            cols = half_c - wy / res
            ri = rows.round().long().clamp(0, H - 1)
            ci = cols.round().long().clamp(0, W - 1)
            d = dist_t[ri, ci].min(dim=-1).values
        else:
            # point-robot on (typically inflated) state grid
            rows = half_r - x / res
            cols = half_c - y / res
            ri = rows.round().long().clamp(0, H - 1)
            ci = cols.round().long().clamp(0, W - 1)
            d = dist_t[ri, ci]

        d_safe = d.clamp(min=self.eps)
        inside = d < self.d0
        pot = 0.5 * self.eta * (1.0 / d_safe - 1.0 / self.d0).pow(2)
        pot = torch.where(inside, pot, torch.zeros_like(pot))

        hit = (d < self.eps).to(dtype=states.dtype)
        # mean over horizon keeps open-road costs small; hits still heavily penalized
        return pot.mean(dim=-1) + self.hit_penalty * hit.mean(dim=-1) + (
            self.hit_penalty * hit.max(dim=-1).values
        )


def default_assist_cost(
    *,
    resolution: float = 0.05,
    w_ref: float = 1.0,
    w_collision: float = 2.0,
    d0: float = 0.35,
    eta: float = 4.0,
    hit_penalty: float = 80.0,
    use_footprint: bool = False,
    robot_length: float = 0.8,
    robot_width: float = 0.5,
) -> CompositeCost:
    """Human-ref MSE + collision APF."""
    return CompositeCost(
        [
            (RefMseCost(), w_ref),
            (
                CollisionPotentialCost(
                    resolution=resolution,
                    d0=d0,
                    eta=eta,
                    hit_penalty=hit_penalty,
                    use_footprint=use_footprint,
                    robot_length=robot_length,
                    robot_width=robot_width,
                ),
                w_collision,
            ),
        ]
    )
