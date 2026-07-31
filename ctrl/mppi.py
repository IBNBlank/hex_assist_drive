#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################

"""Model Predictive Path Integral (MPPI) controller."""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch

from ctrl.cost import CostFunction, ZeroCost
from sim.dynamics import omni_step
from sim.state import SimState


class MPPIController:
    """Sampling-based MPC over body-frame velocities.

    Action / frame
    --------------
    - Plan shape ``(T, 3)`` with ``T = action_steps`` (~1 s of render ticks).
    - Rollout **always starts at pose (0,0,0)** (ego / body frame). Local grid
      in ``state`` is already chassis-centered, so costs can use that directly.
    - Sim executes only the first ``k`` rows; the rest are overwritten next step.

    Sampling / combination (the ``T×3`` block)
    ------------------------------------------
    Not 180 independent scalars. Each of ``N`` samples is one **whole** plan:

        ε_i ~ N(0, diag(σ_vx, σ_vy, σ_wz))   shape (T, 3)
        V_i = clip(U + ε_i)                  shape (T, 3)

    Score each trajectory with ``cost_fn`` → ``c_i``, then

        w_i ∝ exp(-(c_i - min c) / λ)
        U ← Σ_i w_i V_i                      # element-wise over (T, 3)
    """

    def __init__(
        self,
        *,
        k: int = 2,
        action_steps: int = 60,
        num_samples: int = 64,
        temperature: float = 0.5,
        noise_std: Sequence[float] = (0.4, 0.3, 0.4),
        cost_fn: Optional[CostFunction] = None,
        dt: float = 1.0 / 60.0,
        max_vx: float = 1.5,
        max_vy: float = 1.0,
        max_wz: float = 1.5,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.k = int(k)
        self.action_steps = int(action_steps)
        if self.action_steps < self.k:
            raise ValueError("action_steps must be >= k")
        self.num_samples = int(num_samples)
        self.temperature = float(temperature)
        self.dt = float(dt)
        self.device = torch.device(device)
        self.cost_fn: CostFunction = cost_fn if cost_fn is not None else ZeroCost()

        std = torch.tensor(noise_std, dtype=torch.float32, device=self.device)
        if std.numel() != 3:
            raise ValueError("noise_std must have 3 elements [vx, vy, wz]")
        self.noise_std = std

        self.max_v = torch.tensor(
            [max_vx, max_vy, max_wz], dtype=torch.float32, device=self.device
        )

        # nominal 1s plan in body frame: (T, 3)
        self.U = torch.zeros(self.action_steps, 3, dtype=torch.float32, device=self.device)

    @property
    def steps(self) -> int:
        return self.action_steps

    def reset(self) -> None:
        self.U.zero_()

    def command(
        self,
        state: SimState,
        human_cmd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return a 1s plan ``(T, 3)``; warm-start ``U`` shifts by ``k`` afterward."""
        ref = human_cmd if human_cmd is not None else state.joystick
        ref = torch.as_tensor(ref, dtype=torch.float32, device=self.device).reshape(3)

        # soft pull nominal plan toward human intent (keep tracking responsive)
        self.U = 0.4 * self.U + 0.6 * ref.view(1, 3)

        N, T = self.num_samples, self.action_steps
        # --- sample N full plans around U ---
        # noise: (N, T, 3); each of vx/vy/wz has its own σ
        noise = torch.randn(N, T, 3, device=self.device) * self.noise_std.view(1, 1, 3)
        samples = self._clip(self.U.unsqueeze(0) + noise)  # (N, T, 3)

        # --- rollout from fixed origin (ego frame) ---
        pose0 = torch.zeros(3, dtype=torch.float32, device=self.device)
        states = self._rollout(pose0, samples)  # (N, T+1, 3)

        # --- weight by cost; combine whole trajectories ---
        costs = self.cost_fn(states, samples, state, human_cmd=ref)  # (N,)
        costs = costs - costs.min()
        weights = torch.exp(-costs / max(self.temperature, 1e-6))
        weights = weights / (weights.sum() + 1e-8)  # (N,)

        # U[t, d] = Σ_i w_i * samples[i, t, d]
        self.U = self._clip((weights.view(N, 1, 1) * samples).sum(dim=0))

        action = self.U.clone()
        self._shift(self.k)
        return action

    def _rollout(self, pose0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """actions (N, T, 3) → poses (N, T+1, 3), always from pose0 (zeros)."""
        N, T, _ = actions.shape
        poses = torch.empty(N, T + 1, 3, dtype=torch.float32, device=self.device)
        poses[:, 0] = pose0.view(1, 3).expand(N, 3)
        p = poses[:, 0]
        for t in range(T):
            p = omni_step(p, actions[:, t], self.dt)
            poses[:, t + 1] = p
        return poses

    def _clip(self, v: torch.Tensor) -> torch.Tensor:
        return torch.max(torch.min(v, self.max_v), -self.max_v)

    def _shift(self, n: int) -> None:
        """Drop executed prefix; pad zeros (tail overwritten next command)."""
        n = int(n)
        if n <= 0:
            return
        if n >= self.action_steps:
            self.U.zero_()
            return
        self.U[:-n] = self.U[n:].clone()
        self.U[-n:].zero_()
