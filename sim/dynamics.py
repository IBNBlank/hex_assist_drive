#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################

"""Omnidirectional chassis dynamics (body-frame velocity -> world pose)."""

from __future__ import annotations

import torch


def omni_step(
    pose: torch.Tensor,
    velocity: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Integrate one step.

    pose: (..., 3) [x, y, theta] world
    velocity: (..., 3) [vx, vy, wz] body frame (x forward, y left)
    """
    x, y, theta = pose[..., 0], pose[..., 1], pose[..., 2]
    vx, vy, wz = velocity[..., 0], velocity[..., 1], velocity[..., 2]
    c, s = torch.cos(theta), torch.sin(theta)
    dx = (vx * c - vy * s) * dt
    dy = (vx * s + vy * c) * dt
    dtheta = wz * dt
    return torch.stack([x + dx, y + dy, theta + dtheta], dim=-1)


def wrap_angle(theta: torch.Tensor) -> torch.Tensor:
    return (theta + torch.pi) % (2 * torch.pi) - torch.pi
