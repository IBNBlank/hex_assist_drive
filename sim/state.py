#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SimState:
    """Ego-centric observation for assistive control.

    - grid: (H, W) occupancy (optionally radius-inflated), chassis-centered, heading up
    - joystick: (3,) last held human command [vx, vy, wz] in body frame
    - velocity: (3,) current body-frame velocity [vx, vy, wz]
    - collision: True if the rectangular body overlaps occupied / OOB cells

    Visualization draws the raw (non-inflated) local grid; ``grid`` may still be inflated.
    """

    grid: torch.Tensor
    joystick: torch.Tensor
    velocity: torch.Tensor
    collision: bool

    def as_tuple(self):
        return self.grid, self.joystick, self.velocity, self.collision
