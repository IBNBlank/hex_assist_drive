#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################

"""Gamepad reader via pygame.joystick."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pygame
import torch


@dataclass
class GamepadConfig:
    index: int = 0
    deadzone: float = 0.12
    """Left stick axes (translation)."""
    axis_lx: int = 0
    axis_ly: int = 1
    """Right stick horizontal (yaw rate). Default 3 suits many Xbox pads (axis 2 = LT)."""
    axis_rx: int = 3


class Gamepad:
    """Left stick Y → vx; right stick X → wz. Joystick never commands vy (MPPI may)."""

    def __init__(
        self,
        config: GamepadConfig | None = None,
        *,
        max_vx: float = 1.5,
        max_vy: float = 1.0,
        max_wz: float = 1.5,
        device: torch.device | str = "cpu",
    ) -> None:
        self.cfg = config or GamepadConfig()
        self.max_vx = float(max_vx)
        self.max_wz = float(max_wz)
        self.device = torch.device(device)
        self._joy: Optional[pygame.joystick.Joystick] = None

        if not pygame.get_init():
            pygame.init()
        if not pygame.joystick.get_init():
            pygame.joystick.init()

        n = pygame.joystick.get_count()
        if n <= 0:
            raise RuntimeError("no gamepad detected; plug in a controller and retry")
        if self.cfg.index < 0 or self.cfg.index >= n:
            raise RuntimeError(f"gamepad index {self.cfg.index} out of range [0, {n})")

        self._joy = pygame.joystick.Joystick(self.cfg.index)
        self._joy.init()
        print(
            f"[gamepad] using #{self.cfg.index} "
            f"'{self._joy.get_name()}' axes={self._joy.get_numaxes()}"
        )

    def close(self) -> None:
        self._joy = None

    def read(self, *, pump: bool = True) -> torch.Tensor:
        """Returns (3,) command [vx, 0, wz]; deadzone → 0 on that axis.

        ``pump=False`` when another thread (e.g. the render loop) already drains
        pygame events — avoid calling ``pygame.event.pump`` from two threads.
        """
        if pump:
            pygame.event.pump()
        assert self._joy is not None
        ly = self._axis(self.cfg.axis_ly)
        rx = self._axis(self.cfg.axis_rx)

        vx = -ly * self.max_vx
        wz = -rx * self.max_wz
        return torch.tensor([vx, 0.0, wz], dtype=torch.float32, device=self.device)

    def _axis(self, idx: int) -> float:
        assert self._joy is not None
        if idx < 0 or idx >= self._joy.get_numaxes():
            return 0.0
        v = float(self._joy.get_axis(idx))
        dz = self.cfg.deadzone
        if abs(v) < dz:
            return 0.0
        # rescale so past-deadzone spans full [-1, 1]
        sign = 1.0 if v > 0 else -1.0
        return sign * (abs(v) - dz) / (1.0 - dz)
