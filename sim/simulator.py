#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################

"""Simulation environment: local occupancy state + multi-rate control/render."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch

from map.io import OccupancyMap, load_map
from sim.dynamics import omni_step, wrap_angle
from sim.gamepad import Gamepad, GamepadConfig
from sim.grid import extract_local_grid, inflate_occupancy, footprint_collision
from sim.renderer import Renderer
from sim.state import SimState

ALLOWED_K: tuple[int, ...] = (1, 2, 3, 5, 6, 10)
MAX_RENDER_HZ = 60.0


class Simulator:
    """Omni-chassis sim with ego occupancy observation.

    Control / render coupling
    -------------------------
    - ``render_hz`` <= 60
    - control rate = render_hz / k, ``k in {1,2,3,5,6,10}``
    - ``action_steps`` = round(render_hz)  — velocities covering 1 second
    - each ``step(action)`` takes shape ``(action_steps, 3)``, executes only the
      first ``k`` ticks; the remainder is a preview plan and is overwritten on
      the next control step.
    """

    def __init__(
        self,
        map_source: Union[str, Path, OccupancyMap],
        *,
        render_hz: float = 60.0,
        k: int = 2,
        inflate: bool = True,
        robot_length: float = 0.8,
        robot_width: float = 0.5,
        local_size: int = 201,
        local_resolution: Optional[float] = None,
        # executable chassis limits (action / dynamics)
        max_vx: float = 3.0,
        max_vy: float = 1.0,
        max_wz: float = 2.0,
        # joystick full-stick scales (human command); default = executable max
        joy_max_vx: Optional[float] = None,
        joy_max_vy: Optional[float] = None,
        joy_max_wz: Optional[float] = None,
        action_deadzone: float = 0.1,
        start_pose: Optional[Sequence[float]] = None,
        window_size: int = 720,
        device: Union[str, torch.device] = "cpu",
        headless: bool = False,
        gamepad: Optional[GamepadConfig] = None,
        gamepad_poll_hz: float = 100.0,
    ) -> None:
        if k not in ALLOWED_K:
            raise ValueError(f"k must be one of {ALLOWED_K}, got {k}")
        if render_hz <= 0 or render_hz > MAX_RENDER_HZ:
            raise ValueError(f"render_hz must be in (0, {MAX_RENDER_HZ}], got {render_hz}")

        self.device = torch.device(device)
        self.render_hz = float(render_hz)
        self.k = int(k)
        self.control_hz = self.render_hz / self.k
        self.dt = 1.0 / self.render_hz
        # velocities spanning 1.0 s at render rate; tail is overwritten next control
        self.action_steps = max(self.k, int(round(self.render_hz)))
        self.inflate = bool(inflate)

        self.robot_length = float(robot_length)
        self.robot_width = float(robot_width)
        # circle approx for grid inflation: half the smaller side (not circumradius)
        self.robot_radius = 0.5 * float(min(robot_length, robot_width))

        self.max_vx = float(max_vx)
        self.max_vy = float(max_vy)
        self.max_wz = float(max_wz)
        self.joy_max_vx = float(max_vx if joy_max_vx is None else joy_max_vx)
        self.joy_max_vy = float(max_vy if joy_max_vy is None else joy_max_vy)
        self.joy_max_wz = float(max_wz if joy_max_wz is None else joy_max_wz)
        self.action_deadzone = float(action_deadzone)

        if isinstance(map_source, OccupancyMap):
            self.world_map = map_source
        else:
            self.world_map = load_map(map_source)

        self.local_size = int(local_size)
        self.local_resolution = (
            float(local_resolution)
            if local_resolution is not None
            else float(self.world_map.resolution)
        )
        self.local_extent_m = self.local_size * self.local_resolution

        self._inflated: Optional[np.ndarray] = None
        if self.inflate:
            self._inflated = inflate_occupancy(
                self.world_map.occupancy,
                self.robot_radius,
                self.world_map.resolution,
            )

        if start_pose is None:
            start_pose = (0.0, 0.0, 0.0)
        self.pose = torch.tensor(start_pose, dtype=torch.float32, device=self.device)
        self.velocity = torch.zeros(3, dtype=torch.float32, device=self.device)
        self.joystick = torch.zeros(3, dtype=torch.float32, device=self.device)
        self.collision = False
        self._joy_lock = threading.Lock()

        self.headless = bool(headless)
        self.renderer: Optional[Renderer] = None
        if not self.headless:
            self.renderer = Renderer(
                window_size=window_size,
                robot_length=robot_length,
                robot_width=robot_width,
                local_extent_m=self.local_extent_m,
            )

        self._frame = 0
        self.running = True

        self._gamepad: Optional[Gamepad] = None
        self._joy_stop = threading.Event()
        self._joy_thread: Optional[threading.Thread] = None
        if gamepad is not None and not self.headless:
            self._start_gamepad(gamepad, poll_hz=gamepad_poll_hz)

    # ------------------------------------------------------------------ API
    def reset(self, pose: Optional[Sequence[float]] = None) -> SimState:
        if pose is not None:
            self.pose = torch.tensor(pose, dtype=torch.float32, device=self.device)
        else:
            self.pose = torch.zeros(3, dtype=torch.float32, device=self.device)
        self.velocity = torch.zeros(3, dtype=torch.float32, device=self.device)
        with self._joy_lock:
            self.joystick = torch.zeros(3, dtype=torch.float32, device=self.device)
        self.collision = self._check_collision()
        self._frame = 0
        self.running = True
        return self.get_state()

    def get_state(self) -> SimState:
        grid = self._local_grid(inflate=self.inflate)
        with self._joy_lock:
            joy = self.joystick.clone()
        return SimState(
            grid=torch.as_tensor(grid, dtype=torch.float32, device=self.device),
            joystick=joy,
            velocity=self.velocity.clone(),
            collision=bool(self.collision),
        )

    def set_joystick(self, cmd: Optional[torch.Tensor | Sequence[float]]) -> None:
        """Update held joystick. ``None`` / empty keeps previous command."""
        if cmd is None:
            return
        if isinstance(cmd, torch.Tensor) and cmd.numel() == 0:
            return
        t = torch.as_tensor(cmd, dtype=torch.float32, device=self.device).reshape(3)
        clipped = self._clip_joystick(t)
        with self._joy_lock:
            self.joystick = clipped

    def step(
        self,
        action: torch.Tensor,
        *,
        render: bool = True,
        joystick: Optional[torch.Tensor | Sequence[float]] = None,
    ) -> SimState:
        """Accept a 1s velocity plan ``(action_steps, 3)``; execute only the first ``k``.

        Later entries are for preview / MPC horizon and get overwritten next call.
        """
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        if action.ndim == 1:
            action = action.unsqueeze(0)
        if action.shape != (self.action_steps, 3):
            raise ValueError(
                f"action must have shape ({self.action_steps}, 3), got {tuple(action.shape)}"
            )

        if joystick is not None:
            self.set_joystick(joystick)

        # 1s preview trajectories in body frame (stable within this control period)
        action_body_pts = self._world_to_body_xy(self._rollout_action_world(action))
        with self._joy_lock:
            joy = self.joystick.clone()
        joy_plan = joy.view(1, 3).expand(self.action_steps, 3).contiguous()
        joy_body_pts = self._world_to_body_xy(self._rollout_action_world(joy_plan))

        for i in range(self.k):
            if not self.headless and self.renderer is not None:
                if self.renderer.poll_quit():
                    self.running = False
                    break

            cmd = self._clip_velocity(action[i])
            self.velocity = cmd
            self.pose = omni_step(self.pose, self.velocity, self.dt)
            self.pose[2] = wrap_angle(self.pose[2])
            self.collision = self._check_collision()
            self._frame += 1

            if render and self.renderer is not None:
                state = self.get_state()
                self.renderer.draw(
                    self._local_grid(inflate=False, snap=True),
                    velocity=state.velocity,
                    joystick=state.joystick,
                    collision=state.collision,
                    action_points=action_body_pts,
                    joy_points=joy_body_pts,
                    info_lines=[
                        f"render {self.render_hz:.0f} Hz | control {self.control_hz:.1f} Hz (k={self.k})",
                        f"action 1s={self.action_steps} | inflate={'on' if self.inflate else 'off'} | "
                        f"collision={state.collision} | frame={self._frame}",
                    ],
                )
                self.renderer.tick(self.render_hz)

        return self.get_state()

    def close(self) -> None:
        self._stop_gamepad()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    # ----------------------------------------------------------------- gamepad
    def _start_gamepad(self, config: GamepadConfig, *, poll_hz: float) -> None:
        self._gamepad = Gamepad(
            config,
            max_vx=self.joy_max_vx,
            max_vy=self.joy_max_vy,
            max_wz=self.joy_max_wz,
            device=self.device,
        )
        self._joy_stop.clear()
        period = 1.0 / max(float(poll_hz), 1.0)

        def _loop() -> None:
            assert self._gamepad is not None
            while not self._joy_stop.is_set():
                t0 = time.perf_counter()
                # pump=False: main/render thread owns pygame.event
                self.set_joystick(self._gamepad.read(pump=False))
                dt = time.perf_counter() - t0
                self._joy_stop.wait(timeout=max(0.0, period - dt))

        self._joy_thread = threading.Thread(
            target=_loop, name="sim-gamepad", daemon=True
        )
        self._joy_thread.start()

    def _stop_gamepad(self) -> None:
        self._joy_stop.set()
        if self._joy_thread is not None:
            self._joy_thread.join(timeout=1.0)
            self._joy_thread = None
        if self._gamepad is not None:
            self._gamepad.close()
            self._gamepad = None

    # ----------------------------------------------------------------- helpers
    def _clip_joystick(self, v: torch.Tensor) -> torch.Tensor:
        out = v.clone()
        out[..., 0] = out[..., 0].clamp(-self.joy_max_vx, self.joy_max_vx)
        out[..., 1] = out[..., 1].clamp(-self.joy_max_vy, self.joy_max_vy)
        out[..., 2] = out[..., 2].clamp(-self.joy_max_wz, self.joy_max_wz)
        return out

    def _clip_velocity(self, v: torch.Tensor) -> torch.Tensor:
        """Clip executable body velocity (action / dynamics) and apply deadzone."""
        out = v.clone()
        out[..., 0] = out[..., 0].clamp(-self.max_vx, self.max_vx)
        out[..., 1] = out[..., 1].clamp(-self.max_vy, self.max_vy)
        out[..., 2] = out[..., 2].clamp(-self.max_wz, self.max_wz)
        dz = self.action_deadzone
        if dz > 0:
            out = torch.where(out.abs() < dz, torch.zeros_like(out), out)
        return out

    def _local_grid(self, *, inflate: Optional[bool] = None, snap: bool = False) -> np.ndarray:
        use_inflate = self.inflate if inflate is None else bool(inflate)
        pose_np = self.pose.detach().cpu().numpy().copy()
        if snap:
            # snap pose used for display so nearest-neighbor ego crop does not shimmer
            res = self.local_resolution
            pose_np[0] = np.round(pose_np[0] / res) * res
            pose_np[1] = np.round(pose_np[1] / res) * res
            dth = np.deg2rad(2.0)
            pose_np[2] = np.round(pose_np[2] / dth) * dth
        return extract_local_grid(
            self.world_map,
            pose_np,
            grid_size=self.local_size,
            resolution=self.local_resolution,
            inflated=self._inflated if use_inflate else None,
        )

    def _check_collision(self) -> bool:
        pose_np = self.pose.detach().cpu().numpy()
        return footprint_collision(
            self.world_map,
            pose_np,
            self.robot_length,
            self.robot_width,
        )

    def _rollout_action_world(
        self, action: torch.Tensor, *, dt: Optional[float] = None
    ) -> torch.Tensor:
        """Integrate ``action`` (k,3) from current pose → (k, 2) world xy after each tick."""
        step_dt = self.dt if dt is None else float(dt)
        pose = self.pose.clone()
        pts = []
        for i in range(action.shape[0]):
            pose = omni_step(pose, self._clip_velocity(action[i]), step_dt)
            pose[2] = wrap_angle(pose[2])
            pts.append(pose[:2].clone())
        return torch.stack(pts, dim=0)

    def _world_to_body_xy(self, world_xy: torch.Tensor) -> torch.Tensor:
        """(N,2) world → (N,2) body [forward, left] relative to current pose."""
        x, y, theta = self.pose[0], self.pose[1], self.pose[2]
        dx = world_xy[:, 0] - x
        dy = world_xy[:, 1] - y
        c, s = torch.cos(theta), torch.sin(theta)
        fwd = dx * c + dy * s
        left = -dx * s + dy * c
        return torch.stack([fwd, left], dim=-1)
