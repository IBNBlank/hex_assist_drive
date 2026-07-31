#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################
"""Assistive-drive demo: gamepad + MPPI + local occupancy sim."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
import tyro

from ctrl import MPPIController, default_assist_cost
from map.generate import MAPS_DIR, generate_all
from sim import Simulator
from sim.gamepad import GamepadConfig
from sim.state import SimState

KChoice = Literal[1, 2, 3, 5, 6, 10]


def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Args:
    """hex_assist_drive"""

    map: str = "maze"
    """Map name under map/maps/ (e.g. obstacles, maze, room, corridor)."""
    render_hz: float = 60.0
    """Render rate (Hz), max 60."""
    k: KChoice = 6
    """Control is render_hz / k; each step executes k ticks of a 1s action plan."""
    inflate: bool = True
    """Inflate occupancy by robot radius for the state grid."""
    headless: bool = False
    device: str = field(default_factory=_default_device)
    """Torch device; defaults to cuda when available."""
    num_samples: int = 8192
    """MPPI trajectory samples."""
    steps: int = 0
    """Max control steps; 0 = run forever."""

    # velocity limits
    max_vx: float = 4.0
    """Executable body vx max (m/s)."""
    max_vy: float = 1.0
    """Executable body vy max (m/s)."""
    max_wz: float = 2.0
    """Executable body wz max (rad/s)."""
    joy_max_vx: float = 2.0
    """Gamepad full-stick vx scale (m/s)."""
    joy_max_vy: float = 0.0
    """Gamepad full-stick vy scale (m/s); 0 = stick never commands vy."""
    joy_max_wz: float = 1.0
    """Gamepad full-stick wz scale (rad/s)."""

    # gamepad
    joy_index: int = 0
    deadzone: float = 0.12
    axis_lx: int = 0
    """Left stick X axis index."""
    axis_ly: int = 1
    """Left stick Y axis index."""
    axis_rx: int = 3
    """Right stick X axis index (yaw). Use 2 if your pad maps RX there."""


def resolve_map(name: str) -> Path:
    """Resolve a short map name to ``map/maps/<name>.npz``."""
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem  # allow "obstacles" or "obstacles.npz"
    path = MAPS_DIR / f"{stem}.npz"
    if not path.exists():
        generate_all(MAPS_DIR)
    if not path.exists():
        available = sorted(p.stem for p in MAPS_DIR.glob("*.npz"))
        raise FileNotFoundError(
            f"map {stem!r} not found in {MAPS_DIR}; available: {available}"
        )
    return path


def _clone_state(state: SimState) -> SimState:
    """Detach a snapshot for the MPPI worker thread."""
    return SimState(
        grid=state.grid.detach().clone(),
        joystick=state.joystick.detach().clone(),
        velocity=state.velocity.detach().clone(),
        collision=bool(state.collision),
    )


def main(args: Args) -> None:
    map_path = resolve_map(args.map)
    print(f"[map] {map_path.name}")

    joy_cfg = None if args.headless else GamepadConfig(
        index=args.joy_index,
        deadzone=args.deadzone,
        axis_lx=args.axis_lx,
        axis_ly=args.axis_ly,
        axis_rx=args.axis_rx,
    )

    sim = Simulator(
        map_path,
        render_hz=args.render_hz,
        k=args.k,
        inflate=args.inflate,
        device=args.device,
        headless=args.headless,
        gamepad=joy_cfg,
        max_vx=args.max_vx,
        max_vy=args.max_vy,
        max_wz=args.max_wz,
        joy_max_vx=args.joy_max_vx,
        joy_max_vy=args.joy_max_vy,
        joy_max_wz=args.joy_max_wz,
    )

    print(f"[device] {args.device} | MPPI samples={args.num_samples}")
    mppi = MPPIController(
        k=args.k,
        action_steps=sim.action_steps,
        num_samples=args.num_samples,
        temperature=0.4,
        noise_std=(sim.joy_max_vx, 0.5, sim.joy_max_wz),
        cost_fn=default_assist_cost(
            resolution=sim.local_resolution,
            w_ref=1.0,
            w_collision=2.0,
            d0=0.35,
            eta=4.0,
            hit_penalty=80.0,
            use_footprint=False,  # state grid already inflated → point-robot APF
            robot_length=sim.robot_length,
            robot_width=sim.robot_width,
        ),
        dt=sim.dt,
        max_vx=sim.max_vx,
        max_vy=sim.max_vy,
        max_wz=sim.max_wz,
        device=args.device,
    )

    state = sim.reset()
    # warm start: hold joystick for one period while first MPPI computes
    action = state.joystick.expand(sim.action_steps, -1).contiguous()
    pending: Future | None = None
    step_i = 0

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mppi") as pool:
        try:
            while sim.running:
                state = sim.get_state()
                snap = _clone_state(state)

                # overlap: compute next plan while this period's sim/render runs
                if pending is not None:
                    action = pending.result()
                pending = pool.submit(mppi.command, snap, snap.joystick)

                sim.step(action, render=not args.headless)

                step_i += 1
                if args.steps > 0 and step_i >= args.steps:
                    break
        finally:
            if pending is not None:
                pending.cancel()
            sim.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
