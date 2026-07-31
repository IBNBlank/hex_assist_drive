#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################

"""Procedural occupancy-map generators."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from .io import OccupancyMap, save_map

MAPS_DIR = Path(__file__).resolve().parent / "maps"


def _empty(h: int, w: int, wall: int = 2) -> np.ndarray:
    grid = np.zeros((h, w), dtype=np.uint8)
    if wall > 0:
        grid[:wall, :] = 1
        grid[-wall:, :] = 1
        grid[:, :wall] = 1
        grid[:, -wall:] = 1
    return grid


def _add_rect(grid: np.ndarray, r0: int, c0: int, rh: int, cw: int) -> None:
    r1, c1 = r0 + rh, c0 + cw
    grid[max(0, r0) : min(grid.shape[0], r1), max(0, c0) : min(grid.shape[1], c1)] = 1


def make_room(
    size_m: float = 20.0,
    resolution: float = 0.05,
    wall_m: float = 0.3,
) -> OccupancyMap:
    n = int(round(size_m / resolution))
    wall = max(1, int(round(wall_m / resolution)))
    grid = _empty(n, n, wall=wall)
    origin = (-size_m / 2 + resolution / 2, -size_m / 2 + resolution / 2)
    return OccupancyMap(grid, resolution, origin)


def make_corridor(
    length_m: float = 30.0,
    width_m: float = 12.0,
    corridor_w_m: float = 3.0,
    resolution: float = 0.05,
) -> OccupancyMap:
    h = int(round(width_m / resolution))
    w = int(round(length_m / resolution))
    grid = np.ones((h, w), dtype=np.uint8)
    cy = h // 2
    half = max(1, int(round(corridor_w_m / (2 * resolution))))
    grid[cy - half : cy + half + 1, :] = 0
    # side alcoves along the corridor
    pocket = int(round(2.0 / resolution))
    for cx in (w // 4, w // 2, 3 * w // 4):
        grid[cy - half - pocket : cy + half + 1, cx - pocket : cx + pocket] = 0
        grid[cy - half : cy + half + pocket + 1, cx + w // 8 - pocket : cx + w // 8 + pocket] = 0
    origin = (-length_m / 2 + resolution / 2, -width_m / 2 + resolution / 2)
    return OccupancyMap(grid, resolution, origin)


def make_obstacles(
    size_m: float = 20.0,
    resolution: float = 0.05,
    n_boxes: int = 12,
    seed: int = 0,
) -> OccupancyMap:
    rng = np.random.default_rng(seed)
    n = int(round(size_m / resolution))
    wall = max(1, int(round(0.3 / resolution)))
    grid = _empty(n, n, wall=wall)
    for _ in range(n_boxes):
        bw = int(rng.integers(int(0.6 / resolution), int(2.5 / resolution)))
        bh = int(rng.integers(int(0.6 / resolution), int(2.5 / resolution)))
        c0 = int(rng.integers(wall + 2, n - bw - wall - 2))
        r0 = int(rng.integers(wall + 2, n - bh - wall - 2))
        # keep center spawn clear
        cx, cy = c0 + bw / 2, r0 + bh / 2
        if abs(cx - n / 2) < 1.5 / resolution and abs(cy - n / 2) < 1.5 / resolution:
            continue
        _add_rect(grid, r0, c0, bh, bw)
    origin = (-size_m / 2 + resolution / 2, -size_m / 2 + resolution / 2)
    return OccupancyMap(grid, resolution, origin)


def make_maze(
    size_m: float = 20.0,
    resolution: float = 0.05,
    cell_m: float = 2.0,
    seed: int = 1,
) -> OccupancyMap:
    """Simple recursive-backtracker maze on a coarse cell grid, rasterized."""
    rng = np.random.default_rng(seed)
    cells = max(3, int(round(size_m / cell_m)))
    if cells % 2 == 0:
        cells += 1
    # cell occupancy: 1 wall, 0 passage; odd indices are passages
    maze = np.ones((cells, cells), dtype=np.uint8)
    stack = [(1, 1)]
    maze[1, 1] = 0
    dirs = ((0, 2), (0, -2), (2, 0), (-2, 0))
    while stack:
        r, c = stack[-1]
        neighbors = []
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 1 <= nr < cells - 1 and 1 <= nc < cells - 1 and maze[nr, nc] == 1:
                neighbors.append((nr, nc, dr, dc))
        if not neighbors:
            stack.pop()
            continue
        nr, nc, dr, dc = neighbors[int(rng.integers(0, len(neighbors)))]
        maze[r + dr // 2, c + dc // 2] = 0
        maze[nr, nc] = 0
        stack.append((nr, nc))

    scale = max(1, int(round(cell_m / resolution)))
    grid = np.repeat(np.repeat(maze, scale, axis=0), scale, axis=1)
    # center-crop / pad to exact size
    n = int(round(size_m / resolution))
    out = np.ones((n, n), dtype=np.uint8)
    h, w = grid.shape
    r0 = max(0, (h - n) // 2)
    c0 = max(0, (w - n) // 2)
    src = grid[r0 : r0 + n, c0 : c0 + n]
    out[: src.shape[0], : src.shape[1]] = src
    # clear a spawn disk at center
    yy, xx = np.ogrid[:n, :n]
    clear_r = int(1.2 / resolution)
    out[(yy - n / 2) ** 2 + (xx - n / 2) ** 2 <= clear_r**2] = 0
    origin = (-size_m / 2 + resolution / 2, -size_m / 2 + resolution / 2)
    return OccupancyMap(out, resolution, origin)


PRESETS: dict[str, Callable[..., OccupancyMap]] = {
    "room": make_room,
    "corridor": make_corridor,
    "obstacles": make_obstacles,
    "maze": make_maze,
}


def list_presets() -> list[str]:
    return sorted(PRESETS.keys())


def generate_map(name: str, **kwargs) -> OccupancyMap:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}, choose from {list_presets()}")
    return PRESETS[name](**kwargs)


def export_preview_png(occ_map: OccupancyMap, path: Path) -> None:
    """White=free, black=occupied (row 0 drawn at top for image preview)."""
    img = (1 - occ_map.occupancy) * 255
    # flip so +y is up visually when opening the PNG
    Image.fromarray(img[::-1].astype(np.uint8), mode="L").save(path)


def generate_all(
    out_dir: Optional[Path] = None,
    resolution: float = 0.05,
) -> list[Path]:
    out_dir = Path(out_dir) if out_dir is not None else MAPS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "room": dict(size_m=20.0, resolution=resolution),
        "corridor": dict(resolution=resolution),
        "obstacles": dict(size_m=20.0, resolution=resolution, seed=0),
        "maze": dict(size_m=20.0, resolution=resolution, seed=1),
    }
    paths: list[Path] = []
    for name, kwargs in specs.items():
        occ = generate_map(name, **kwargs)
        npz = save_map(out_dir / name, occ)
        export_preview_png(occ, out_dir / f"{name}.png")
        paths.append(npz)
    return paths


if __name__ == "__main__":
    for p in generate_all():
        print(f"wrote {p}")
