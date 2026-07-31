#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################

"""Occupancy map I/O.

Map package layout on disk (directory or .npz):
  occupancy : (H, W) uint8, 0=free, 1=occupied  (row 0 is +y / north)
  resolution: meters per cell
  origin_xy : world (x, y) of cell (0, 0) center  [bottom-left in world]
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np


@dataclass
class OccupancyMap:
    """World-frame occupancy grid."""

    occupancy: np.ndarray  # (H, W) uint8, 0 free / 1 occupied
    resolution: float  # m / cell
    origin_xy: tuple[float, float]  # world xy of cell (0, 0) center

    def __post_init__(self) -> None:
        self.occupancy = np.asarray(self.occupancy, dtype=np.uint8)
        if self.occupancy.ndim != 2:
            raise ValueError("occupancy must be 2-D")
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")

    @property
    def height(self) -> int:
        return int(self.occupancy.shape[0])

    @property
    def width(self) -> int:
        return int(self.occupancy.shape[1])

    @property
    def size_m(self) -> tuple[float, float]:
        """(size_x, size_y) in meters."""
        return self.width * self.resolution, self.height * self.resolution

    def world_to_grid(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert world (x, y) to fractional grid indices (col, row)."""
        ox, oy = self.origin_xy
        col = (x - ox) / self.resolution
        row = (y - oy) / self.resolution
        return col, row

    def grid_to_world(self, col: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ox, oy = self.origin_xy
        x = ox + col * self.resolution
        y = oy + row * self.resolution
        return x, y

    def sample(self, x: np.ndarray, y: np.ndarray, out_of_bounds: int = 1) -> np.ndarray:
        """Nearest-neighbor sample; OOB treated as occupied by default."""
        col, row = self.world_to_grid(x, y)
        ci = np.rint(col).astype(np.int64)
        ri = np.rint(row).astype(np.int64)
        valid = (ci >= 0) & (ci < self.width) & (ri >= 0) & (ri < self.height)
        out = np.full(x.shape, out_of_bounds, dtype=np.uint8)
        out[valid] = self.occupancy[ri[valid], ci[valid]]
        return out


def save_map(path: Union[str, Path], occ_map: OccupancyMap) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    np.savez_compressed(
        path,
        occupancy=occ_map.occupancy.astype(np.uint8),
        resolution=np.float64(occ_map.resolution),
        origin_xy=np.asarray(occ_map.origin_xy, dtype=np.float64),
    )
    return path


def load_map(path: Union[str, Path]) -> OccupancyMap:
    path = Path(path)
    if path.is_dir():
        candidates = sorted(path.glob("*.npz"))
        if not candidates:
            raise FileNotFoundError(f"no .npz map in {path}")
        path = candidates[0]
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    data = np.load(path)
    origin = data["origin_xy"]
    return OccupancyMap(
        occupancy=data["occupancy"],
        resolution=float(data["resolution"]),
        origin_xy=(float(origin[0]), float(origin[1])),
    )
