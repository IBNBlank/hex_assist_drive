#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################

"""Local occupancy crop: chassis-centered, heading-up."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from map.io import OccupancyMap


def inflate_occupancy(occupancy: np.ndarray, radius_m: float, resolution: float) -> np.ndarray:
    """Binary dilate obstacles by robot radius (disk structuring element)."""
    if radius_m <= 0:
        return occupancy.astype(np.uint8)
    r = max(1, int(np.ceil(radius_m / resolution)))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    kernel = (xx * xx + yy * yy) <= r * r
    inflated = ndimage.binary_dilation(occupancy.astype(bool), structure=kernel)
    return inflated.astype(np.uint8)


def footprint_collision(
    world_map: OccupancyMap,
    pose_xy_theta: np.ndarray,
    length: float,
    width: float,
    *,
    n_length: int = 5,
    n_width: int = 3,
) -> bool:
    """True if any sample on the body rectangle hits occupied / out-of-bounds."""
    x, y, theta = float(pose_xy_theta[0]), float(pose_xy_theta[1]), float(pose_xy_theta[2])
    hl, hw = 0.5 * length, 0.5 * width
    bx = np.linspace(-hl, hl, n_length)
    by = np.linspace(-hw, hw, n_width)
    bb_x, bb_y = np.meshgrid(bx, by, indexing="ij")
    c, s = np.cos(theta), np.sin(theta)
    wx = x + bb_x * c - bb_y * s
    wy = y + bb_x * s + bb_y * c
    hits = world_map.sample(wx, wy, out_of_bounds=1)
    return bool(np.any(hits > 0))


def extract_local_grid(
    world_map: OccupancyMap,
    pose_xy_theta: np.ndarray,
    grid_size: int,
    resolution: float,
    inflated: np.ndarray | None = None,
) -> np.ndarray:
    """Sample a square local grid.

    Output layout (H=W=grid_size):
      - center cell = chassis
      - row decreases toward vehicle forward (row 0 is forward / "up")
      - col increases toward vehicle left
    so that when drawn with pygame (row0 at top), heading points up.

    Body frame: x forward, y left.
    """
    source = inflated if inflated is not None else world_map.occupancy
    src = OccupancyMap(source, world_map.resolution, world_map.origin_xy)

    half = (grid_size - 1) / 2.0
    rows = np.arange(grid_size, dtype=np.float64)
    cols = np.arange(grid_size, dtype=np.float64)
    body_x = (half - rows) * resolution
    body_y = (half - cols) * resolution
    bx, by = np.meshgrid(body_x, body_y, indexing="ij")

    x, y, theta = float(pose_xy_theta[0]), float(pose_xy_theta[1]), float(pose_xy_theta[2])
    c, s = np.cos(theta), np.sin(theta)
    wx = x + bx * c - by * s
    wy = y + bx * s + by * c
    return src.sample(wx, wy, out_of_bounds=1)
