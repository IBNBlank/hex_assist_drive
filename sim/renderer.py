#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################

"""Pygame visualization: local occupancy + green body rectangle."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pygame
import torch


class Renderer:
    def __init__(
        self,
        window_size: int = 720,
        robot_length: float = 0.8,
        robot_width: float = 0.5,
        local_extent_m: float = 10.0,
        title: str = "hex_assist_drive",
    ) -> None:
        pygame.init()
        self.window_size = int(window_size)
        self.robot_length = float(robot_length)
        self.robot_width = float(robot_width)
        self.local_extent_m = float(local_extent_m)
        self.screen = pygame.display.set_mode((self.window_size, self.window_size))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("dejavusans", 16)

    @property
    def px_per_m(self) -> float:
        return self.window_size / self.local_extent_m

    def close(self) -> None:
        pygame.quit()

    def poll_quit(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return True
        return False

    def draw(
        self,
        grid: torch.Tensor | np.ndarray,
        velocity: Optional[torch.Tensor] = None,
        joystick: Optional[torch.Tensor] = None,
        collision: bool = False,
        action_points: Optional[torch.Tensor | np.ndarray] = None,
        joy_points: Optional[torch.Tensor | np.ndarray] = None,
        info_lines: Optional[list[str]] = None,
    ) -> None:
        g = grid.detach().cpu().numpy() if isinstance(grid, torch.Tensor) else np.asarray(grid)
        # white free / black occupied; row0 already = forward = screen top
        img = np.where(g > 0, 0, 255).astype(np.uint8)
        rgb = np.stack([img, img, img], axis=-1)
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        # scale with nearest neighbor — avoid blurry flicker on binary grids
        surf = pygame.transform.scale(surf, (self.window_size, self.window_size))
        self.screen.blit(surf, (0, 0))

        self._draw_robot(collision=collision)
        # joy first (under), action on top
        self._draw_traj(joy_points, color=(230, 120, 40), width=2)  # orange: human
        self._draw_traj(action_points, color=(30, 140, 230), width=2)  # blue: action
        lines = list(info_lines or [])
        if velocity is not None:
            v = velocity.detach().cpu().tolist()
            lines.append(f"vel  vx={v[0]:+.2f} vy={v[1]:+.2f} wz={v[2]:+.2f}")
        if joystick is not None:
            j = joystick.detach().cpu().tolist()
            lines.append(f"joy  vx={j[0]:+.2f} vy={j[1]:+.2f} wz={j[2]:+.2f}")
        lines.append("traj  orange=joy  blue=action")
        self._draw_hud(lines)
        pygame.display.flip()

    def tick(self, render_hz: float) -> None:
        self.clock.tick(render_hz)

    def _draw_robot(self, *, collision: bool = False) -> None:
        cx = cy = self.window_size / 2.0
        w_px = self.robot_width * self.px_per_m
        l_px = self.robot_length * self.px_per_m
        rect = pygame.Rect(0, 0, w_px, l_px)
        rect.center = (cx, cy)
        body = (200, 40, 40) if collision else (40, 180, 70)
        nose_c = (140, 20, 20) if collision else (20, 120, 40)
        pygame.draw.rect(self.screen, body, rect)
        nose = (cx, cy - l_px * 0.35)
        pygame.draw.circle(self.screen, nose_c, (int(nose[0]), int(nose[1])), 4)

    def _draw_traj(
        self,
        points: Optional[torch.Tensor | np.ndarray],
        *,
        color: tuple[int, int, int],
        width: int = 2,
    ) -> None:
        """``points``: (N, 2) body-frame [forward, left] meters; draw as a polyline."""
        if points is None:
            return
        if isinstance(points, torch.Tensor):
            pts = points.detach().cpu().numpy()
        else:
            pts = np.asarray(points)
        if pts.size == 0:
            return
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        cx = cy = self.window_size / 2.0
        screen_pts: list[tuple[int, int]] = []
        for fwd, left in pts:
            sx = int(round(cx - left * self.px_per_m))
            sy = int(round(cy - fwd * self.px_per_m))
            screen_pts.append((sx, sy))
        if len(screen_pts) >= 2:
            pygame.draw.lines(self.screen, color, False, screen_pts, width)
        elif len(screen_pts) == 1:
            pygame.draw.circle(self.screen, color, screen_pts[0], max(2, width))

    def _draw_hud(self, lines: list[str]) -> None:
        y = 8
        for text in lines:
            surf = self.font.render(text, True, (40, 180, 70))
            self.screen.blit(surf, (8, y))
            y += 18
