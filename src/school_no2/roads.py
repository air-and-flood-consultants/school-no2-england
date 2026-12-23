"""How much main road is near a point, and how close?

Main roads are held as short straight pieces. For each point and each kind of road we add up the road length around it, giving
each metre a weight that fades with distance: exp(-distance / scale) / scale. With a 15 m scale only the road next to the
building counts; with 100 m the surrounding streets do too.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

KINDS = ("motorway", "a_dual", "a_single", "b_road")
SCALES = (15, 40, 100)
REACH = 500.0  # metres; at the longest scale a road further away than this adds under 1%
STEP = 5.0  # roads are sampled every 5 m
TILE = 5000.0


class Roads:
    """Lines as a run of vertices. ``first`` is where each line starts in ``xy``; ``kind`` and ``value`` are per line."""

    def __init__(self, xy, first, kind=None, value=None):
        self.xy = np.asarray(xy, dtype=np.float64)
        self.first = np.asarray(first, dtype=np.int64)
        n = len(self.first)
        self.kind = np.zeros(n, dtype=np.int8) if kind is None else np.asarray(kind)
        self.value = np.zeros(n) if value is None else np.asarray(value, dtype=float)
        start = np.ones(len(self.xy), dtype=bool)
        start[:] = False
        start[self.first] = True
        self.line = np.cumsum(start) - 1
        a = np.flatnonzero(~start) - 1  # every vertex but the last of its line begins a piece
        self.p, self.q, self.piece_line = self.xy[a], self.xy[a + 1], self.line[a]
        order = np.argsort(np.minimum(self.p[:, 1], self.q[:, 1]), kind="stable")  # south to north, so a search can skip most
        self.p, self.q, self.piece_line = self.p[order], self.q[order], self.piece_line[order]
        self.lo, self.hi = np.minimum(self.p, self.q), np.maximum(self.p, self.q)
        self.tallest = float((self.hi[:, 1] - self.lo[:, 1]).max(initial=0))

    @classmethod
    def load(cls, path: Path) -> "Roads":
        z = np.load(path)
        return cls(np.cumsum(z["steps"].astype(np.int64), axis=0), z["first"], z["kind"], z["value"])

    def save(self, path: Path) -> None:
        r = np.round(self.xy).astype(np.int64)
        steps = np.diff(r, axis=0, prepend=np.zeros((1, 2), dtype=np.int64)).astype(np.int32)
        np.savez_compressed(path, steps=steps, first=self.first.astype(np.int32), kind=self.kind, value=self.value.astype(np.float32))

    def near(self, points, reach):
        """Pieces whose bounding box comes within ``reach`` of the points' bounding box."""
        lo, hi = points.min(axis=0) - reach, points.max(axis=0) + reach
        a, b = np.searchsorted(self.lo[:, 1], [lo[1] - self.tallest, hi[1]])
        band = slice(a, b + 1)
        ok = (self.hi[band, 0] >= lo[0]) & (self.lo[band, 0] <= hi[0]) & (self.hi[band, 1] >= lo[1]) & (self.lo[band, 1] <= hi[1])
        return a + np.flatnonzero(ok)


def _tiles(points):
    cell = np.floor(points / TILE).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    order = np.argsort(inv.ravel(), kind="stable")
    cuts = np.flatnonzero(np.diff(inv.ravel()[order])) + 1
    return np.split(order, cuts)


def road_weight(roads: Roads, points, times=None) -> np.ndarray:
    """Weighted road length around each point: one row per point, one column per (kind, scale), in the order of FEATURES.

    ``times`` is one number per line, such as its traffic, that every metre of the line is multiplied by.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    out = np.zeros((len(points), len(KINDS), len(SCALES)))
    for idx in _tiles(points):
        pts = points[idx]
        i = roads.near(pts, REACH)
        if not len(i):
            continue
        p, q = roads.p[i], roads.q[i]
        length = np.hypot(*(q - p).T)
        n = np.maximum(1, np.ceil(length / STEP).astype(int))
        rep = np.repeat(np.arange(len(i)), n)
        k = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
        spots = p[rep] + (q - p)[rep] * ((k + 0.5) / n[rep])[:, None]
        w, kind = (length / n)[rep], roads.kind[roads.piece_line[i]][rep]
        if times is not None:
            w = w * np.asarray(times, dtype=float)[roads.piece_line[i]][rep]
        hits = cKDTree(spots).query_ball_point(pts, REACH)
        count = np.array([len(h) for h in hits])
        if not count.sum():
            continue
        j = np.concatenate([np.asarray(h, dtype=np.int64) for h in hits if len(h)])
        row = np.repeat(np.arange(len(pts)), count)
        d = np.hypot(*(spots[j] - pts[row]).T)
        for s, scale in enumerate(SCALES):
            v = w[j] * np.exp(-d / scale) / scale
            flat = np.bincount(row * len(KINDS) + kind[j], v, len(pts) * len(KINDS))
            out[idx, :, s] = flat.reshape(len(pts), len(KINDS))
    return out.reshape(len(points), -1)


def nearest(roads: Roads, points, reach=1000.0):
    """Distance to the nearest line, which line it is, and the closest spot on it. Nothing within reach: inf, -1, nan."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    dist, line, spot = np.full(len(points), np.inf), np.full(len(points), -1), np.full((len(points), 2), np.nan)
    for idx in _tiles(points):
        i = roads.near(points[idx], reach)
        if not len(i):
            continue
        p, v = roads.p[i], roads.q[i] - roads.p[i]
        vv = np.maximum((v**2).sum(axis=1), 1e-9)
        for a in range(0, len(idx), 256):
            part = idx[a : a + 256]
            rel = points[part][:, None, :] - p[None]
            t = np.clip((rel * v).sum(axis=2) / vv, 0, 1)
            foot = p + t[..., None] * v
            d = np.hypot(*np.moveaxis(points[part][:, None, :] - foot, 2, 0))
            b = d.argmin(axis=1)
            m = d[np.arange(len(part)), b]
            ok = m <= reach
            dist[part[ok]], line[part[ok]] = m[ok], roads.piece_line[i[b[ok]]]
            spot[part[ok]] = foot[np.flatnonzero(ok), b[ok]]
    return dist, line, spot
