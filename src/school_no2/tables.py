"""Load the published tables, and turn any point in England into the model's inputs."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .model import RoadModel, modelled_road
from .roads import KINDS, SCALES, Roads, nearest, road_weight

YEAR = 2024
QUIET = 8.0  # ug/m3; below this background, ordinary A and B roads are taken to be quieter in proportion


@lru_cache(maxsize=1)
def folder() -> Path:
    here = Path(__file__).resolve()
    for d in (here.parent / "data", here.parents[2] / "data"):
        if (d / "background.npz").exists():
            return d
    raise FileNotFoundError("the data folder is missing; run scripts/build_data.py")


@lru_cache(maxsize=1)
def main_roads() -> Roads:
    return Roads.load(folder() / "main_roads.npz")


@lru_cache(maxsize=4)
def modelled_roads(year: int = YEAR) -> Roads:
    return Roads.load(folder() / f"modelled_roads_{year}.npz")


@lru_cache(maxsize=1)
def traffic_points() -> pd.DataFrame:
    """The Department for Transport's count points: road, position, and vehicles a day in both directions."""
    return pd.read_csv(folder() / "traffic_points.csv.gz")


@lru_cache(maxsize=1)
def road_counts() -> dict:
    """For each line of ``main_roads``: the row of its count point (-1 for none), whether that is borrowed from elsewhere on the road,
    its share, and whether the line is a slip road."""
    z = np.load(folder() / "road_counts.npz")
    return {"point": z["point"], "borrowed": z["borrowed"], "share": z["share"] / 2, "slip": z["slip"]}


def background(points, year: int = YEAR) -> np.ndarray:
    """Defra's modelled background NO2 in the 1 km square of each point (nan outside the map)."""
    grid = _grid(year)
    p = np.floor(np.atleast_2d(np.asarray(points, dtype=float)) / 1000).astype(int)
    ok = ((p >= 0) & (p < 700)).all(axis=1)
    out = np.full(len(p), np.nan)
    out[ok] = grid[p[ok, 1], p[ok, 0]]
    return out


@lru_cache(maxsize=1)
def _england():
    return np.load(folder() / "england.npz")["england"]


def in_england(points) -> np.ndarray:
    """Whether each point is in England, to the nearest 250 m."""
    p = np.nan_to_num(np.atleast_2d(np.asarray(points, dtype=float)), nan=-1, posinf=-1, neginf=-1)
    k = np.floor(np.clip(p, -1, 1e7) / 250).astype(int)
    grid = _england()
    ok = (k >= 0).all(axis=1) & (k[:, 1] < grid.shape[0]) & (k[:, 0] < grid.shape[1])
    out = np.zeros(len(p), bool)
    out[ok] = grid[k[ok, 1], k[ok, 0]]
    return out


@lru_cache(maxsize=4)
def _grid(year):
    return np.load(folder() / "background.npz")[f"y{year}"]


def inputs(points, year: int = YEAR):
    """The model's road measures and the background for each point."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    b = background(points, year)
    links = modelled_roads(year)
    d, line, _ = nearest(links, points)
    v = np.where(line >= 0, links.value[line], 0)
    w = road_weight(main_roads(), points).reshape(len(points), len(KINDS), len(SCALES))
    # a B road through a dale is not a B road through a city; a motorway is busy anywhere
    ordinary = [KINDS.index("a_single"), KINDS.index("b_road")]
    w[:, ordinary] *= np.clip(b / QUIET, 0, 1)[:, None, None]
    w = w.sum(axis=1)
    return np.column_stack([w, modelled_road(b, v, d)]), b


@lru_cache(maxsize=1)
def model() -> RoadModel:
    return RoadModel.from_dict(json.loads((folder() / "model.json").read_text()))


@lru_cache(maxsize=1)
def schools() -> pd.DataFrame:
    return pd.read_csv(folder() / "schools.csv.gz")
