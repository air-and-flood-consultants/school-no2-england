"""The estimate: Defra's 1 km background, plus what nearby main roads add, plus how sure we are.

    NO2 = background - shave x (background above 15) + sum of (weight x road measure),   every weight zero or more

In 2024 Defra's map reads 5 to 8 ug/m3 too high in the middle of London. "shave" is how much of the part above 15 to take off. It is
set by background monitors alone, because at a roadside monitor a high background and a busy road cannot be told apart.

Motorways, A roads and B roads share one set of road measures. Too few monitors stand beside motorways and B roads to learn those
on their own: tried apart, both came out far too low.

The road measures all fade to nothing with distance, so far from a main road the answer is Defra's background map and no more.
That matters because most monitors stand beside busy roads and most schools do not: a free-form model learns the kerb and reads
too high at the school gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .roads import SCALES

FEATURES = tuple(f"main_roads_{s}m" for s in SCALES) + ("modelled_road",)
FALL_OFF = 40.0  # metres, for the road increment in Defra's roadside map
SHRINK = 0.03
HIGH = 15.0  # ug/m3; background above this gets shaved
FAR, BESIDE = 1.0, 3.0  # ug/m3 from main roads: errors go over from the background kind to the roadside kind between these


def modelled_road(background, road_value, distance):
    """Defra's modelled roadside NO2 above background on the nearest modelled road, fading with distance."""
    gap = np.maximum(np.asarray(road_value, dtype=float) - background, 0)
    return np.where(np.isfinite(distance), gap * np.exp(-np.minimum(distance, 1e4) / FALL_OFF), 0.0)


@dataclass
class RoadModel:
    weights: np.ndarray | None = None
    shave: float = 0.0
    away: np.ndarray | None = None  # 201 evenly spaced quantiles of measured minus estimated, at background monitors left out of the fit
    beside: np.ndarray | None = None  # the same at roadside monitors

    def fit(self, x, background, measured, is_background, shave=None):
        """Least squares with weights >= 0. Background and roadside monitors get equal say, however many there are of each.

        Pass ``shave`` to fix it instead of learning it.
        """
        x, y = np.asarray(x, dtype=float), np.asarray(measured, dtype=float) - background
        b = np.asarray(is_background, dtype=bool)
        over = np.maximum(background - HIGH, 0)
        v = np.sqrt(np.where(b, 0.5 / max(b.mean(), 1e-9), 0.5 / max(1 - b.mean(), 1e-9)))
        scale = x.std(axis=0) + 1e-9
        k = x.shape[1]
        a = np.vstack([x / scale * v[:, None], SHRINK * np.sqrt(len(x)) * np.eye(k)])
        self.shave = 0.0 if shave is None else float(shave)
        for _ in range(12):  # settle the roads and the shave in turn
            w, _ = nnls(a, np.r_[(y + self.shave * over) * v, np.zeros(k)])
            self.weights = w / scale
            if shave is not None or not over[b].any():
                break
            left = (x @ self.weights - y)[b]
            self.shave = float(np.clip(left @ over[b] / (over[b] @ over[b]), 0, 1))
        return self

    def corrected(self, background):
        background = np.asarray(background, dtype=float)
        return background - self.shave * np.maximum(background - HIGH, 0)

    def road_part(self, x):
        return np.asarray(x, dtype=float) @ self.weights

    def predict(self, x, background):
        return self.corrected(background) + self.road_part(x)

    def learn_errors(self, error, is_background):
        """Keep the spread of the errors at monitors that were left out of the fit."""
        e, b = np.asarray(error, dtype=float), np.asarray(is_background, dtype=bool)
        q = np.linspace(0, 1, 201)
        self.away, self.beside = np.quantile(e[b], q), np.quantile(e[~b], q)
        return self

    def _errors(self, road_part):
        """The errors to expect at each place, one row of 201 per place: the more road, the more like a roadside monitor."""
        s = np.clip((np.atleast_1d(np.asarray(road_part, dtype=float)) - FAR) / (BESIDE - FAR), 0, 1)[:, None]
        return (1 - s) * self.away + s * self.beside

    def range(self, estimate, road_part, cover=0.8):
        """The range that held the measured value in about ``cover`` of cases at monitors left out of the fit."""
        e = self._errors(road_part)
        a, b = int(round(100 * (1 - cover))), int(round(100 * (1 + cover)))
        estimate = np.atleast_1d(np.asarray(estimate, dtype=float))
        return np.maximum(estimate + e[:, a], 0), estimate + e[:, b]

    def chance_above(self, limit, estimate, road_part):
        estimate = np.atleast_1d(np.asarray(estimate, dtype=float))
        return (self._errors(road_part) > (limit - estimate)[:, None]).mean(axis=1)

    def to_dict(self):
        return {
            "features": list(FEATURES),
            "weights": [round(float(w), 6) for w in self.weights],
            "shave": round(self.shave, 4),
            "errors_away": [round(float(v), 2) for v in self.away],
            "errors_beside": [round(float(v), 2) for v in self.beside],
        }

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["weights"]), d["shave"], np.array(d["errors_away"]), np.array(d["errors_beside"]))
