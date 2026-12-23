"""Read a table saved by R (.rds or .RData) without R and without pyreadr.

Only what UK-AIR's monitor files need: tables of numbers, text, dates and categories. ``read_r`` returns {name: table}, as pyreadr does;
a .rds file has no name, so its key is None.
"""

from __future__ import annotations

import bz2
import gzip
import lzma
import struct
from pathlib import Path

import numpy as np
import pandas as pd

NA_INT = -(2**31)


class _Reader:
    def __init__(self, data):
        self.d, self.i, self.refs = data, 0, []

    def take(self, n):
        self.i += n
        return self.d[self.i - n : self.i]

    def int(self):
        return struct.unpack(">i", self.take(4))[0]

    def length(self):
        n = self.int()
        return (self.int() << 32) + self.int() if n == -1 else n

    def start(self):
        if self.take(2) != b"X\n":
            raise ValueError("only R's binary XDR format can be read")
        version = self.int()
        self.take(8)
        if version == 3:
            self.take(self.int())
        return self

    def item(self):
        flags = self.int()
        kind, has_attr, has_tag = flags & 255, flags & 512, flags & 1024
        if kind in (254, 242, 241, 253, 252, 251, 250):  # NULL and R's built-in environments
            return None
        if kind == 255:
            return self.refs[(flags >> 8 or self.int()) - 1]
        if kind == 1:
            self.refs.append(self.item()[0])
            return self.refs[-1]
        if kind == 9:
            n = self.int()
            return (None if n == -1 else self.take(n).decode("latin-1" if flags & (4 << 12) else "utf-8", "replace"),)
        if kind == 2:  # a chain of tagged items
            out = {}
            while kind == 2:
                if has_attr:
                    self.item()
                tag = self.item() if has_tag else len(out)
                out[tag] = self.item()
                flags = self.int()
                kind, has_attr, has_tag = flags & 255, flags & 512, flags & 1024
            if kind != 254:
                raise ValueError("unexpected end of an R list")
            return out
        if kind == 238:  # compact forms, such as 1:n
            info, state, attr = self.item(), self.item(), self.item()
            name = info[0] if isinstance(info, dict) else info
            if name == "compact_intseq":
                n, first, step = state[0]
                return np.arange(n) * step + first, attr or {}
            if name and name.startswith("wrap_"):
                return state[0] if isinstance(state, dict) else state[0][0]
            raise ValueError(f"cannot read R's {name}")
        n = self.length()
        if kind in (10, 13):
            v = np.frombuffer(self.take(4 * n), ">i4").astype(float)
            v[v == NA_INT] = np.nan
        elif kind == 14:
            v = np.frombuffer(self.take(8 * n), ">f8").astype(float)
        elif kind == 16:
            v = np.array([self.item()[0] for _ in range(n)], dtype=object)
        elif kind == 19:
            v = [self.item() for _ in range(n)]
        else:
            raise ValueError(f"cannot read R type {kind}")
        return v, (self.item() if has_attr else {}) or {}


def _column(c):
    v, attr = c
    if "levels" in attr:
        levels = attr["levels"][0]
        return np.array([None if np.isnan(k) else levels[int(k) - 1] for k in v], dtype=object)
    return v


def _table(x):
    v, attr = x
    return pd.DataFrame({name: _column(c) for name, c in zip(attr["names"][0], v)})


def read_r(path):
    raw = Path(path).read_bytes()
    for magic, module in ((b"\x1f\x8b", gzip), (b"BZh", bz2), (b"\xfd7zXZ", lzma)):
        if raw.startswith(magic):
            raw = module.decompress(raw)
    if raw[:5] in (b"RDX2\n", b"RDX3\n"):
        return {k: _table(v) for k, v in _Reader(raw[5:]).start().item().items()}
    return {None: _table(_Reader(raw).start().item())}
