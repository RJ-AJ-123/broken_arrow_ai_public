"""Read the game's navigation grid files (StreamingAssets/Navigation/<Map>.ng).

Format (inferred from the files themselves, read-only, no game code involved):
protobuf message
  1: map name (string)        2: ? (1)          3: cell size in metres (30)
  4: repeated {1: cost multiplier (float), 2: terrain flag bit}   e.g. (5,1) (1,8) (10,16) (10,64) (5,512) (8,1024)
  5: n cells x (300)          6: n cells z (300)
  7: repeated node {1: ix (omitted when 0), 2: iz (omitted when 0),
                    3: repeated edge {1: ix, 2: iz, 3: terrain flags of the edge, 4: length in metres},
                    4: centre x, 5: centre z, 6: ground height (m)}
Verified: node height (field 6) matches replay unit heights (median error 0.0 m, 92% within 3 m on Airbase).
Flag meaning (inferred from images): 8 = road, 16 = forest, 1 = open ground, 64 = unknown rough terrain.
"""
from __future__ import annotations

import struct

import numpy as np


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def _fields(b, i=0, end=None):
    end = len(b) if end is None else end
    while i < end:
        k, i = _varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0:
            v, i = _varint(b, i)
            yield f, w, v
        elif w == 5:
            yield f, w, struct.unpack_from("<f", b, i)[0]
            i += 4
        elif w == 2:
            ln, i = _varint(b, i)
            yield f, w, (i, i + ln)
            i += ln
        elif w == 1:
            yield f, w, struct.unpack_from("<d", b, i)[0]
            i += 8
        else:
            raise ValueError(f"wire type {w}")


def read_navgrid(path) -> dict:
    """Return dict(name, cell, nx, nz, height[nz,nx], flags[nz,nx] (OR of outgoing edge flags),
    degree[nz,nx] (number of passable edges; 0 = blocked), costs {flag: multiplier})."""
    b = open(path, "rb").read()
    name, cell, nx, nz, costs, nodes = None, 30.0, 0, 0, {}, []
    for f, w, v in _fields(b):
        if f == 1 and w == 2:
            name = b[v[0]:v[1]].decode("utf-8", "replace")
        elif f == 3 and w == 0:
            cell = float(v)
        elif f == 4 and w == 2:
            d = {ff: vv for ff, _, vv in _fields(b, *v)}
            costs[int(d.get(2, 0))] = float(d.get(1, 0))
        elif f == 5:
            nx = v
        elif f == 6:
            nz = v
        elif f == 7 and w == 2:
            nodes.append(v)
    H = np.zeros((nz, nx), np.float32)
    F = np.zeros((nz, nx), np.int32)
    D = np.zeros((nz, nx), np.int8)
    for a, e in nodes:
        ix = iz = 0
        h = 0.0
        fl = deg = 0
        for f, w, v in _fields(b, a, e):
            if f == 1:
                ix = v
            elif f == 2:
                iz = v
            elif f == 6:
                h = v
            elif f == 3 and w == 2:
                deg += 1
                for ff, _, vv in _fields(b, *v):
                    if ff == 3:
                        fl |= vv
        H[iz, ix], F[iz, ix], D[iz, ix] = h, fl, deg
    return {"name": name, "cell": cell, "nx": nx, "nz": nz, "height": H, "flags": F, "degree": D, "costs": costs}
