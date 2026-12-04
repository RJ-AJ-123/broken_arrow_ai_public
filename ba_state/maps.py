"""Static map layers on a coarse grid, plus an approximate line-of-sight (viewshed) model.

World frame (verified on replays): x and z in metres, origin at the map corner, 0..MapSize;
y is height in metres. Grids are indexed [iz, ix] with iz = floor(z / cell), ix = floor(x / cell).

Two sources, best first:
  1. maps/<Map>.npz  – 3 m baked texture from the game's mapsettings bundle (see mapbake.py)
  2. <game>/BrokenArrow_Data/StreamingAssets/Navigation/<Map>.ng – 30 m nav grid (navgrid.py);
     used alone for maps without a bake (Coal Mountain, Daugavpils, Kadaga) and for passability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .navgrid import read_navgrid

# Note: there is no water layer. Ground at 100 m is the base level of every map, not sea:
# 34% of ground-unit positions sit on such cells (Coal Mountain 92%), so "h <= 100" is not water.
FOREST_CANOPY_M = 15.0       # assumption: forest is not in the height map; treated as a 15 m screen
EYE_M = 3.0                  # assumption: observer eye height above ground (vehicle optics)
TARGET_M = 2.0               # assumption: target height above ground

# terrain ids in the bake G channel (ids verified, names inferred)
T_OPEN, T_FOREST, T_BUILDING, T_HARD, T_ROAD, T_OTHER8 = 1, 2, 3, 4, 6, 8

STATIC_CHANNELS = [
    "ground_m",          # mean ground (or surface) height, metres
    "relief_m",          # max - min surface height within the cell (buildings, cliffs)
    "slope",             # |gradient| of ground height between cells (m per m)
    "prominence_m",      # ground - mean ground within ~1 km
    "open_frac", "forest_frac", "building_frac", "road_frac", "hard_frac", "other_frac",
    "blocked_frac",      # nav grid: fraction of 30 m nav cells with no passable edge
    "in_map",            # 1 inside the playable rectangle
    "openness",          # fraction of the 2 km disc visible from the cell (LOS model below)
]

GAME_NAV_DIR = Path("BrokenArrow_Data") / "StreamingAssets" / "Navigation"


@dataclass
class MapData:
    name: str
    size_x: float
    size_z: float
    res: float                     # metres per pixel of the fine layers
    surface: np.ndarray            # [nz, nx] metres, includes building roofs when from bake
    terrain: np.ndarray | None     # [nz, nx] uint8 terrain id (bake only)
    nav: dict | None = None        # read_navgrid() result
    source: str = "bake"
    _cache: dict = field(default_factory=dict, repr=False)

    def height_at(self, x, z):
        """Bilinear surface height at world (x, z); arrays allowed."""
        g = self.surface
        u = np.clip(np.asarray(x, float) / self.res - 0.5, 0, g.shape[1] - 1.001)
        v = np.clip(np.asarray(z, float) / self.res - 0.5, 0, g.shape[0] - 1.001)
        i, j = u.astype(int), v.astype(int)
        a, b = u - i, v - j
        return (g[j, i] * (1 - a) * (1 - b) + g[j, i + 1] * a * (1 - b)
                + g[j + 1, i] * (1 - a) * b + g[j + 1, i + 1] * a * b)

    def ground_at(self, x, z):
        """Ground height (nav grid, which excludes roofs) when available, else surface."""
        if self.nav is None:
            return self.height_at(x, z)
        g, c = self.nav["height"], self.nav["cell"]
        u = np.clip(np.asarray(x, float) / c - 0.5, 0, g.shape[1] - 1.001)
        v = np.clip(np.asarray(z, float) / c - 0.5, 0, g.shape[0] - 1.001)
        i, j = u.astype(int), v.astype(int)
        a, b = u - i, v - j
        return (g[j, i] * (1 - a) * (1 - b) + g[j, i + 1] * a * (1 - b)
                + g[j + 1, i] * (1 - a) * b + g[j + 1, i + 1] * a * b)

    def terrain_at(self, x, z):
        """Terrain id at world (x, z) (0 when unknown)."""
        if self.terrain is None:
            if self.nav is None:
                return np.zeros(np.shape(x), np.uint8)
            # nav fallback: 16 = forest, 8 = road, else open
            c = self.nav["cell"]
            F = self.nav["flags"]
            i = np.clip((np.asarray(x) // c).astype(int), 0, F.shape[1] - 1)
            j = np.clip((np.asarray(z) // c).astype(int), 0, F.shape[0] - 1)
            f = F[j, i]
            return np.where(f & 8, T_ROAD, np.where(f & 16, T_FOREST, T_OPEN)).astype(np.uint8)
        t = self.terrain
        i = np.clip((np.asarray(x) / self.res).astype(int), 0, t.shape[1] - 1)
        j = np.clip((np.asarray(z) / self.res).astype(int), 0, t.shape[0] - 1)
        return t[j, i]

    def grid_shape(self, cell: float):
        return int(np.ceil(self.size_z / cell)), int(np.ceil(self.size_x / cell))


def load_map(name: str, maps_dir="maps", game_dir: str | None = None) -> MapData:
    nav = None
    if game_dir:
        p = Path(game_dir) / GAME_NAV_DIR / f"{name}.ng"
        if p.exists():
            nav = read_navgrid(p)
    bake = Path(maps_dir) / f"{name}.npz"
    if bake.exists():
        d = np.load(bake)
        sx, sz = (float(v) for v in d["map_size"])
        surf = d["height_dm"].astype(np.float32) / 10.0
        return MapData(name, sx, sz, sx / surf.shape[1], surf, d["terrain"], nav, "bake")
    if nav is None:
        raise FileNotFoundError(f"no map data for {name!r}: need {bake} or the game's nav grid (--game-dir)")
    c = nav["cell"]
    return MapData(name, nav["nx"] * c, nav["nz"] * c, c, nav["height"].astype(np.float32), None, nav, "nav")


def _block_reduce(a: np.ndarray, res: float, cell: float, shape, how="mean"):
    """Aggregate a fine [nz, nx] layer onto the coarse grid of `cell` metres."""
    nz, nx = a.shape
    jz = np.minimum((np.arange(nz) * res + res / 2) // cell, shape[0] - 1).astype(int)
    ix = np.minimum((np.arange(nx) * res + res / 2) // cell, shape[1] - 1).astype(int)
    idx = (jz[:, None] * shape[1] + ix[None, :]).ravel()
    n = shape[0] * shape[1]
    v = a.ravel().astype(np.float64)
    if how == "mean":
        s = np.bincount(idx, v, n)
        c = np.bincount(idx, None, n)
        return (s / np.maximum(c, 1)).reshape(shape)
    out = np.full(n, -np.inf if how == "max" else np.inf)
    (np.maximum if how == "max" else np.minimum).at(out, idx, v)
    return out.reshape(shape)


class Viewshed:
    """Coarse-grid LOS: a target cell is visible from a source cell if the straight line from
    eye (ground+EYE_M) to target (ground+TARGET_M) clears the `los_height` of every cell in between.
    los_height = mean surface (incl. roofs) + FOREST_CANOPY_M * forest fraction.
    The source and target cells themselves never block. Results are cached per source cell.
    """

    def __init__(self, ground: np.ndarray, los_height: np.ndarray, cell: float, radius_m: float = 2000.0,
                 n_samples: int = 24):
        self.ground, self.block, self.cell = ground, los_height, cell
        self.shape = ground.shape
        r = int(np.ceil(radius_m / cell))
        dz, dx = np.mgrid[-r:r + 1, -r:r + 1]
        keep = (dx ** 2 + dz ** 2) * cell ** 2 <= radius_m ** 2
        self.dx, self.dz = dx[keep], dz[keep]
        dist = np.hypot(self.dx, self.dz)
        ns = np.clip(np.ceil(dist * 1.5).astype(int), 1, n_samples)
        self.s = (np.arange(1, n_samples + 1)[None, :] / (ns[:, None] + 1))      # fractions along the ray
        self.valid = np.arange(1, n_samples + 1)[None, :] <= ns[:, None]
        self.cache: dict[int, np.ndarray] = {}

    def from_cell(self, iz: int, ix: int) -> np.ndarray:
        """Boolean [Gz, Gx] visibility from cell (iz, ix)."""
        key = iz * self.shape[1] + ix
        v = self.cache.get(key)
        if v is not None:
            return v
        Gz, Gx = self.shape
        tz, tx = iz + self.dz, ix + self.dx
        ok = (tz >= 0) & (tz < Gz) & (tx >= 0) & (tx < Gx)
        tz, tx, s, valid = tz[ok], tx[ok], self.s[ok], self.valid[ok]
        eye = self.ground[iz, ix] + EYE_M
        tgt = self.ground[tz, tx] + TARGET_M
        s = np.minimum(s, 1.0)
        sz = np.clip(np.rint(iz + (tz - iz)[:, None] * s).astype(int), 0, Gz - 1)
        sx = np.clip(np.rint(ix + (tx - ix)[:, None] * s).astype(int), 0, Gx - 1)
        line = eye + (tgt - eye)[:, None] * s
        own = ((sz == iz) & (sx == ix)) | ((sz == tz[:, None]) & (sx == tx[:, None]))
        blocked = (self.block[sz, sx] > line) & valid & ~own
        vis = np.zeros(self.shape, bool)
        vis[tz, tx] = ~blocked.any(axis=1)
        self.cache[key] = vis
        return vis

    def union(self, cells) -> np.ndarray:
        out = np.zeros(self.shape, bool)
        for iz, ix in set(cells):
            out |= self.from_cell(iz, ix)
        return out


def static_grid(m: MapData, cell: float = 75.0, radius_m: float = 2000.0, openness_stride: int = 2):
    """Return (channels [C, Gz, Gx] float32, names, ground [Gz, Gx], los_height [Gz, Gx])."""
    shape = m.grid_shape(cell)
    ground_src = m.nav["height"] if m.nav is not None else m.surface
    ground_res = m.nav["cell"] if m.nav is not None else m.res
    ground = _block_reduce(ground_src, ground_res, cell, shape, "mean")
    surf_mean = _block_reduce(m.surface, m.res, cell, shape, "mean")
    relief = _block_reduce(m.surface, m.res, cell, shape, "max") - _block_reduce(m.surface, m.res, cell, shape, "min")
    gz, gx = np.gradient(ground, cell)
    slope = np.hypot(gz, gx)
    k = max(1, int(round(1000 / cell)))
    pad = np.pad(ground, k, mode="edge")
    cs = pad.cumsum(0).cumsum(1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    w = 2 * k + 1
    local = (cs[w:, w:] - cs[:-w, w:] - cs[w:, :-w] + cs[:-w, :-w]) / (w * w)
    prominence = ground - local

    def frac(mask, res=m.res):
        return _block_reduce(mask.astype(np.float32), res, cell, shape, "mean")

    if m.terrain is not None:
        t = m.terrain
        fr = {n: frac(t == v) for n, v in [("open_frac", T_OPEN), ("forest_frac", T_FOREST),
                                            ("building_frac", T_BUILDING), ("road_frac", T_ROAD),
                                            ("hard_frac", T_HARD)]}
        fr["other_frac"] = frac(~np.isin(t, [T_OPEN, T_FOREST, T_BUILDING, T_ROAD, T_HARD]))
    else:
        F = m.nav["flags"]
        c = m.nav["cell"]
        fr = {"road_frac": frac((F & 8) > 0, c), "forest_frac": frac(((F & 16) > 0) & ((F & 8) == 0), c)}
        fr["open_frac"] = np.clip(1 - fr["road_frac"] - fr["forest_frac"], 0, 1)
        fr["building_frac"] = fr["hard_frac"] = fr["other_frac"] = np.zeros(shape)
    blocked = frac(m.nav["degree"] == 0, m.nav["cell"]) if m.nav is not None else np.zeros(shape)
    yy = (np.arange(shape[0]) + 0.5) * cell
    xx = (np.arange(shape[1]) + 0.5) * cell
    in_map = ((yy[:, None] < m.size_z) & (xx[None, :] < m.size_x)).astype(np.float32)

    los = surf_mean + FOREST_CANOPY_M * fr["forest_frac"]
    vs = Viewshed(ground, los, cell, radius_m)
    disc = len(vs.dx)
    openness = np.zeros(shape)
    for iz in range(0, shape[0], openness_stride):
        for ix in range(0, shape[1], openness_stride):
            openness[iz:iz + openness_stride, ix:ix + openness_stride] = vs.from_cell(iz, ix).sum() / disc
    vs.cache.clear()

    layers = {"ground_m": ground, "relief_m": relief, "slope": slope, "prominence_m": prominence, **fr,
              "blocked_frac": blocked, "in_map": in_map, "openness": openness}
    arr = np.stack([layers[n] for n in STATIC_CHANNELS]).astype(np.float32)
    return arr, list(STATIC_CHANNELS), ground.astype(np.float32), los.astype(np.float32)
