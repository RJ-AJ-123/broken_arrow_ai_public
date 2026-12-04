"""Load snapshots and rasterise them into model inputs (computed on the fly, not stored).

    from ba_state.raster import Replay
    r = Replay("out/state/10008000.npz", "out/state/maps")
    x = r.grid(t_index, side=0, fog=True)     # [C, Gz, Gx] float32, channel names in r.grid_channels
    e = r.entities(t_index, side=0, fog=True) # [N, F] float32 with team made relative (0 = own)

`side` puts the model in one team's seat: channels are own/enemy instead of Alpha/Bravo, so one
network serves both seats (mirror the label when side=1). With fog=True enemy units appear only
where the side's approximate vision covers them or they fired in the last 30 s (a shot reveals
the shooter); the omniscient view (fog=False) is for the win-rate model / analysis.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DYN_CHANNELS = [
    "own_count", "own_cost", "own_hp_cost", "own_air_cost", "own_firing",
    "enemy_count", "enemy_cost", "enemy_hp_cost", "enemy_air_cost", "enemy_firing",
    "own_vision", "enemy_vision",
]


class Replay:
    def __init__(self, path, maps_dir=None):
        d = np.load(path, allow_pickle=False)
        self.d = d
        self.times = d["times"]
        self.ent = d["entity"]
        self.ids = d["entity_net_id"]
        self.fnames = [str(s) for s in d["entity_features"]]
        self.f = {n: i for i, n in enumerate(self.fnames)}
        self.cell = float(d["cell_m"])
        gz, gx = (int(v) for v in d["vision_shape"])
        self.shape = (gz, gx)
        self.vision = np.unpackbits(d["vision"], axis=-1)[..., :gx].astype(bool)
        self.map_name = str(d["map_name"])
        self.static = self.static_channels = None
        if maps_dir is not None:
            m = np.load(Path(maps_dir) / f"{self.map_name}_c{int(self.cell)}.npz")
            self.static, self.static_channels = m["static"], [str(s) for s in m["channels"]]
        self.grid_channels = (self.static_channels or []) + DYN_CHANNELS
        self.winner = int(d["label_winner"])

    def _visible_rows(self, t, side, fog):
        E = self.ent[t]
        live = self.ids[t] >= 0
        if not fog:
            return live
        f = self.f
        team = E[:, f["team"]]
        gz, gx = self.shape
        iz = np.clip((np.nan_to_num(E[:, f["z"]]) // self.cell).astype(int), 0, gz - 1)
        ix = np.clip((np.nan_to_num(E[:, f["x"]]) // self.cell).astype(int), 0, gx - 1)
        seen = self.vision[t, side, iz, ix] | (np.nan_to_num(E[:, f["since_fired_s"]], nan=1e9) <= 30)
        return live & ((team == side) | (seen & (E[:, f["embarked"]] == 0)))

    def entities(self, t, side=0, fog=False):
        rows = self._visible_rows(t, side, fog)
        E = self.ent[t][rows].copy()
        E[:, self.f["team"]] = (E[:, self.f["team"]] != side).astype(np.float32)  # 0 own, 1 enemy
        if fog:  # hidden internals of enemy units are not observable
            enemy = E[:, self.f["team"]] == 1
            for n in ("fuel", "supply", "ammo_frac", "dest_dx", "dest_dz", "path_age_s", "has_target"):
                E[enemy, self.f[n]] = np.nan
        return E

    def grid(self, t, side=0, fog=False):
        gz, gx = self.shape
        E = self.ent[t]
        rows = self._visible_rows(t, side, fog) & (E[:, self.f["embarked"]] == 0)
        E = E[rows]
        f = self.f
        iz = np.clip((E[:, f["z"]] // self.cell).astype(int), 0, gz - 1)
        ix = np.clip((E[:, f["x"]] // self.cell).astype(int), 0, gx - 1)
        flat = iz * gx + ix
        own = E[:, f["team"]] == side
        cost = E[:, f["cost"]]
        hpc = cost * np.nan_to_num(E[:, f["hp_frac"]], nan=1.0)
        air = E[:, f["is_air"]] > 0
        firing = np.nan_to_num(E[:, f["shots_30s"]])
        out = []
        for m in (own, ~own):
            for w in (np.ones_like(cost), cost, hpc, cost * air, firing):
                out.append(np.bincount(flat[m], w[m], gz * gx).reshape(gz, gx))
        out.append(self.vision[t, side])
        out.append(self.vision[t, 1 - side] if not fog else np.zeros((gz, gx)))
        dyn = np.stack(out).astype(np.float32)
        if self.static is None:
            return dyn
        return np.concatenate([self.static, dyn])
