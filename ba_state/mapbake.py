"""Extract each map's baked terrain texture from the game's Addressables bundles (read-only).

Source: BrokenArrow_Data/StreamingAssets/aa/PC/mapsettings_assets_mapsettings<map>_<hash>.bundle
Each bundle holds a MapSettings MonoBehaviour (MapSize, MaxHeight, TextureSize, BakeTexture, minimaps)
and a "<Map>_bake" Texture2D, RGBAFloat, one pixel per (MapSize / TextureSize) metres (3 m on Airbase).

Channel meaning:
  R  surface height:  metres = (R - 0.1) * 1000        [verified: exact match with nav-grid heights
                                                         and replay unit heights; includes building roofs]
  G  terrain type id = round(G * 30)                   [ids verified, names inferred from images:
                                                         1 open, 2 forest, 3 building, 4 hard surface/airfield,
                                                         6 road, 8 other]
  B  always 1.0                                        [unused]
  A  surface class = round(A * 256)                     [inferred: 0 building/structure, 1 open, 2-3 road
                                                         surfaces, 4 forest, 5 forest edge/hedge, 8+ special]

Needs UnityPy (pip install UnityPy). The output cache (.npz) needs only numpy.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def extract_bundle(path: Path):
    import UnityPy  # optional dependency, only needed for extraction

    env = UnityPy.load(str(path))
    settings, textures = None, {}
    for o in env.objects:
        if o.type.name == "MonoBehaviour":
            try:
                d = o.read_typetree()
            except Exception:
                continue
            if "MapSize" in d and "BakeTexture" in d:
                settings = d
        elif o.type.name == "Texture2D":
            textures[o.path_id] = o
    if settings is None:
        return None
    tex = textures.get(settings["BakeTexture"]["m_PathID"])
    if tex is None:
        return None
    t = tex.read()
    w, h = t.m_Width, t.m_Height
    raw = bytes(t.get_image_data() if hasattr(t, "get_image_data") else t.image_data)
    if int(t.m_TextureFormat) != 20 or len(raw) < w * h * 16:  # 20 = RGBAFloat
        raise ValueError(f"{path.name}: unexpected bake format {t.m_TextureFormat}")
    a = np.frombuffer(raw[: w * h * 16], np.float32).reshape(h, w, 4)
    height = (a[..., 0].astype(np.float64) - 0.1) * 1000.0
    return {
        "name": settings["m_Name"],
        "map_size": np.array([settings["MapSize"]["x"], settings["MapSize"]["y"]], np.float32),
        "max_height": np.float32(settings.get("MaxHeight", 0)),
        # decimetres in uint16 keeps 0.1 m precision for 0..6553 m
        "height_dm": np.clip(np.round(height * 10), 0, 65535).astype(np.uint16),
        "terrain": np.round(a[..., 1] * 30).astype(np.uint8),
        "surface": np.round(a[..., 3] * 256).astype(np.uint8),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extract map bake textures to maps/<name>.npz")
    ap.add_argument("game_dir", help=r"e.g. D:\SteamLibrary\steamapps\common\broken_arrow")
    ap.add_argument("-o", "--out", default="maps")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pc = Path(a.game_dir) / "BrokenArrow_Data" / "StreamingAssets" / "aa" / "PC"
    index = {}
    for b in sorted(pc.glob("mapsettings_assets_*.bundle")):
        try:
            r = extract_bundle(b)
        except Exception as e:  # keep going, report
            print("skip", b.name, e)
            continue
        if r is None:
            print("no bake in", b.name)
            continue
        np.savez_compressed(out / f"{r['name']}.npz", **r)
        index[r["name"]] = {"bundle": b.name, "map_size": r["map_size"].tolist(),
                            "pixels": list(r["terrain"].shape)}
        print(r["name"], r["map_size"], r["terrain"].shape)
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
