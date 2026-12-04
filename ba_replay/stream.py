"""Decode unit state from stream/session.bin (format v1, game 1.3.0).

Reverse-engineered from replay data only (no game binaries). Layout:

session.bin   = protobuf repeated field 1 { field 2: stream time ms (varint), field 3: message bytes }
message       = [type u8][sub u8][len u16 LE][body]          (d6 uses [type][len u16] instead)
type 0xD1     = entity component sync:
                varint n_entities, then per entity:
                  varint (net_id * 2), varint n_components,
                  per component: component_type u8, varint length, bytes
                  (0xFF with length 0 = entity removed; entity 0 = global entity)

Component types we understand (confidence in brackets):
   31  position: float32 x, y(height), z, pad                      [high: speeds 5-30 m/s, ends at death]
   10  spawn transform: protobuf {1: 6, 2: x,y,z,pad}               [high]
  120  movement path: protobuf repeated float field 1 = x,z pairs   [high: shared by grouped units -> a move order]
   32  heading in degrees (float32) + pad                           [medium]
   38  a target / destination point x,y,z,pad                       [medium]
  255  entity removed (death)                                       [high: matches DeathTime within 1 s]
  100  current target: protobuf {1: 102 set / 103 clear, 3: {2: {2: target net id}}} [high]
  181  (entity 0) per-weapon ammo stock {1: unit, 2: [{1: weapon id, 2: rounds}]}   [high]
  182  (entity 0) initial weapon loadout {1: unit, 2: [{1: weapon, 2: {3: {1: rounds}}}]} [high]
   40  turret / weapon aim (angle + quaternion)                     [medium]
Others (33, 34, 36, 37, 39, 100, 110, ...) are not decoded yet.

Non-0xD1 messages:
  0xDD 00  property updates: 01 04, varint n, {entity*2, len, 0xA2, {prop varint, type u8 (4=float32, else varint), value}}
           -> UNIT_PROPS (hp, fuel, supply, ...)
  0x02 xx  RPC on an entity: [02][rpc][len u16][entity*2][u8][len varint][protobuf]
           0x64 weapon fired {1:101, 3:{1:{3: weapon id, 4: shot counter, 6: target net id, 9: ammo left}}}
           0x18 critical damage JSON {Optics, Mobility, Targeting, Loading}
           0x33 embark {1:{1: carrier net id}}, 0x32 disembark (inferred)
  0x00 78  per-player economy snapshot every 5 s (fields unknown)
  0xD2 00  entity spawn [ff 05][len][class name][seq varint][net_id*2][owner*2][len][pb][x y z ...]
           class "GhostRoot" = deployment order (unit of that type spawns there ~3 s later)
  0xD6     batched transform snapshots (cameras and units), not exported yet

Vision: no per-team visibility field was found. The replay is a spectator (omniscient) recording.

Stream time starts ~60 s before FightStatistic.StartTime (deployment phase). We
calibrate the offset per replay from removal times vs. recorded death times.
"""
from __future__ import annotations

import json
import statistics
import struct
import zipfile
from collections import defaultdict

DEFAULT_OFFSET_S = 60.0


def _varint(b: bytes, i: int):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def iter_records(session: bytes):
    """Yield (stream_ms, message_bytes)."""
    i, n = 0, len(session)
    while i < n:
        key, i = _varint(session, i)
        if key != 0x0A:
            raise ValueError(f"unexpected outer key {key:#x} at {i}")
        ln, i = _varint(session, i)
        rec, i = session[i:i + ln], i + ln
        j, t, payload = 0, 0, b""
        while j < len(rec):
            k, j = _varint(rec, j)
            if k == 0x10:
                t, j = _varint(rec, j)
            elif k == 0x1A:
                l2, j = _varint(rec, j)
                payload, j = rec[j:j + l2], j + l2
            else:
                break
        yield t, payload


def _entity(p: bytes, i: int, units: set[int] | None):
    """One entity block: varint(net_id*2), varint n_components, n x [type u8][len varint][bytes].

    Entity 0 is a global entity (ammo stock, loadouts). A removal is component 0xFF with
    length 0, optionally followed by one more 0xFF-typed block.
    """
    e, i = _varint(p, i)
    if e & 1 or (e and units is not None and e // 2 not in units):
        raise ValueError
    nc, i = _varint(p, i)
    if not 1 <= nc <= 64:
        raise ValueError
    comps = []
    for _ in range(nc):
        ct = p[i]
        i += 1
        ln, i = _varint(p, i)
        if ln > len(p) - i:
            raise ValueError
        comps.append((ct, p[i:i + ln]))
        i += ln
        if ct == 0xFF and ln == 0 and i < len(p) and p[i] == 0xFF:
            ln2, j = _varint(p, i + 1)
            if j + ln2 <= len(p):
                i = j + ln2
    return e // 2, comps, i


def parse_d1(p: bytes, units: set[int] | None):
    """Return ([(net_id, [(component_type, bytes)])], skipped_bytes).

    Entity ids are validated against the replay's unit ids; if a block does not
    parse we skip ahead byte by byte until the next entity header that does.
    """
    out, skipped = [], 0
    _, i = _varint(p, 4)
    while i < len(p):
        try:
            e, comps, j = _entity(p, i, units)
            out.append((e, comps))
            i = j
        except (ValueError, IndexError):
            i += 1
            skipped += 1
    return out, skipped


def _pb(b: bytes, depth: int = 0):
    """Minimal protobuf decoder -> list of (field, value); nested messages decoded when possible."""
    i, out = 0, []
    while i < len(b):
        k, i = _varint(b, i)
        f, w = k >> 3, k & 7
        if f == 0:
            raise ValueError("field 0")
        if w == 0:
            v, i = _varint(b, i)
        elif w == 2:
            ln, i = _varint(b, i)
            if i + ln > len(b):
                raise ValueError("overrun")
            v = b[i:i + ln]
            i += ln
            if depth < 4:
                try:
                    v = _pb(v, depth + 1)
                except (ValueError, IndexError):
                    pass
        elif w == 5:
            v = struct.unpack_from("<f", b, i)[0]
            i += 4
        elif w == 1:
            v = b[i:i + 8]
            i += 8
        else:
            raise ValueError(f"wire type {w}")
        out.append((f, v))
    return out


def _rpc(p: bytes):
    """0x02 messages: [02][rpc id][len u16][entity varint][flag u8][len varint][protobuf]."""
    b = p[4:]
    e, i = _varint(b, 0)
    ln, j = _varint(b, i + 1)
    return e // 2, b[j:j + ln]


def _signed(v: int) -> int:
    return v - (1 << 64) if v >= 1 << 63 else v


# dd00 property ids (schema 0xA2) -> column name; confidence in comments
UNIT_PROPS = {
    1: "hp",          # high: start 10/14/20/.. per unit type, only decreases, drop ~ TotalDamageReceived
    5: "fuel",        # medium: starts at 1000, drops mostly while the unit moves, refills
    8: "supply",      # medium: logistics units only, starts 250/400/800, drops when others resupply
    4: "air_resource",  # low: aircraft/helicopters only, monotonically decreasing (fuel or loiter time?)
    2: "prop2",       # unknown: transports/logistics, 0..2000
}


def _path_points(c: bytes) -> list[tuple[float, float]]:
    vals, i = [], 0
    while i < len(c):
        k, i = _varint(c, i)
        if k == 0x0D:
            vals.append(struct.unpack_from("<f", c, i)[0])
            i += 4
        elif k & 7 == 0:
            _, i = _varint(c, i)
        elif k & 7 == 2:
            ln, i = _varint(c, i)
            i += ln
        elif k & 7 == 5:
            i += 4
        else:
            break
    return list(zip(vals[0::2], vals[1::2]))


def decode_stream(zip_path, fight_id: int, units: set[int], death_rel: dict[int, int]):
    """Return dict of tables: positions, paths, headings, targets, removals; plus stats."""
    with zipfile.ZipFile(zip_path) as z:
        session = z.read("stream/session.bin")
    raw = defaultdict(list)
    other = []
    n_msgs = skipped = 0
    for t, p in iter_records(session):
        if not p:
            continue
        if p[0] != 0xD1:
            other.append((t, p))
            continue
        n_msgs += 1
        ents, sk = parse_d1(p, units)
        skipped += sk
        for e, comps in ents:
            for ct, c in comps:
                raw[ct].append((t, e, c))

    # calibrate stream->battle time offset with removals vs recorded deaths
    raw[127] = raw.get(127, []) + raw.get(255, [])
    diffs = [t / 1000 - death_rel[e] for t, e, _ in raw[127] if e in death_rel]
    offset = round(statistics.median(diffs), 1) if len(diffs) >= 5 else DEFAULT_OFFSET_S

    def ts(t):
        return round(t / 1000 - offset, 3)

    positions = [
        {"fight_id": fight_id, "t_s": ts(t), "net_id": e, "x": x, "y": y, "z": zz}
        for t, e, c in raw[31] if len(c) == 16
        for x, y, zz, _ in [struct.unpack("<4f", c)]
    ]
    for t, e, c in raw[10]:  # spawn transforms also give a position
        if len(c) == 20 and c[2:4] == b"\x12\x10":
            x, y, zz, _ = struct.unpack("<4f", c[4:20])
            positions.append({"fight_id": fight_id, "t_s": ts(t), "net_id": e, "x": x, "y": y, "z": zz})
    # drop placeholder (0,0,0) positions and anything from before the stream started
    positions = [r for r in positions if not (r["x"] == 0 and r["z"] == 0)]
    positions.sort(key=lambda r: (r["net_id"], r["t_s"]))

    paths = []
    for t, e, c in raw[120]:
        pts = _path_points(c)
        if pts:
            paths.append({
                "fight_id": fight_id, "t_s": ts(t), "net_id": e, "n_points": len(pts),
                "start_x": pts[0][0], "start_z": pts[0][1], "end_x": pts[-1][0], "end_z": pts[-1][1],
                "points": json.dumps([[round(a, 2), round(b, 2)] for a, b in pts]),
            })
    headings = [{"fight_id": fight_id, "t_s": ts(t), "net_id": e, "heading_deg": struct.unpack("<f", c[:4])[0]}
                for t, e, c in raw[32] if len(c) >= 4]
    targets = [{"fight_id": fight_id, "t_s": ts(t), "net_id": e, "x": x, "y": y, "z": zz}
               for t, e, c in raw[38] if len(c) >= 12 for x, y, zz in [struct.unpack("<3f", c[:12])]]
    seen_rm, removals = set(), []
    for t, e, _ in sorted(raw[127]):
        if e and e not in seen_rm:
            seen_rm.add(e)
            removals.append({"fight_id": fight_id, "t_s": ts(t), "net_id": e})

    # component 181 on entity 0: per-weapon ammo stock {1: unit, 2: [{1: weapon id, 2: rounds}]}
    ammo = []
    for t, e, c in raw.get(181, []):
        try:
            for f, v in _pb(c):
                if f != 1 or not isinstance(v, list):
                    continue
                unit = dict(v).get(1)
                for ff, w in v:
                    if ff == 2 and isinstance(w, list):
                        wd = dict(w)
                        ammo.append({"fight_id": fight_id, "t_s": ts(t), "net_id": unit,
                                     "weapon_id": wd.get(1), "ammo": wd.get(2, 0), "source": "update"})
        except (ValueError, IndexError):
            pass
    # component 182 on entity 0: initial loadout {1: unit, 2: [{1: weapon id, 2: {3: {1: rounds}}}]}
    for t, e, c in raw.get(182, []):
        try:
            for f, v in _pb(c):
                if f != 1 or not isinstance(v, list):
                    continue
                unit = dict(v).get(1)
                for ff, w in v:
                    if ff == 2 and isinstance(w, list):
                        wd = dict(w)
                        inner = dict(wd.get(2, [])) if isinstance(wd.get(2), list) else {}
                        rounds = dict(inner.get(3, [])).get(1) if isinstance(inner.get(3), list) else None
                        ammo.append({"fight_id": fight_id, "t_s": ts(t), "net_id": unit,
                                     "weapon_id": wd.get(1), "ammo": rounds, "source": "loadout"})
        except (ValueError, IndexError):
            pass

    # component 100: current target assignment (102 = set, 103 = cleared)
    target_assign = []
    for t, e, c in raw.get(100, []):
        try:
            d = dict(_pb(c))
        except (ValueError, IndexError):
            continue
        inner = {}
        if isinstance(d.get(3), list):
            inner = dict(dict(d[3]).get(2, [])) if isinstance(dict(d[3]).get(2), list) else {}
        code = d.get(1)
        target_assign.append({"fight_id": fight_id, "t_s": ts(t), "net_id": e,
                              "event": {102: "set", 103: "clear"}.get(code, f"code_{code}"),
                              "slot": d.get(2), "target_net_id": inner.get(2) if code == 102 else None,
                              "f1": inner.get(1) if code == 102 else None,
                              "f3": inner.get(3) if code == 102 else None})

    unit_props, shots, criticals, transport, economy, deploys = [], [], [], [], [], []
    bad_rpc = 0
    for t, p in other:
        head = p[:2]
        try:
            if head == b"\xdd\x00":  # property updates: 01 04, n, {entity, len, A2, {prop, type, value}}
                n, i = _varint(p, 6)
                for _ in range(n):
                    e, i = _varint(p, i)
                    ln, i = _varint(p, i)
                    q, i = p[i:i + ln], i + ln
                    if e // 2 not in units or not q or q[0] != 0xA2:
                        continue
                    j = 1
                    while j < len(q):
                        pr, j = _varint(q, j)
                        ty = q[j]
                        j += 1
                        if ty == 4:
                            v = struct.unpack_from("<f", q, j)[0]
                            j += 4
                        else:
                            v, j = _varint(q, j)
                        unit_props.append({"fight_id": fight_id, "t_s": ts(t), "net_id": e // 2,
                                           "prop": UNIT_PROPS.get(pr, f"prop{pr}"), "value": v})
            elif head == b"\xd2\x00":  # entity spawn: [ff 05][len][class][seq varint][net_id*2][owner*2][len][pb][x y z]
                b = p[4:]
                ln = b[2]
                cls = b[3:3 + ln]
                if cls == b"GhostRoot":  # deployment order: unit appears here ~3 s later
                    _, i = _varint(b, 3 + ln)
                    e, i = _varint(b, i)
                    own, i = _varint(b, i)
                    pl, i = _varint(b, i)
                    vals = defaultdict(list)
                    for f, v in _pb(b[i:i + pl]):
                        vals[f].append(v)
                    x, y, zz = struct.unpack_from("<3f", b, i + pl)
                    deploys.append({"fight_id": fight_id, "t_s": ts(t), "player_id": own // 2,
                                    "unit_type_id": vals[1][0] if vals[1] else None,
                                    "option_ids": ",".join(str(v) for v in vals[2] if isinstance(v, int)),
                                    "x": x, "y": y, "z": zz})
            elif head == b"\x02\x64":  # weapon fired
                e, body = _rpc(p)
                d = dict(_pb(body))
                inner = dict(dict(d.get(3, [])).get(1, [])) if isinstance(d.get(3), list) else {}
                shots.append({"fight_id": fight_id, "t_s": ts(t), "shooter_net_id": e,
                              "target_net_id": inner.get(6), "weapon_id": inner.get(3),
                              "shot_counter": inner.get(4), "ammo_left": inner.get(9),
                              "f1": inner.get(1), "f2": inner.get(2), "kind": d.get(1)})
            elif head == b"\x02\x18":  # critical-damage state as JSON text
                e, body = _rpc(p)
                a, z = body.find(b"{"), body.rfind(b"}")
                txt = body[a:z + 1].decode("utf-8", "replace") if 0 <= a < z else ""
                if txt:
                    try:
                        st = json.loads(txt)
                    except ValueError:
                        continue
                    criticals.append({"fight_id": fight_id, "t_s": ts(t), "net_id": e,
                                      **{k.lower(): v for k, v in st.items()}})
            elif head in (b"\x02\x32", b"\x02\x33"):  # embark / disembark (inferred)
                e, body = _rpc(p)
                d = dict(_pb(body))
                inner = dict(d.get(1, [])) if isinstance(d.get(1), list) else {}
                carrier = inner.get(1) if head == b"\x02\x33" else None
                transport.append({"fight_id": fight_id, "t_s": ts(t), "net_id": e,
                                  "event": "embark" if head == b"\x02\x33" else "disembark",
                                  "carrier_net_id": carrier if carrier in units else None})
            elif head == b"\x00\x78":  # per-player economy snapshot every 5 s (field meaning unknown)
                for f, v in _pb(p[4:]):
                    if f != 1 or not isinstance(v, list):
                        continue
                    d = dict(v)
                    vals = dict(d.get(2, [])) if isinstance(d.get(2), list) else {}
                    economy.append({"fight_id": fight_id, "t_s": ts(t), "player_id": d.get(1),
                                    **{f"f{k}": vals.get(k) for k in range(1, 7)}})
        except (ValueError, IndexError, struct.error):
            bad_rpc += 1

    stats = {"other_bad": bad_rpc, "d1_messages": n_msgs, "skipped_bytes": skipped, "offset_s": offset,
             "units_with_positions": len({r["net_id"] for r in positions})}
    return {"positions": positions, "paths": paths, "headings": headings,
            "targets": targets, "removals": removals, "unit_props": unit_props, "shots": shots,
            "criticals": criticals, "transport": transport, "economy": economy,
            "ammo": ammo, "target_assign": target_assign, "deploys": deploys}, stats
