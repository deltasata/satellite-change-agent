"""B14 final part: new snow places and MMFlood floods (protocol: docs/METHODS.md section 15).

    python -m eval.b14_exam records   # B12's record check for the new snow places
    python -m eval.b14_exam squares   # the MMFlood squares, by the protocol's fixed rules
    python -m eval.b14_exam build     # eval/benchmark_b14.jsonl

Same fields as exam v3. Snow places: source_set "S2", hard_type "T4". MMFlood: source_set "M".
Parts: B12's rule A3 by group; "sealed" groups stay sealed, all others are "final".
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.b12_exam import MAX_MOVES, NEAR_DAYS, NEAR_KM, ems_floods, gdacs_floods, km, part_of, periods  # noqa: E402
from eval.b14_snow_places import PLACES, YEARS  # noqa: E402
from eval.build_benchmark import fmt_ll  # noqa: E402

OUT = ROOT / "eval" / "benchmark_b14.jsonl"
RUNS = ROOT / "runs" / "b14"
MMF = ROOT / "data_cache" / "mmflood"
FIRST_DAY = "2018-01-01"
LEFT_OUT = {"EMSR314", "EMSR388"}       # Sen1Floods11 events already in the exam
SIZE_KM, COVER_MIN, YES_MIN = 5.0, 0.80, 0.05


def records() -> None:
    ems = ems_floods()
    cache: dict[str, list[dict]] = {}

    def near(lat, lon, d: date) -> list[dict]:
        key = f"{d.year}-{d.month:02d}"
        if key not in cache:
            cache[key] = gdacs_floods(d - timedelta(days=NEAR_DAYS + 31), d + timedelta(days=NEAR_DAYS + 31))
        hits = []
        for f in cache[key] + ems:
            s, e = date.fromisoformat(f["start"]), date.fromisoformat(f["end"] or f["start"])
            if s <= d + timedelta(days=NEAR_DAYS) and e >= d - timedelta(days=NEAR_DAYS) and km(lat, lon, f["lat"], f["lon"]) <= NEAR_KM:
                hits.append(dict(f, km=round(km(lat, lon, f["lat"], f["lon"]))))
        return hits

    out = {}
    for pid, lat, lon, month, what in PLACES:
        days, log = [], []
        for y in YEARS:
            dd = None
            for move in range(MAX_MOVES + 1):
                dd = date(y + move, month, 15)
                if dd > date.today() - timedelta(days=30):
                    log.append(f"{dd}: too recent")
                    dd = None
                    break
                hits = near(lat, lon, dd)
                if not hits:
                    break
                log.append(f"{dd}: rejected, " + "; ".join(f"{h['source']} {h['name']} {h['start']}..{h['end']} at {h['km']} km" for h in hits))
                dd = None
            days.append(dd.isoformat() if dd else None)
        out[pid] = dict(days=days, log=log)
        print(f"{pid:14s} {days} {'(' + str(len(log)) + ' moved)' if log else ''}", flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "records.json").write_text(json.dumps(dict(made=time.strftime("%Y-%m-%d %H:%M"), ems_floods=len(ems), places=out), indent=1))


def square_share(mask_path: str) -> dict | None:
    """The 5 km square centred on the tile's centre: how much of it the tile covers, and its flooded share."""
    import numpy as np
    import rasterio
    with rasterio.open(mask_path) as r:
        b = r.bounds
        lat, lon = (b.bottom + b.top) / 2, (b.left + b.right) / 2
        dlat = SIZE_KM / 2 / 111.32
        dlon = SIZE_KM / 2 / (111.32 * math.cos(math.radians(lat)))
        row0, col0 = r.index(lon - dlon, lat + dlat)
        row1, col1 = r.index(lon + dlon, lat - dlat)
        want = (row1 - row0) * (col1 - col0)
        m = r.read(1)
        sub = m[max(row0, 0):min(row1, m.shape[0]), max(col0, 0):min(col1, m.shape[1])]
        if not want or not sub.size:
            return None
        return dict(lat=round(lat, 5), lon=round(lon, 5), cover=round(sub.size / want, 3),
                    flooded=round(float((sub == 1).mean()), 4))


def squares() -> None:
    """Per activation from FIRST_DAY (except LEFT_OUT): the two tiles with the largest flooded share >= 0.05 ("yes")
    and the tile with flooded share 0 whose name has the smallest SHA-1 code ("no"). Tile covers >= 80 % of the square."""
    import numpy as np
    acts = json.loads((MMF / "extracted" / "activations.json").read_text())
    tiles: dict[str, list[dict]] = {}
    for f in sorted(glob.glob(str(MMF / "s1rtc" / "*.npz"))):
        tile = Path(f).stem
        code = tile.split("-")[0]
        a = acts.get(code)
        if a is None or code in LEFT_OUT or a["start"][:10] < FIRST_DAY:
            continue
        mask = MMF / "extracted" / "mmflood" / "-".join(tile.split("-")[:2]) / "mask" / f"{tile}.tif"
        if not mask.exists():
            continue
        s = square_share(str(mask))
        if s is None or s["cover"] < COVER_MIN:
            continue
        day = str(np.load(f)["date"])[:10]
        tiles.setdefault(code, []).append(dict(s, tile=tile, day=day))
    out = []
    for code in sorted(tiles):
        ts = tiles[code]
        yes = sorted([t for t in ts if t["flooded"] >= YES_MIN], key=lambda t: (-t["flooded"], t["tile"]))[:2]
        no = sorted([t for t in ts if t["flooded"] == 0], key=lambda t: hashlib.sha1(t["tile"].encode()).hexdigest())[:1]
        for t in yes:
            out.append(dict(t, code=code, expected="yes"))
        for t in no:
            out.append(dict(t, code=code, expected="no"))
        print(f"{code} {acts[code]['country'][:22]:22s} tiles {len(ts):3d}  yes {[(t['tile'], t['flooded']) for t in yes]}  "
              f"no {[t['tile'] for t in no]}", flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "mmflood_squares.json").write_text(json.dumps(out, indent=1))
    print(f"{len(tiles)} activations, {sum(t['expected'] == 'yes' for t in out)} yes, {sum(t['expected'] == 'no' for t in out)} no")


def build() -> None:
    def part(group: str) -> str:
        return "sealed" if part_of(group) == "sealed" else "final"

    rec = json.loads((RUNS / "records.json").read_text())["places"]
    acts = json.loads((MMF / "extracted" / "activations.json").read_text())
    qs = []
    for pid, lat, lon, month, what in PLACES:
        group = f"place_{pid}"
        if None in rec[pid]["days"]:
            print(f"dropped: {pid} ({rec[pid]['days']})")
            continue
        for k, day in enumerate(rec[pid]["days"]):
            qs.append(dict(
                id=f"snow2_{pid}_{k}", category="flood", expected="no", scored=True, label_value=None, source_set="S2",
                hard_type="T4", cluster=group, part=part(group),
                question=(f"Was the 5 km x 5 km area centred on {fmt_ll(lat, lon)} ({what}) flooded around {day}, "
                          f"compared with the weeks before?"),
                reference=dict(kind="flood", lat=lat, lon=lon, size_km=5.0, **periods(date.fromisoformat(day))),
                source=(f"B14 snow place: {what}; no flood in GDACS or Copernicus EMS within {NEAR_KM:.0f} km and "
                        f"{NEAR_DAYS} days" + (f" (moved: {'; '.join(rec[pid]['log'])})" if rec[pid]["log"] else ""))))
    for t in json.loads((RUNS / "mmflood_squares.json").read_text()):
        group = f"mmflood_{t['code']}"
        where = acts[t["code"]]["country"]
        qs.append(dict(
            id=f"mmf_{t['tile']}", category="flood", expected=t["expected"], scored=True, label_value=t["flooded"],
            source_set="M", cluster=group, part=part(group),
            question=(f"Was the 5 km x 5 km area centred on {fmt_ll(t['lat'], t['lon'])} ({where}) flooded around {t['day']}, "
                      f"compared with the weeks before?"),
            reference=dict(kind="flood", lat=t["lat"], lon=t["lon"], size_km=5.0, **periods(date.fromisoformat(t["day"]))),
            source=(f"MMFlood tile {t['tile']} (Copernicus EMS {t['code']}): flooded share of the square {t['flooded']:.4f}, "
                    f"tile covers {t['cover']:.0%} of it; day of the radar image the map was drawn from")))
    OUT.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs))
    from collections import Counter
    print(Counter((q["source_set"], q["part"], q["expected"]) for q in qs), f"{len(qs)} questions -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    {"records": records, "squares": squares, "build": build}[sys.argv[1]]()
