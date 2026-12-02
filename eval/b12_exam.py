"""B12 part A: exam v3 for floods (docs/METHODS.md section 14).

    source activate.sh
    python -m eval.b12_exam records    # part A2's record check: GDACS and Copernicus EMS floods near each place
    python -m eval.b12_exam build      # eval/benchmark_b12.jsonl: A1 (Sen1Floods11 chips) and A2 (hard places)

Each question has the fields of the present exam, plus `part` (tuning, final or sealed), `label_value`
(A1: the labelled flooded share) and `scored` (False for the grey A1 chips).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import urllib.request
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.b12_hard_places import FIXED_DAYS, PLACES, SNOW_FARM_YEARS  # noqa: E402
from eval.build_benchmark import EVENT_NAMES, S1F, fmt_ll  # noqa: E402

OUT = ROOT / "eval" / "benchmark_b12.jsonl"
RECORDS = ROOT / "runs" / "b12" / "records.json"
NEAR_KM, NEAR_DAYS, MAX_MOVES = 300.0, 45, 2
YES_MIN, NO_MAX = 0.05, 0.005


def part_of(group: str) -> str:
    """A3: the first 8 hexadecimal digits of the group's SHA-1, modulo 5: 0-1 tuning, 2-3 final, 4 sealed."""
    k = int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) % 5
    return "tuning" if k < 2 else "final" if k < 4 else "sealed"


def km(lat1, lon1, lat2, lon2) -> float:
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return 6371.0 * math.acos(max(-1.0, min(1.0, c)))


def first_days(place) -> list[date]:
    pid, typ, lat, lon, month, _ = place
    if typ in FIXED_DAYS:
        return [date.fromisoformat(d) for d in FIXED_DAYS[typ]]
    return [date(y, month, 15) for y in SNOW_FARM_YEARS]


def _get(url: str) -> dict | None:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "eo-exam-check"}), timeout=90) as r:
                body = r.read()
                return json.loads(body) if body else None
        except Exception as e:
            print(f"  retry {attempt + 1}: {type(e).__name__} {url[:90]}", flush=True)
            time.sleep(5)
    raise RuntimeError(f"could not read {url}")


def gdacs_floods(d0: date, d1: date) -> list[dict]:
    out, page = [], 1
    while True:
        d = _get(f"https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH?eventlist=FL"
                 f"&fromDate={d0}&toDate={d1}&pagesize=100&pagenumber={page}")
        feats = (d or {}).get("features", [])
        for f in feats:
            p = f["properties"]
            lon, lat = f["geometry"]["coordinates"][:2]
            out.append(dict(source="GDACS", id=p.get("eventid"), name=p.get("name"), lat=lat, lon=lon,
                            start=p.get("fromdate", "")[:10], end=p.get("todate", "")[:10]))
        if len(feats) < 100:
            return out
        page += 1


def ems_floods() -> list[dict]:
    d = _get("https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api/public-activations-info/?limit=1000")
    out = []
    for a in d["results"]:
        if "flood" not in (a.get("category") or "").lower() or not a.get("centroid"):
            continue
        lon, lat = (float(v) for v in a["centroid"].removeprefix("POINT (").rstrip(")").split())
        day = a["eventTime"][:10]
        out.append(dict(source="EMS", id=a["code"], name=a["name"], lat=lat, lon=lon, start=day, end=day))
    return out


def records() -> None:
    """For each place: its two days after the record check, and every flood that moved a day."""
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
    for place in PLACES:
        pid, typ, lat, lon, month, what = place
        days, log = [], []
        for d in first_days(place):
            for move in range(MAX_MOVES + 1):
                dd = d.replace(year=d.year + move)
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
        print(f"{pid:24s} {days} {'(' + str(len(log)) + ' moved)' if log else ''}", flush=True)
    RECORDS.parent.mkdir(parents=True, exist_ok=True)
    RECORDS.write_text(json.dumps(dict(made=time.strftime("%Y-%m-%d %H:%M"), ems_floods=len(ems), places=out), indent=1))


def periods(d: date) -> dict:
    return dict(before=[str(d - timedelta(days=60)), str(d - timedelta(days=10))],
                after=[str(d - timedelta(days=3)), str(d + timedelta(days=3))])


def a1() -> list[dict]:
    rows = [r for r in json.loads(S1F.read_text()) if r["event"] != "India" and r["valid_frac"] >= 0.8]
    out = []
    for r in sorted(rows, key=lambda r: r["chip"]):
        f = r["flood_frac"]
        lat, lon = (r["bbox"][1] + r["bbox"][3]) / 2, (r["bbox"][0] + r["bbox"][2]) / 2
        d = date.fromisoformat(r["date"])
        group = f"flood_{r['event']}"
        out.append(dict(
            id=f"s1f_{r['chip']}", category="flood", expected="yes" if f >= YES_MIN else "no" if f <= NO_MAX else "grey",
            scored=f >= YES_MIN or f <= NO_MAX, label_value=round(f, 4), source_set="A1", cluster=group, part=part_of(group),
            question=(f"Was the 5 km x 5 km area centred on {fmt_ll(lat, lon)} ({EVENT_NAMES[r['event']]}) flooded around "
                      f"{d.isoformat()}, compared with the weeks before?"),
            reference=dict(kind="flood", lat=round(lat, 5), lon=round(lon, 5), size_km=5.0, **periods(d)),
            source=(f"Sen1Floods11 hand label {r['chip']}: flooded share (water outside JRC permanent water) {f:.4f}, "
                    f"permanent water {r['perm_frac']:.4f}, labelled share of the chip {r['valid_frac']:.2f}")))
    return out


def a2() -> list[dict]:
    rec = json.loads(RECORDS.read_text())["places"]
    out = []
    for pid, typ, lat, lon, month, what in PLACES:
        group = f"place_{pid}"
        if None in rec[pid]["days"]:        # a day that could not be moved within MAX_MOVES years: the place is dropped
            print(f"dropped: {pid} ({rec[pid]['days']})")
            continue
        for k, day in enumerate(rec[pid]["days"]):
            d = date.fromisoformat(day)
            out.append(dict(
                id=f"hard_{pid}_{k}", category="flood", expected="no", scored=True, label_value=None, source_set="A2",
                hard_type=typ, cluster=group, part=part_of(group),
                question=(f"Was the 5 km x 5 km area centred on {fmt_ll(lat, lon)} ({what}) flooded around {day}, "
                          f"compared with the weeks before?"),
                reference=dict(kind="flood", lat=lat, lon=lon, size_km=5.0, **periods(d)),
                source=(f"B12 hard place, type {typ}: {what}; no flood in GDACS or Copernicus EMS within {NEAR_KM:.0f} km "
                        f"and {NEAR_DAYS} days" + (f" (moved: {'; '.join(rec[pid]['log'])})" if rec[pid]["log"] else ""))))
    return out


def build() -> None:
    qs = a1() + a2()
    OUT.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs))
    from collections import Counter
    c = Counter((q["source_set"], q["part"], q["expected"]) for q in qs)
    for k in sorted(c):
        print(k, c[k])
    print("groups per part:", Counter(part for _, part in {(q["cluster"], q["part"]) for q in qs}))
    print(f"{len(qs)} questions -> {OUT.relative_to(ROOT)}")




# ---------------------------------------------------------------- part C: forest loss between two years (Hansen GFC)

HANSEN = ROOT / "data_cache" / "hansen"
TILES = ("10S_070W", "00N_110E", "60N_010E", "50N_130W")     # the protocol's order
FOREST_OUT = ROOT / "eval" / "benchmark_b12_forest.jsonl"


def seasons(y1: int, y2: int, lat: float) -> tuple[list[str], list[str]]:
    """As the live page: June-August if lat >= 23.5 or -23.5 < lat < 0, else December-February."""
    if lat >= 23.5 or -23.5 < lat < 0:
        return [f"{y1}-06-01", f"{y1}-08-31"], [f"{y2}-06-01", f"{y2}-08-31"]
    return [f"{y1 - 1}-12-01", f"{y1}-02-28"], [f"{y2 - 1}-12-01", f"{y2}-02-28"]


def forest() -> None:
    import numpy as np
    import rasterio
    from rasterio.windows import from_bounds
    rng = np.random.default_rng(12)
    out = []
    for tile in TILES:
        n0 = int(tile[:2]) * (1 if tile[2] == "N" else -1)
        w0 = int(tile[4:7]) * (1 if tile[7] == "E" else -1)
        tc = rasterio.open(HANSEN / f"Hansen_GFC-2024-v1.12_treecover2000_{tile}.tif")
        ly = rasterio.open(HANSEN / f"Hansen_GFC-2024-v1.12_lossyear_{tile}.tif")
        want = {"yes": 10, "no": 10}
        got = {"yes": 0, "no": 0}
        draws = 0
        while draws < 3000 and (got["yes"] < want["yes"] or got["no"] < want["no"]):
            lat = n0 - 10 * rng.random()
            lon = w0 + 10 * rng.random()
            y1 = (2019, 2020, 2021)[draws % 3]
            draws += 1
            dlat, dlon = 2.5 / 111.32, 2.5 / (111.32 * math.cos(math.radians(lat)))
            box = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
            if not (w0 <= box[0] and box[2] <= w0 + 10 and n0 - 10 <= box[1] and box[3] <= n0):
                continue
            t = tc.read(1, window=from_bounds(*box, tc.transform))
            if t.size == 0 or (t >= 50).mean() < 0.5:
                continue
            ly_ = ly.read(1, window=from_bounds(*box, ly.transform))
            before, after = seasons(y1, y1 + 2, lat)
            b_end, a_start = date.fromisoformat(before[1]), date.fromisoformat(after[0])
            between = [y for y in range(2001, 2025) if date(y, 1, 1) > b_end and date(y, 12, 31) < a_start]
            edge = [y for y in range(2001, 2025) if y not in between and date(y, 12, 31) >= date.fromisoformat(before[0])
                    and date(y, 1, 1) <= date.fromisoformat(after[1])]
            share_between = float(np.isin(ly_, [y - 2000 for y in between]).mean())
            share_all = float(np.isin(ly_, [y - 2000 for y in between + edge]).mean())
            label = "yes" if share_between >= 0.03 else "no" if share_all <= 0.003 else None
            if label is None or got[label] >= want[label]:
                continue
            got[label] += 1
            group = f"hansen_{tile}"
            out.append(dict(
                id=f"forest_{tile}_{len(out):03d}", category="vegetation_loss", expected=label, scored=True,
                label_value=round(share_between, 4), source_set="C", cluster=group, part="forest",
                question=(f"Was there forest loss in the 5 km x 5 km area centred on {fmt_ll(lat, lon)} between "
                          f"{before[0]}..{before[1]} and {after[0]}..{after[1]}?"),
                reference=dict(kind="vegetation_loss", lat=round(lat, 5), lon=round(lon, 5), size_km=5.0,
                               before=before, after=after),
                source=(f"Hansen GFC 2024 v1.12, tile {tile}, draw {draws}: loss in {between} on {share_between:.4f} of the "
                        f"square; loss in {between + edge} on {share_all:.4f}; tree cover >= 50 % in 2000 on "
                        f"{float((t >= 50).mean()):.2f}")))
        print(f"{tile}: {got} after {draws} draws", flush=True)
    FOREST_OUT.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in out))
    print(f"{len(out)} questions -> {FOREST_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    {"records": records, "build": build, "forest": lambda: forest()}[sys.argv[1]]()
