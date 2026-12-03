"""B13 snow test: the new snow places as flood questions (protocol: docs/METHODS.md section 15).

    python -m eval.b13_snow records   # B12's record check (GDACS and Copernicus EMS floods near each place and day)
    python -m eval.b13_snow build     # eval/benchmark_b13_snow.jsonl

Same fields as exam v3 (eval/benchmark_b12.jsonl); source_set "S", hard_type "T4" (first snow).
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.b12_exam import MAX_MOVES, NEAR_DAYS, NEAR_KM, ems_floods, gdacs_floods, km, part_of, periods  # noqa: E402
from eval.b13_snow_places import PLACES, YEARS  # noqa: E402
from eval.build_benchmark import fmt_ll  # noqa: E402

OUT = ROOT / "eval" / "benchmark_b13_snow.jsonl"
RECORDS = ROOT / "runs" / "b13" / "records.json"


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
    RECORDS.parent.mkdir(parents=True, exist_ok=True)
    RECORDS.write_text(json.dumps(dict(made=time.strftime("%Y-%m-%d %H:%M"), ems_floods=len(ems), places=out), indent=1))


def build() -> None:
    rec = json.loads(RECORDS.read_text())["places"]
    qs = []
    for pid, lat, lon, month, what in PLACES:
        group = f"place_{pid}"
        if None in rec[pid]["days"]:
            print(f"dropped: {pid} ({rec[pid]['days']})")
            continue
        for k, day in enumerate(rec[pid]["days"]):
            qs.append(dict(
                id=f"snow_{pid}_{k}", category="flood", expected="no", scored=True, label_value=None, source_set="S",
                hard_type="T4", cluster=group, part=part_of(group),
                question=(f"Was the 5 km x 5 km area centred on {fmt_ll(lat, lon)} ({what}) flooded around {day}, "
                          f"compared with the weeks before?"),
                reference=dict(kind="flood", lat=lat, lon=lon, size_km=5.0, **periods(date.fromisoformat(day))),
                source=(f"B13 snow place: {what}; no flood in GDACS or Copernicus EMS within {NEAR_KM:.0f} km and "
                        f"{NEAR_DAYS} days" + (f" (moved: {'; '.join(rec[pid]['log'])})" if rec[pid]["log"] else ""))))
    OUT.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs))
    from collections import Counter
    print(Counter(q["part"] for q in qs), f"{len(qs)} questions -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    {"records": records, "build": build}[sys.argv[1]]()
