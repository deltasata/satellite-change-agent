"""B11: the second review's quick checks (docs/METHODS.md section 14).

    source activate.sh
    python -m experiments.b11_checks sizes [workers]   # part A: 58 exam questions at their size and at 5 km
    python -m experiments.b11_checks munich            # part B: where the changed pixels of Olympiapark lie
    python -m experiments.b11_checks forest            # part C2: Novo Progresso 2019 vs 2024, both burn networks
    python -m experiments.b11_checks report            # the numbers of part A
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.b6_exam import extra_arguments, questions  # noqa: E402

RUNS = ROOT / "runs" / "b11"
CATEGORIES = ("construction", "stable", "any_change", "vegetation_loss")
SAP_GARDEN = (48.16988, 11.54098)       # Wikipedia: 48°10′11.57″N 11°32′27.53″E


def chosen() -> list[dict]:
    return [q for q in questions() if q["category"] in CATEGORIES and q["reference"]]


def jobs() -> list[tuple[str, float]]:
    out = []
    for q in chosen():
        out.append((q["id"], q["reference"]["size_km"]))
        if q["reference"]["size_km"] != 5.0:
            out.append((q["id"], 5.0))
    return out


def measure(job: tuple[str, float]) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    from core.measure import measure_change
    qid, size = job
    q = next(x for x in questions() if x["id"] == qid)
    ref = q["reference"]
    t0 = time.time()
    try:
        r = measure_change(lat=ref["lat"], lon=ref["lon"], kind=ref["kind"], size_km=size,
                           before_start=ref["before"][0], before_end=ref["before"][1],
                           after_start=ref["after"][0], after_end=ref["after"][1], **extra_arguments(q))
        m = r.measurement or {}
        out = dict(answer=r.answer, changed_fraction=m.get("changed_fraction"), changed_area_km2=m.get("changed_area_km2"),
                   usable=m.get("fraction_pixels_usable"), detector=r.change_detector, reason=r.reason)
    except ValueError as e:
        out = dict(answer="cannot_tell", error=str(e)[:200])
    return dict(id=qid, size_km=size, exam_size=size == q["reference"]["size_km"], seconds=round(time.time() - t0), **out)


def sizes(workers: int = 12) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    dest = RUNS / "sizes.json"
    done = {(r["id"], r["size_km"]): r for r in json.loads(dest.read_text())} if dest.exists() else {}
    todo = [j for j in jobs() if j not in done]
    print(f"{len(todo)} measurements to do ({len(done)} done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for k, r in enumerate(pool.map(measure, todo), 1):
            done[(r["id"], r["size_km"])] = r
            dest.write_text(json.dumps(list(done.values()), indent=1, default=str))
            if k % 10 == 0:
                print(f"  {k}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"done: {len(done)} measurements, {time.time() - t0:.0f} s")


def stored() -> dict[str, str]:
    """Today's exam answers as stored: construction-type questions from B9 (avenue 1, adopted), fires from B6."""
    out = {r["id"]: r["answer"] for r in json.loads((ROOT / "runs/b6/exam.json").read_text())}
    out.update({r["id"]: r["answer"] for r in json.loads((ROOT / "runs/b9/exam_terramind+water_B.json").read_text())})
    return out


def report() -> None:
    rows = json.loads((RUNS / "sizes.json").read_text())
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})["exam" if r["exam_size"] else "5km"] = r
    old = stored()
    qs = {q["id"]: q for q in chosen()}
    print("Repeat of the stored answers at the exam size:")
    diff = [(i, old.get(i), d["exam"]["answer"]) for i, d in by.items() if old.get(i) != d["exam"]["answer"]]
    print("  all the same" if not diff else "\n".join(f"  DIFFERENT {i}: stored {a}, now {b}" for i, a, b in diff))
    for cat in CATEGORIES:
        ids = [i for i in by if qs[i]["category"] == cat]
        right = {k: sum(by[i][k if k in by[i] else "exam"]["answer"] == qs[i]["expected"] for i in ids) for k in ("exam", "5km")}
        print(f"\n{cat}: {len(ids)} questions; right at the exam size {right['exam']}, at 5 km {right['5km']}")
        for i in ids:
            e, f = by[i]["exam"], by[i].get("5km", by[i]["exam"])
            flag = "  FLIPS" if e["answer"] != f["answer"] else ""
            print(f"  {i:32s} {qs[i]['reference']['size_km']:.0f} km: {e['answer']:11s} {e.get('changed_fraction')!s:7s} "
                  f"{e.get('changed_area_km2')!s:6s} km2 | 5 km: {f['answer']:11s} {f.get('changed_fraction')!s:7s} "
                  f"{f.get('changed_area_km2')!s:6s} km2 [{f.get('detector')}]{flag}")


def munich() -> None:
    """Part B: the changed pixels of the Olympiapark square, and their distance from the arena's point."""
    import numpy as np
    from pyproj import Transformer
    from core import tools
    from core.measure import CHANGE_DETECTOR, CLOUD_DETECTOR, BANDS7
    from core.models.baseline import detect_change_timeseries
    q = next(x for x in questions() if x["id"] == "stable_munich_olympiapark")
    ref = q["reference"]
    from datetime import date
    area = dict(lat=ref["lat"], lon=ref["lon"], size_km=ref["size_km"])
    (b0, b1), (a0, a1) = ([date.fromisoformat(d) for d in ref[k]] for k in ("before", "after"))
    b = tools.cloud_mask_and_stack(start=b0, end=b1, bands=BANDS7, cloud=CLOUD_DETECTOR, **area)
    a = tools.cloud_mask_and_stack(start=a0, end=a1, bands=BANDS7, cloud=CLOUD_DETECTOR, **area)
    c = tools.detect_change(b.cube_id, a.cube_id, change=CHANGE_DETECTOR)
    ds, wb, wa = tools._combined(b.cube_id, a.cube_id)
    r = detect_change_timeseries(ds, wb, wa, change=CHANGE_DETECTOR)
    ch = r["_changed"]
    crs = tools._load_cube(b.cube_id).attrs["crs"]
    to = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    sx, sy = to.transform(SAP_GARDEN[1], SAP_GARDEN[0])
    xs, ys = np.meshgrid(ds.x.values, ds.y.values)
    inside = ds.x.values.min() <= sx <= ds.x.values.max() and ds.y.values.min() <= sy <= ds.y.values.max()
    dist = np.hypot(xs - sx, ys - sy)
    n = int(ch.sum())
    near = int((ch & (dist <= 300)).sum())
    out = dict(changed_fraction=c.changed_fraction, changed_area_km2=c.changed_area_km2, changed_pixels=n,
               arena_inside_square=bool(inside), arena_distance_to_centre_m=round(float(math.hypot(
                   sx - ds.x.values.mean(), sy - ds.y.values.mean()))),
               changed_within_300m=near, share_within_300m=round(near / n, 3) if n else None,
               changed_centroid_distance_m=round(float(np.hypot(xs[ch].mean() - sx, ys[ch].mean() - sy))) if n else None,
               figure=tools.render_evidence(c.result_id, "construction at Munich Olympiapark (exam question)",
                                            cloud=CLOUD_DETECTOR).path)
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / "munich_changed.npz", changed=ch, x=ds.x.values, y=ds.y.values, sap=np.array([sx, sy]))
    (RUNS / "munich.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def forest() -> None:
    """Part C2: a two-year forest-loss question (the live page's Novo Progresso example) with both burn networks.
    A look, not a test: there is no label."""
    import core.measure as M
    lat, lon = -7.148, -55.381
    periods = (("2019-06-01", "2019-08-31"), ("2024-06-01", "2024-08-31"))   # the live page's dry months south of the equator
    out = {}
    for name, days in (("burn-utae (outside its training dates; the old route)", (-10**6, 10**6)),
                       ("burn-unet (the new route)", M.SERIES_DAYS)):
        M.SERIES_DAYS = days
        r = M.measure_change(lat=lat, lon=lon, kind="vegetation_loss", size_km=5.0,
                             before_start=periods[0][0], before_end=periods[0][1],
                             after_start=periods[1][0], after_end=periods[1][1])
        m = r.measurement or {}
        out[name] = dict(answer=r.answer, detector=r.change_detector, changed_fraction=m.get("changed_fraction"),
                         changed_area_km2=m.get("changed_area_km2"), usable=m.get("fraction_pixels_usable"),
                         clear_before=r.n_clear_images_before, clear_after=r.n_clear_images_after, reason=r.reason,
                         figure=r.figure)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "forest.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"sizes": lambda: sizes(int(sys.argv[2]) if len(sys.argv) > 2 else 12), "munich": munich, "forest": forest,
     "report": report}[sys.argv[1]]()
