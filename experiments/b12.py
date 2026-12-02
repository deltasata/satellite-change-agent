"""B12 (docs/METHODS.md section 14).

    source activate.sh
    python -m experiments.b12 measure [workers]   # part B1: today's answer and the per-pixel maps of every question
    python -m experiments.b12 tune                # part B3: the 225 rules on the tuning part
    python -m experiments.b12 final               # part B4: the chosen rule on the final part and the present exam
    python -m experiments.b12 forest [workers]    # part C: forest loss between two years, Hansen labels

Questions measured in B1: exam v3's tuning and final parts (eval/benchmark_b12.jsonl; the sealed part is not
touched), and the present exam's flood-type questions in the form of the flood-month test (the 38 flood "yes"
and the flood "no" with their exam periods; the 26 stable places asked as floods on the 15th of their
after-period's month).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.b6_exam import extra_arguments  # noqa: E402
from experiments.b6_exam import questions as exam_questions  # noqa: E402

RUNS = ROOT / "runs" / "b12"
MAPS = RUNS / "maps"


def exam_v3(parts=("tuning", "final")) -> list[dict]:
    return [q for q in map(json.loads, (ROOT / "eval" / "benchmark_b12.jsonl").open()) if q["part"] in parts]


def present_exam() -> list[dict]:
    """The present exam's flood-type questions, as in the flood-month test (sets P, N1, N2)."""
    out = []
    for q in exam_questions():
        if q["category"] == "flood" and q["expected"] in ("yes", "no") and q["reference"]:
            out.append(dict(q, source_set="exam", scored=True, part="exam"))
        elif q["category"] == "stable" and q["reference"]:
            ref = q["reference"]
            d = date.fromisoformat(ref["after"][0]).replace(day=15)
            from core.measure import event_periods
            (b0, b1), (a0, a1) = event_periods(d)
            out.append(dict(q, source_set="exam", scored=True, part="exam", expected="no",
                            reference=dict(ref, kind="flood", before=[str(b0), str(b1)], after=[str(a0), str(a1)])))
    return out


def all_questions() -> list[dict]:
    qs = exam_v3() + present_exam()
    seen, out = set(), []
    for q in qs:
        if q["id"] not in seen:
            seen.add(q["id"])
            out.append(q)
    return out


def jrc_occurrence(bbox: list[float] | None = None, crs: str | None = None, x=None, y=None, shape=None):
    """JRC Global Surface Water occurrence (% of months with water, 1984-2020) on the same pixels.
    Either the optical cube's pixel centres (x, y, crs), or the radar call's (bbox, crs, 10 m). 255 = no data."""
    import numpy as np
    import odc.stac
    import planetary_computer as pc
    import pystac_client
    from odc.geo.geobox import GeoBox
    from affine import Affine
    if x is not None:
        rx, ry = float(x[1] - x[0]), float(y[1] - y[0])
        gbox = GeoBox((len(y), len(x)), Affine(rx, 0, float(x[0]) - rx / 2, 0, ry, float(y[0]) - ry / 2), crs)
        w, s, e, n = gbox.geographic_extent.boundingbox
        kw = dict(geobox=gbox)
    else:
        w, s, e, n = bbox
        kw = dict(bbox=bbox, crs=crs, resolution=10)
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    items = list(cat.search(collections=["jrc-gsw"], bbox=[w, s, e, n]).items())
    if not items:
        return None
    occ = odc.stac.load(items, bands=["occurrence"], resampling="nearest", fail_on_error=True, **kw)
    occ = occ["occurrence"].max("time").values if "time" in occ.dims else occ["occurrence"].values
    occ = np.asarray(occ)
    if shape is not None and occ.shape != tuple(shape):
        raise ValueError(f"JRC grid {occ.shape} differs from the water maps' {tuple(shape)}")
    return occ


def measure(q: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    import numpy as np
    import core.measure as M
    import core.models.water as W
    from core import tools
    from core.models.baseline import detect_change_timeseries
    ref = q["reference"]
    seen: dict = {}
    orig_dc, orig_radar, orig_rwf = tools.detect_change, M.radar_answer, W.radar_water_fraction

    def dc(b, a, water="ndwi", change="rule"):
        seen["optical"] = (b, a, water, change)
        return orig_dc(b, a, water=water, change=change)

    def ra(out, steps, bbox, periods, fold="ALL"):
        seen["radar_bbox"] = bbox
        return orig_radar(out, steps, bbox, periods, fold)

    def rwf(before, after, fold="ALL"):
        """The same arithmetic as core.models.water.radar_water_fraction, keeping the maps (the network runs once)."""
        pb, pa = W.radar_water_maps(before, after, fold)
        seen["radar"] = (pb, pa)
        usable = np.isfinite(pb) & np.isfinite(pa)
        if not usable.any():
            return None, None, 0.0
        return float((pb[usable] > 0.5).mean()), float((pa[usable] > 0.5).mean()), float(usable.mean())
    tools.detect_change, M.radar_answer, W.radar_water_fraction = dc, ra, rwf
    t0 = time.time()
    row = dict(id=q["id"], source_set=q["source_set"], part=q["part"], cluster=q["cluster"], expected=q["expected"],
               scored=q["scored"], label_value=q.get("label_value"), hard_type=q.get("hard_type"))
    try:
        r = M.measure_change(lat=ref["lat"], lon=ref["lon"], kind="flood", size_km=ref["size_km"],
                             before_start=ref["before"][0], before_end=ref["before"][1],
                             after_start=ref["after"][0], after_end=ref["after"][1],
                             **{k: v for k, v in extra_arguments(q).items() if k in ("water", "radar")})
        m = r.measurement or {}
        row.update(answer=r.answer, sensor=r.sensor, reason=r.reason, rule=r.rule,
                   water_before=m.get("water_fraction_before"), water_after=m.get("water_fraction_after"),
                   usable=m.get("fraction_pixels_usable", m.get("usable_fraction")))
        maps = None
        if r.sensor == "optical":
            b, a, water, change = seen["optical"]
            ds, wb, wa = tools._combined(b, a)
            d = detect_change_timeseries(ds, wb, wa, water=water, change=change)
            wb_, wa_, us = d["_water_before"], d["_water_after"], d["_usable"]
            occ = jrc_occurrence(crs=tools._load_cube(b).attrs["crs"], x=ds.x.values, y=ds.y.values, shape=wb_.shape)
            px = abs(float(ds.x[1] - ds.x[0]) * float(ds.y[1] - ds.y[0]))
            maps = dict(water_before=wb_, water_after=wa_, usable=us)
        elif r.sensor == "radar":
            pb, pa = seen["radar"]
            us = np.isfinite(pb) & np.isfinite(pa)
            bbox = seen["radar_bbox"]
            lat, lon = (bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2
            epsg = (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1      # as core/data/radar.py
            occ = jrc_occurrence(bbox=bbox, crs=f"EPSG:{epsg}", shape=pb.shape)
            px = 100.0
            maps = dict(water_before=np.where(us, pb > 0.5, False), water_after=np.where(us, pa > 0.5, False), usable=us)
        if maps is not None:
            MAPS.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(MAPS / f"{q['id']}.npz", **maps, occurrence=occ if occ is not None else np.full(maps["usable"].shape, 255, np.uint8),
                                pixel_m2=np.array(px))
            row["maps"] = True
            row["jrc"] = occ is not None
    except ValueError as e:
        row.update(answer="cannot_tell", error=str(e)[:200])
    except Exception as e:      # recorded, not hidden: such a question is reported as failed
        row.update(answer="failed", error=f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        tools.detect_change, M.radar_answer, W.radar_water_fraction = orig_dc, orig_radar, orig_rwf
    row["seconds"] = round(time.time() - t0)
    return row


def run_measure(workers: int = 12) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    dest = RUNS / "measured.json"
    done = {r["id"]: r for r in json.loads(dest.read_text())} if dest.exists() else {}
    todo = [q for q in all_questions() if q["id"] not in done or done[q["id"]]["answer"] == "failed"]
    print(f"{len(todo)} questions to measure ({len(done)} done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for k, r in enumerate(pool.map(measure, todo), 1):
            done[r["id"]] = r
            dest.write_text(json.dumps(list(done.values()), indent=1, default=str))
            if k % 10 == 0 or r["answer"] == "failed":
                print(f"  {k}/{len(todo)} ({time.time() - t0:.0f} s){' FAILED ' + r['id'] + ': ' + r['error'] if r['answer'] == 'failed' else ''}", flush=True)
    print(f"done: {len(done)} questions, {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- part B: the candidate rules

O_VALUES = (None, 75, 50, 25, 10)          # JRC occurrence (%) from which a pixel is "known water"; None = off
W_VALUES = (0, 30, 60)                     # widening of known water, metres
P_VALUES = (0.0, 0.01, 0.05)               # smallest patch kept, km²
A_VALUES = (0.1, 0.25, 0.5, 1.0, 1.5)      # kept new water needed for "yes", km²


def rules() -> list[tuple]:
    return [(o, w, p, a) for o in O_VALUES for w in W_VALUES for p in P_VALUES for a in A_VALUES]


def patch_areas(qid: str) -> dict:
    """For every (o, w): the areas (km²) of the patches of new water outside known water; and the share of
    new water on the seen ground without JRC (the second reference rule)."""
    import numpy as np
    from scipy import ndimage
    z = np.load(MAPS / f"{qid}.npz")
    wb, wa, us, occ, px = z["water_before"], z["water_after"], z["usable"], z["occurrence"], float(z["pixel_m2"])
    new = wa & ~wb & us
    out = {"pixel_share": float(new.sum() / max(1, us.sum()))}
    step = round(px ** 0.5)
    for o in O_VALUES:
        for w in W_VALUES:
            if o is None and w:
                continue
            m = new
            if o is not None:
                known = np.nan_to_num(occ, nan=0.0) >= o          # JRC "no data" (none was met) counts as not known
                known &= occ <= 100
                if w:
                    known = ndimage.binary_dilation(known, structure=np.ones((3, 3), bool), iterations=max(1, round(w / step)))
                m = new & ~known
            lab, n = ndimage.label(m, structure=np.ones((3, 3), bool))
            sizes = np.bincount(lab.ravel())[1:] * px / 1e6
            out[(o, w)] = sizes
    return out


def answer_with(rule, areas: dict) -> str:
    import numpy as np
    o, w, p, a = rule
    sizes = areas[(o, 0 if o is None else w)]
    return "yes" if float(np.sum(sizes[sizes >= p])) >= a else "no"


def answers(rows: list[dict]) -> dict:
    """Every rule's answer for every question: {rule: {id: answer}}, plus the two reference rules."""
    cache = {r["id"]: patch_areas(r["id"]) for r in rows if r.get("maps")}
    out = {}
    for rule in rules():
        out[rule] = {r["id"]: (answer_with(rule, cache[r["id"]]) if r["id"] in cache else r["answer"]) for r in rows}
    out["today"] = {r["id"]: r["answer"] for r in rows}
    out["pixel_share"] = {r["id"]: (("yes" if cache[r["id"]]["pixel_share"] >= 0.05 else "no") if r["id"] in cache
                                    else r["answer"]) for r in rows}
    return out


def rates(rows: list[dict], ans: dict) -> dict:
    """Found = share "yes" among answered "yes" questions; false yes = share "yes" among answered "no" questions."""
    def share(sel):
        a = [ans[r["id"]] for r in sel if ans[r["id"]] in ("yes", "no")]
        return (sum(x == "yes" for x in a) / len(a) if a else float("nan")), len(a), len(sel)
    yes = [r for r in rows if r["scored"] and r["expected"] == "yes"]
    no = [r for r in rows if r["scored"] and r["expected"] == "no"]
    f, nf, _ = share(yes)
    fy, nn, _ = share(no)
    hard = [r for r in no if r["source_set"] == "A2"]
    fh, nh, _ = share(hard)
    return dict(found=f, n_yes=nf, false_yes=fy, n_no=nn, false_yes_hard=fh, n_hard=nh, score=f - fy)


def name(rule) -> str:
    if isinstance(rule, str):
        return rule
    o, w, p, a = rule
    return f"o={'off' if o is None else str(o) + '%'} w={w}m p={p}km2 A={a}km2"


def measured() -> list[dict]:
    return json.loads((RUNS / "measured.json").read_text())


def tune() -> None:
    rows = [r for r in measured() if r["part"] == "tuning"]
    ans = answers(rows)
    table = []
    for rule, a in ans.items():
        table.append((rule, rates(rows, a)))
    key = lambda t: (round(t[1]["score"], 9), t[0][3], t[0][2], t[0][0] is None) if not isinstance(t[0], str) else (-9,)
    best = max(table, key=key)
    print(f"tuning part: {len(rows)} questions; failed {sum(r['answer'] == 'failed' for r in rows)}")
    for rule, m in [t for t in table if isinstance(t[0], str)] + sorted([t for t in table if not isinstance(t[0], str)],
                                                                       key=lambda t: -t[1]["score"])[:25]:
        print(f"  {name(rule):38s} found {m['found']:.3f} ({m['n_yes']}), false yes {m['false_yes']:.3f} ({m['n_no']}), "
              f"hard places {m['false_yes_hard']:.3f} ({m['n_hard']}), score {m['score']:+.3f}")
    print(f"chosen: {name(best[0])}")
    (RUNS / "tuning.json").write_text(json.dumps(dict(chosen=list(best[0]), table=[[name(r), m] for r, m in table]), indent=1))


def sign_flip_p(diffs: list[float]) -> float:
    """Exact two-sided sign-flip test of the mean of the groups' differences."""
    import itertools
    obs = abs(sum(diffs))
    n = sum(abs(sum(s * d for s, d in zip(signs, diffs))) >= obs - 1e-12 for signs in itertools.product((1, -1), repeat=len(diffs)))
    return n / 2 ** len(diffs)


def paired(rows: list[dict], new: dict, old: dict, draws: int = 10000):
    """Paired difference new - old of the "yes" share, by group: (value, 2.5 %, 97.5 %, groups' mean differences)."""
    import numpy as np
    groups = {}
    for r in rows:
        if new[r["id"]] in ("yes", "no") and old[r["id"]] in ("yes", "no"):
            groups.setdefault(r["cluster"], []).append((new[r["id"]] == "yes") - (old[r["id"]] == "yes"))
    g = list(groups.values())
    n = sum(map(len, g))
    val = sum(map(sum, g)) / n
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(draws):
        pick = [g[i] for i in rng.integers(0, len(g), len(g))]
        boots.append(sum(map(sum, pick)) / sum(map(len, pick)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return val, lo, hi, [sum(x) / len(x) for x in g]


def final() -> None:
    chosen = tuple(json.loads((RUNS / "tuning.json").read_text())["chosen"])
    rows_all = measured()
    rows = [r for r in rows_all if r["part"] == "final"]
    exam = [r for r in rows_all if r["part"] == "exam"]
    ans = answers(rows + exam)
    new, old = ans[chosen], ans["today"]
    print(f"chosen rule: {name(chosen)}")
    for label, a in (("today", old), ("pixel share", ans["pixel_share"]), ("chosen", new)):
        m = rates(rows, a)
        print(f"  final part, {label:12s}: found {m['found']:.3f} ({m['n_yes']}), false yes {m['false_yes']:.3f} ({m['n_no']}), "
              f"hard places {m['false_yes_hard']:.3f} ({m['n_hard']})")
    hard = [r for r in rows if r["source_set"] == "A2"]
    v, lo, hi, gd = paired(hard, new, old)
    p = sign_flip_p(gd)
    c1 = hi < 0 and (len(gd) > 12 or p < 0.05)
    print(f"1. false yes on hard places, chosen - today: {v:+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(gd)} groups; "
          f"sign-flip p = {p:.4f} -> {'holds' if c1 else 'fails'}")
    yes = [r for r in rows if r["scored"] and r["expected"] == "yes"]
    fy_new, fy_old = rates(yes, new)["found"], rates(yes, old)["found"]
    c2 = fy_new - fy_old >= -0.05
    print(f"2. floods found: {fy_old:.3f} -> {fy_new:.3f} ({fy_new - fy_old:+.3f}) -> {'holds' if c2 else 'fails'}")
    right_old = sum(old[r["id"]] == r["expected"] for r in exam)
    right_new = sum(new[r["id"]] == r["expected"] for r in exam)
    c3 = right_new >= right_old - 1
    print(f"3. present exam's flood-type questions: right {right_old} -> {right_new} of {len(exam)} -> {'holds' if c3 else 'fails'}")
    for r in exam:
        if old[r["id"]] != new[r["id"]]:
            print(f"     {r['id']}: {old[r['id']]} -> {new[r['id']]} (expected {r['expected']})")
    print("ADOPT" if c1 and c2 and c3 else "NOT ADOPTED")
    grey = [r for r in rows_all if r["source_set"] == "A1" and not r["scored"] and r["part"] in ("tuning", "final")]
    print("grey chips (labelled flooded share 0.005-0.05): share answered yes, today / chosen:")
    for lo_, hi_ in ((0.005, 0.01), (0.01, 0.02), (0.02, 0.03), (0.03, 0.05)):
        sel = [r for r in grey if lo_ < r["label_value"] < hi_ + 1e-9]
        ans_g = answers(sel) if sel else {"today": {}, chosen: {}}
        a_old = [ans_g["today"][r["id"]] for r in sel if ans_g["today"].get(r["id"]) in ("yes", "no")]
        a_new = [ans_g[chosen][r["id"]] for r in sel if ans_g[chosen].get(r["id"]) in ("yes", "no")]
        print(f"   {lo_:.3f}-{hi_:.3f}: today {sum(x == 'yes' for x in a_old)}/{len(a_old)}, chosen {sum(x == 'yes' for x in a_new)}/{len(a_new)}")
    for t in ("T1", "T2", "T3", "T4"):
        sel = [r for r in hard if r["hard_type"] == t]
        print(f"   hard {t}: false yes today {sum(old[r['id']] == 'yes' for r in sel)}/{len(sel)}, "
              f"chosen {sum(new[r['id']] == 'yes' for r in sel)}/{len(sel)}")


# ---------------------------------------------------------------- part C: forest loss between two years

def forest_measure(job: tuple[dict, str]) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    from core.measure import measure_change
    q, detector = job
    ref = q["reference"]
    t0 = time.time()
    kw = {} if detector == "today" else dict(change="rule")
    try:
        r = measure_change(lat=ref["lat"], lon=ref["lon"], kind="vegetation_loss", size_km=5.0,
                           before_start=ref["before"][0], before_end=ref["before"][1],
                           after_start=ref["after"][0], after_end=ref["after"][1], **kw)
        m = r.measurement or {}
        out = dict(answer=r.answer, detector_name=r.change_detector, changed_fraction=m.get("changed_fraction"),
                   changed_area_km2=m.get("changed_area_km2"), usable=m.get("fraction_pixels_usable"), reason=r.reason)
    except ValueError as e:
        out = dict(answer="cannot_tell", error=str(e)[:200])
    except Exception as e:
        out = dict(answer="failed", error=f"{type(e).__name__}: {str(e)[:200]}")
    return dict(id=q["id"], detector=detector, cluster=q["cluster"], expected=q["expected"], label_value=q["label_value"],
                seconds=round(time.time() - t0), **out)


def run_forest(workers: int = 6) -> None:
    qs = [json.loads(line) for line in (ROOT / "eval" / "benchmark_b12_forest.jsonl").open()]
    dest = RUNS / "forest.json"
    done = {(r["id"], r["detector"]): r for r in json.loads(dest.read_text())} if dest.exists() else {}
    todo = [(q, d) for d in ("today", "rule") for q in qs if (q["id"], d) not in done or done[(q["id"], d)]["answer"] == "failed"]
    print(f"{len(todo)} forest measurements to do ({len(done)} done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for k, r in enumerate(pool.map(forest_measure, todo), 1):
            done[(r["id"], r["detector"])] = r
            dest.write_text(json.dumps(list(done.values()), indent=1, default=str))
            if k % 10 == 0:
                print(f"  {k}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    report_forest()


def report_forest() -> None:
    rows = json.loads((RUNS / "forest.json").read_text())
    for det in ("today", "rule"):
        print(f"\n{det}: {next((r.get('detector_name') for r in rows if r['detector'] == det and r.get('detector_name')), '')}")
        for tile in sorted({r["cluster"] for r in rows}) + ["all"]:
            sel = [r for r in rows if r["detector"] == det and (tile == "all" or r["cluster"] == tile)]
            out = []
            for lab in ("yes", "no"):
                s = [r for r in sel if r["expected"] == lab]
                a = [r["answer"] for r in s]
                out.append(f"{lab}: yes {a.count('yes')}, no {a.count('no')}, cannot tell {a.count('cannot_tell')}, failed {a.count('failed')} of {len(s)}")
            print(f"  {tile:16s} " + " | ".join(out))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "measure":
        run_measure(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    elif cmd == "tune":
        tune()
    elif cmd == "final":
        final()
    elif cmd == "forest":
        run_forest(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif cmd == "forest_report":
        report_forest()
