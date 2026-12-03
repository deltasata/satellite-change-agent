"""B13: a snow test for floods (docs/METHODS.md section 15).

    source activate.sh
    python -m experiments.b13 measure [workers]   # every candidate on exam v3 (tuning, final), the present exam, B13-S
    python -m experiments.b13 tune                # choice on the tuning part -> runs/b13/tuning.json
    python -m experiments.b13 final               # the test on the final part, once; the adoption rule
    python -m experiments.b13 describe            # snow seen in the periods; the muddy-water check

Two shortcuts, both exact:
- a question whose optical images could not tell without a snow mask (today's answer from radar, or "cannot
  tell") cannot get more clear ground with a mask, so every candidate gives today's answer there;
- radar is read once per question and shared by the candidates that fall back to it.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.b6_exam import extra_arguments  # noqa: E402
from experiments.b12 import all_questions, sign_flip_p  # noqa: E402

RUNS = ROOT / "runs" / "b13"
CANDIDATES = {"today": (None, False), "scl/radar": ("scl", False), "scl/stop": ("scl", True),
              "fmask/radar": ("fmask", False), "fmask/stop": ("fmask", True)}
ORDER = ["scl/radar", "scl/stop", "fmask/radar", "fmask/stop"]       # the tie order of the protocol


def snow_questions(parts=("tuning", "final")) -> list[dict]:
    return [q for q in map(json.loads, (ROOT / "eval" / "benchmark_b13_snow.jsonl").open()) if q["part"] in parts]


def questions() -> list[dict]:
    return all_questions() + snow_questions()


def b12_rows() -> dict:
    return {r["id"]: r for r in json.loads((ROOT / "runs" / "b12" / "measured.json").read_text())}


def describe_cubes(b: str, a: str, water: str) -> dict:
    """Snow seen in each period (share of clear pixel-looks), and how much of the after water the fmask test flags."""
    import numpy as np
    from core import tools
    from core.models.baseline import _window, detect_change_timeseries, snow_flags
    ds, wb, wa = tools._combined(b, a)
    out = {}
    for name, w in (("before", _window(ds, *wb)), ("after", _window(ds, *wa))):
        clear = np.isfinite(w["red"].values)
        n = clear.sum()
        for test in ("scl", "fmask"):
            out[f"snow_{test}_{name}"] = round(float((snow_flags(w, test) & clear).sum() / n), 4) if n else None
    d = detect_change_timeseries(ds, wb, wa, water=water)
    if d["status"] == "ok":
        w = d["_water_after"] & d["_usable"]
        aw = _window(ds, *wa)
        fl = snow_flags(aw, "fmask").any(axis=0)
        out["water_after_pixels"] = int(w.sum())
        out["fmask_on_water_after"] = round(float((fl & w).sum() / w.sum()), 4) if w.sum() else None
    return out


def measure(q: dict) -> list[dict]:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    from types import SimpleNamespace
    import core.measure as M
    from core import tools
    ref = q["reference"]
    base = dict(id=q["id"], source_set=q["source_set"], part=q["part"], cluster=q["cluster"], expected=q["expected"],
                scored=q["scored"], label_value=q.get("label_value"), hard_type=q.get("hard_type"))
    old = b12_rows().get(q["id"])
    radar_memo: dict = {}
    seen: dict = {}
    orig_radar, orig_render, orig_dc = M.radar_answer, tools.render_evidence, tools.detect_change

    def ra(out, steps, bbox, periods, fold="ALL"):
        if "out" not in radar_memo:
            before = dict(out)
            orig_radar(out, steps, bbox, periods, fold)
            radar_memo["out"] = {k: v for k, v in out.items() if before.get(k) is not v}
        else:
            out.update(radar_memo["out"])

    def dc(b, a, water="ndwi", change="rule", **kw):
        seen["cubes"] = (b, a, water)
        return orig_dc(b, a, water=water, change=change, **kw)

    rows = []
    M.radar_answer, tools.render_evidence, tools.detect_change = ra, (lambda *a, **k: SimpleNamespace(path=None)), dc
    try:
        for cand, (snow, stop) in CANDIDATES.items():
            t0 = time.time()
            row = dict(base, candidate=cand)
            today = rows[0] if rows else None
            if cand == "today" and old is not None:
                row.update(answer=old["answer"], sensor=old["sensor"], how="B12 measurement")
            elif cand != "today" and today["sensor"] != "optical":
                row.update(answer=today["answer"], sensor=today["sensor"], how="as today: optical could not tell without a mask")
            else:
                M.FLOOD_SNOW_TEST, M.FLOOD_SNOW_STOP = snow, stop
                try:
                    r = M.measure_change(lat=ref["lat"], lon=ref["lon"], kind="flood", size_km=ref["size_km"],
                                         before_start=ref["before"][0], before_end=ref["before"][1],
                                         after_start=ref["after"][0], after_end=ref["after"][1],
                                         **{k: v for k, v in extra_arguments(q).items() if k in ("water", "radar")})
                    m = r.measurement or {}
                    row.update(answer=r.answer, sensor=r.sensor, reason=r.reason, how="measured",
                               water_before=m.get("water_fraction_before"), water_after=m.get("water_fraction_after"),
                               usable=m.get("fraction_pixels_usable", m.get("usable_fraction")),
                               usable_without_snow=m.get("fraction_pixels_usable_without_snow"))
                except ValueError as e:
                    row.update(answer="cannot_tell", how="measured", error=str(e)[:200])
                finally:
                    M.FLOOD_SNOW_TEST, M.FLOOD_SNOW_STOP = None, False
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
        if "cubes" in seen:
            rows[0]["describe"] = describe_cubes(*seen["cubes"])
    except Exception as e:      # recorded, not hidden
        rows = [dict(base, candidate=c, answer="failed", error=f"{type(e).__name__}: {str(e)[:200]}") for c in CANDIDATES]
    finally:
        M.radar_answer, tools.render_evidence, tools.detect_change = orig_radar, orig_render, orig_dc
    return rows


def run_measure(workers: int = 8) -> None:
    dest = RUNS / "measured.json"
    done = json.loads(dest.read_text()) if dest.exists() else []
    ok = {r["id"] for r in done if r["answer"] != "failed"}
    done = [r for r in done if r["id"] in ok]
    todo = [q for q in questions() if q["id"] not in ok]
    print(f"{len(todo)} questions to measure ({len(ok)} done)", flush=True)
    t0 = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for k, rows in enumerate(pool.map(measure, todo), 1):
            done += rows
            if rows[0]["answer"] == "failed":
                print(f"  FAILED {rows[0]['id']}: {rows[0].get('error')}", flush=True)
            if k % 10 == 0 or k == len(todo):
                dest.write_text(json.dumps(done, indent=0))
                print(f"  {k}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    dest.write_text(json.dumps(done, indent=0))
    print(f"done: {len(done) // len(CANDIDATES)} questions, {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- scoring

def table() -> dict:
    """{candidate: {id: row}}. A question whose input images could not be read (answer "failed", the same for every
    candidate) is left out of every score (a rule fixed before any score)."""
    out: dict = {c: {} for c in CANDIDATES}
    for r in json.loads((RUNS / "measured.json").read_text()):
        if r["answer"] != "failed":
            out[r["candidate"]][r["id"]] = r
    return out


def is_snow(r: dict) -> bool:
    return r["source_set"] == "S" or r.get("hard_type") == "T4"


def rates(rows: list[dict]) -> dict:
    """Protocol B13: "cannot tell" counts. Found = yes among all scored floods; false yes = yes among all scored no."""
    yes = [r for r in rows if r["scored"] and r["expected"] == "yes"]
    no = [r for r in rows if r["scored"] and r["expected"] == "no"]
    snow = [r for r in no if is_snow(r)]
    other = [r for r in no if not is_snow(r)]
    share = lambda s: sum(r["answer"] == "yes" for r in s) / len(s) if s else float("nan")
    return dict(found=share(yes), n_yes=len(yes), false_yes=share(no), n_no=len(no),
                snow_false_yes=share(snow), n_snow=len(snow), snow_yes=sum(r["answer"] == "yes" for r in snow),
                other_yes=sum(r["answer"] == "yes" for r in other), n_other=len(other),
                found_n=sum(r["answer"] == "yes" for r in yes),
                cannot=sum(r["answer"] == "cannot_tell" for r in rows), score=share(yes) - share(no))


def line(name: str, m: dict) -> str:
    return (f"  {name:12s} found {m['found']:.3f} ({m['found_n']}/{m['n_yes']}), false yes {m['false_yes']:.3f} (of {m['n_no']}), "
            f"snow places {m['snow_yes']}/{m['n_snow']}, other no {m['other_yes']}/{m['n_other']}, "
            f"cannot tell {m['cannot']}, score {m['score']:+.3f}")


def tune() -> None:
    t = table()
    res = {}
    print("tuning part (cannot tell counts as not found and not false yes):")
    for c in CANDIDATES:
        rows = [r for r in t[c].values() if r["part"] == "tuning"]
        res[c] = rates(rows)
        print(line(c, res[c]))
    best = max(ORDER, key=lambda c: (round(res[c]["score"], 9), -res[c]["cannot"], -ORDER.index(c)))
    print(f"chosen: {best}")
    (RUNS / "tuning.json").write_text(json.dumps(dict(chosen=best, rates=res), indent=1))


def paired(g: list[list[int]], draws: int = 10000):
    """Paired difference of the "yes" share over all scored questions ("cannot tell" counts as not yes), groups
    resampled: (value, 2.5 %, 97.5 %, groups' mean differences)."""
    import numpy as np
    val = sum(map(sum, g)) / sum(map(len, g))
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(draws):
        pick = [g[i] for i in rng.integers(0, len(g), len(g))]
        boots.append(sum(map(sum, pick)) / sum(map(len, pick)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return val, lo, hi, [sum(x) / len(x) for x in g]


def final() -> None:
    chosen = json.loads((RUNS / "tuning.json").read_text())["chosen"]
    t = table()
    fin = lambda c: [r for r in t[c].values() if r["part"] == "final"]
    print(f"chosen candidate: {chosen}")
    m_old, m_new = rates(fin("today")), rates(fin(chosen))
    for c in CANDIDATES:
        print(line(c, rates(fin(c))))
    snow_old = [r for r in fin("today") if r["scored"] and r["expected"] == "no" and is_snow(r)]
    new = t[chosen]
    groups: dict = {}
    for r in snow_old:
        groups.setdefault(r["cluster"], []).append((new[r["id"]]["answer"] == "yes") - (r["answer"] == "yes"))
    g = list(groups.values())
    val, lo, hi, per = paired(g)
    p = sign_flip_p(per) if len(g) <= 12 else None
    c1 = hi < 0 and (p is None or p < 0.05)
    print(f"1. false yes on snow places, {chosen} - today: {val:+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(g)} places"
          + (f"; sign-flip p = {p:.4f}" if p is not None else "") + f" -> {'holds' if c1 else 'fails'}")
    c2 = m_new["found"] >= m_old["found"] - 0.05 - 1e-9
    print(f"2. floods found: {m_old['found']:.3f} -> {m_new['found']:.3f} ({m_new['found'] - m_old['found']:+.3f}) -> {'holds' if c2 else 'fails'}")
    c3 = m_new["other_yes"] <= m_old["other_yes"] + 1
    print(f"3. false yes on the other no questions: {m_old['other_yes']} -> {m_new['other_yes']} of {m_old['n_other']} -> {'holds' if c3 else 'fails'}")
    ex = lambda c: [r for r in t[c].values() if r["part"] == "exam"]
    right = lambda rows: sum(r["answer"] == r["expected"] for r in rows)
    c4 = right(ex(chosen)) >= right(ex("today")) - 1
    print(f"4. present exam's flood-type questions: right {right(ex('today'))} -> {right(ex(chosen))} of {len(ex('today'))} -> {'holds' if c4 else 'fails'}")
    for r in ex("today"):
        if new[r["id"]]["answer"] != r["answer"]:
            print(f"     {r['id']}: {r['answer']} -> {new[r['id']]['answer']} (expected {r['expected']})")
    print("ADOPT" if c1 and c2 and c3 and c4 else "NOT ADOPTED")
    print("answers changed on the final part:")
    for r in fin("today"):
        if new[r["id"]]["answer"] != r["answer"]:
            print(f"     {r['id']} ({r.get('hard_type') or r['source_set']}, expected {r['expected']}): {r['answer']} -> "
                  f"{new[r['id']]['answer']} ({new[r['id']].get('sensor')})")


def describe() -> None:
    """Snow seen (ESA class 11, share of clear pixel-looks): 'arrived' = at least 0.10 after and below 0.10 before.
    Muddy-water check: A1 flood chips where fmask flags more than 5 % of the after water (any clear after look)."""
    t = table()
    today = t["today"]
    for part in ("tuning", "final"):
        rows = [r for r in today.values() if r["part"] == part and is_snow(r)]
        d = [r.get("describe") or {} for r in rows]
        arrived = sum((x.get("snow_scl_after") or 0) >= 0.10 and (x.get("snow_scl_before") or 0) < 0.10 for x in d)
        any_after = sum((x.get("snow_scl_after") or 0) >= 0.10 for x in d)
        print(f"{part}: snow questions {len(rows)}, described {sum(bool(x) for x in d)}, snow in the after period {any_after}, "
              f"of which arrived between the periods {arrived}")
        for c in ORDER:
            moved = [r for r in rows if t[c][r["id"]]["sensor"] == "radar" and r["sensor"] != "radar"]
            print(f"   {c:12s} sent to radar by the mask: {len(moved)}; radar said yes {sum(t[c][r['id']]['answer'] == 'yes' for r in moved)}")
    flood = [r for r in today.values() if r["source_set"] == "A1" and r["expected"] == "yes" and r.get("describe")]
    f = [(r["id"], r["describe"].get("fmask_on_water_after")) for r in flood]
    risky = [(i, v) for i, v in f if v is not None and v > 0.05]
    print(f"A1 flood chips described: {len(f)}; fmask flags > 5 % of the after water on {len(risky)}: {risky}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "measure":
        run_measure(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        {"tune": tune, "final": final, "describe": describe}[cmd]()
