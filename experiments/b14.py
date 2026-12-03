"""B14: the snow test only where the air was cold enough for snow (docs/METHODS.md section 15).

    source activate.sh
    python -m experiments.b14 temps              # T_cold of every question -> runs/b14/temps.json
    python -m experiments.b14 measure [workers]  # today, fmask/radar, fmask/stop on the new final part (B14-F)
    python -m experiments.b14 tune               # choice on the tuning part (B13's measured rows) -> runs/b14/tuning.json
    python -m experiments.b14 final              # the test on the final part, once; the adoption rule
    python -m experiments.b14 describe           # cold floods, Fmask flags on MMFlood water, snow at the new places

A candidate (T0, mode) answers with the measured Fmask answer (mode radar or stop) where T_cold <= T0, and with
today's answer otherwise. This is exact: the check only chooses which of two measured paths is used, and it is
decided once per question from the question's own after period (as core.measure does with FLOOD_SNOW_MAX_T).
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import b13  # noqa: E402
from experiments.b12 import sign_flip_p  # noqa: E402

RUNS = ROOT / "runs" / "b14"
T0S = (0.0, 3.0, 6.0)
MODES = ("radar", "stop")
CANDIDATES = [(t0, m) for t0 in T0S for m in MODES]          # the protocol's tie order: lower T0, then radar
MEASURED = {"today": (None, False), "fmask/radar": ("fmask", False), "fmask/stop": ("fmask", True)}


def name(c) -> str:
    return f"T0={c[0]:+.0f}/{c[1]}"


def new_questions(parts=("final",)) -> list[dict]:
    return [q for q in map(json.loads, (ROOT / "eval" / "benchmark_b14.jsonl").open()) if q["part"] in parts]


def all_questions() -> list[dict]:
    return b13.questions() + new_questions()


# ---------------------------------------------------------------- temperatures

def temps() -> None:
    from core.temperature import t_cold
    dest = RUNS / "temps.json"
    out = json.loads(dest.read_text()) if dest.exists() else {}
    qs = [q for q in all_questions() if q["id"] not in out]
    print(f"{len(qs)} questions to read ({len(out)} done)", flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    for k, q in enumerate(qs, 1):
        ref = q["reference"]
        a0, a1 = date.fromisoformat(ref["after"][0]), min(date.fromisoformat(ref["after"][1]), date.today())
        out[q["id"]] = t_cold(ref["lat"], ref["lon"], a0, a1)
        if k % 25 == 0 or k == len(qs):
            dest.write_text(json.dumps(out, indent=0))
            print(f"  {k}/{len(qs)}", flush=True)
    missing = [i for i, v in out.items() if v is None]
    print(f"done: {len(out)} questions; temperature unknown for {len(missing)}: {missing[:10]}")


# ---------------------------------------------------------------- measuring the final part

def _measure(q: dict) -> list[dict]:
    b13.CANDIDATES = MEASURED
    return b13.measure(q)


def run_measure(workers: int = 8) -> None:
    dest = RUNS / "measured.json"
    done = json.loads(dest.read_text()) if dest.exists() else []
    ok = {r["id"] for r in done if r["answer"] != "failed"}
    done = [r for r in done if r["id"] in ok]
    todo = [q for q in new_questions() if q["id"] not in ok]
    print(f"{len(todo)} questions to measure ({len(ok)} done)", flush=True)
    t0 = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for k, rows in enumerate(pool.map(_measure, todo), 1):
            done += rows
            if rows[0]["answer"] == "failed":
                print(f"  FAILED {rows[0]['id']}: {rows[0].get('error')}", flush=True)
            if k % 10 == 0 or k == len(todo):
                dest.write_text(json.dumps(done, indent=0))
                print(f"  {k}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    dest.write_text(json.dumps(done, indent=0))
    print(f"done: {len(done) // len(MEASURED)} questions, {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- scoring

def tables() -> tuple[dict, dict]:
    """({path: {id: row}} over B13's and B14's measured rows; {id: T_cold}). Rows with answer "failed" are left out
    (as in the snow test)."""
    t: dict = {c: {} for c in MEASURED}
    for f in (ROOT / "runs" / "b13" / "measured.json", RUNS / "measured.json"):
        if f.exists():
            for r in json.loads(f.read_text()):
                if r["candidate"] in t and r["answer"] != "failed":
                    t[r["candidate"]][r["id"]] = r
    return t, json.loads((RUNS / "temps.json").read_text())


def answer_rows(t: dict, temp: dict, c, ids) -> list[dict]:
    """The candidate's rows: the Fmask row where snow is possible (T_cold <= T0, or unknown), else today's row."""
    t0, mode = c
    out = []
    for i in ids:
        tc = temp.get(i)
        use = "fmask/" + mode if (tc is None or tc <= t0) else "today"
        out.append(dict(t[use][i], gate=use != "today", t_cold=tc))
    return out


def tune() -> None:
    t, temp = tables()
    ids = [i for i, r in t["today"].items() if r["part"] in ("tuning", "final") and r["source_set"] not in ("S2", "M")]
    res = {}
    print(f"tuning part: B13's tuning and final parts, {len(ids)} questions ('cannot tell' counts as not found and not false yes)")
    print(b13.line("today", b13.rates([t["today"][i] for i in ids])))
    print(b13.line("fmask always", b13.rates([t["fmask/radar"][i] for i in ids])) + "   (B13's test, reported only)")
    for c in CANDIDATES:
        rows = answer_rows(t, temp, c, ids)
        res[name(c)] = dict(b13.rates(rows), switched_on=sum(r["gate"] for r in rows))
        print(b13.line(name(c), res[name(c)]) + f", check on for {res[name(c)]['switched_on']}")
    best = max(CANDIDATES, key=lambda c: (round(res[name(c)]["score"], 9), -res[name(c)]["cannot"], -CANDIDATES.index(c)))
    print(f"chosen: {name(best)}")
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "tuning.json").write_text(json.dumps(dict(chosen=list(best), rates=res), indent=1))


def final() -> None:
    chosen = tuple(json.loads((RUNS / "tuning.json").read_text())["chosen"])
    t, temp = tables()
    fin = [i for i, r in t["today"].items() if r["source_set"] in ("S2", "M") and r["part"] == "final"]
    exam = [i for i, r in t["today"].items() if r["part"] == "exam"]
    old = {r["id"]: r for r in (dict(t["today"][i], gate=False, t_cold=temp.get(i)) for i in fin + exam)}
    new = {r["id"]: r for r in answer_rows(t, temp, chosen, fin + exam)}
    print(f"chosen candidate: {name(chosen)}; final part B14-F: {len(fin)} questions")
    snow = [i for i in fin if old[i]["source_set"] == "S2"]
    m_yes = [i for i in fin if old[i]["source_set"] == "M" and old[i]["expected"] == "yes"]
    m_no = [i for i in fin if old[i]["source_set"] == "M" and old[i]["expected"] == "no"]
    yes = lambda rows, ids: sum(rows[i]["answer"] == "yes" for i in ids)
    cannot = lambda rows, ids: sum(rows[i]["answer"] == "cannot_tell" for i in ids)
    for label, c in [("today", None), ("fmask always", "always")] + [(name(c), c) for c in CANDIDATES]:
        if c is None:
            rows = old
        elif c == "always":
            rows = {i: t["fmask/radar"][i] for i in fin}
        else:
            rows = {r["id"]: r for r in answer_rows(t, temp, c, fin)}
        print(f"  {label:14s} floods found {yes(rows, m_yes)}/{len(m_yes)}, false yes: snow places {yes(rows, snow)}/{len(snow)}, "
              f"MMFlood no {yes(rows, m_no)}/{len(m_no)}; cannot tell {cannot(rows, fin)}")
    groups: dict = {}
    for i in snow:
        groups.setdefault(old[i]["cluster"], []).append((new[i]["answer"] == "yes") - (old[i]["answer"] == "yes"))
    g = list(groups.values())
    val, lo, hi, per = b13.paired(g)
    p = sign_flip_p(per) if len(g) <= 12 else None
    c1 = hi < 0 and (p is None or p < 0.05)
    print(f"1. false yes on the new snow places, chosen - today: {val:+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(g)} places"
          + (f"; sign-flip p = {p:.4f}" if p is not None else "") + f" -> {'holds' if c1 else 'fails'}")
    f_old, f_new = yes(old, m_yes) / len(m_yes), yes(new, m_yes) / len(m_yes)
    c2 = f_new >= f_old - 0.05 - 1e-9
    print(f"2. MMFlood floods found: {f_old:.3f} -> {f_new:.3f} ({f_new - f_old:+.3f}) -> {'holds' if c2 else 'fails'}")
    c3 = yes(new, m_no) <= yes(old, m_no) + 1
    print(f"3. false yes on MMFlood no squares: {yes(old, m_no)} -> {yes(new, m_no)} of {len(m_no)} -> {'holds' if c3 else 'fails'}")
    right = lambda rows: sum(rows[i]["answer"] == rows[i]["expected"] for i in exam)
    c4 = right(new) >= right(old) - 1
    print(f"4. present exam's flood-type questions: right {right(old)} -> {right(new)} of {len(exam)} -> {'holds' if c4 else 'fails'}")
    for i in exam:
        if new[i]["answer"] != old[i]["answer"]:
            print(f"     {i}: {old[i]['answer']} -> {new[i]['answer']} (expected {old[i]['expected']}, T_cold {temp.get(i)})")
    print("ADOPT" if c1 and c2 and c3 and c4 else "NOT ADOPTED")
    print("answers changed on the final part:")
    for i in fin:
        if new[i]["answer"] != old[i]["answer"]:
            print(f"     {i} ({old[i]['source_set']}, expected {old[i]['expected']}, T_cold {temp.get(i)}): "
                  f"{old[i]['answer']} -> {new[i]['answer']} ({new[i].get('sensor')})")


def describe() -> None:
    t, temp = tables()
    for part, ids in (("tuning", [i for i, r in t["today"].items() if r["part"] in ("tuning", "final") and r["source_set"] not in ("S2", "M")]),
                      ("final", [i for i, r in t["today"].items() if r["source_set"] in ("S2", "M") and r["part"] == "final"])):
        rows = [t["today"][i] for i in ids]
        flood = [r for r in rows if r["expected"] == "yes" and r["scored"]]
        snow = [r for r in rows if b13.is_snow(r) and r["expected"] == "no"]
        tc = lambda r: temp.get(r["id"])
        print(f"{part}: T_cold unknown for {sum(tc(r) is None for r in rows)} of {len(rows)}")
        for t0 in T0S:
            cold_f = [r for r in flood if tc(r) is None or tc(r) <= t0]
            warm_s = [r for r in snow if tc(r) is not None and tc(r) > t0]
            print(f"   T0 = {t0:+.0f}: floods with the check on {len(cold_f)} of {len(flood)}; snow places with the check off "
                  f"{len(warm_s)} of {len(snow)} (of these, today said yes: {sum(r['answer'] == 'yes' for r in warm_s)})")
        lost = [r for r in flood if r["answer"] == "yes" and t["fmask/radar"][r["id"]]["answer"] != "yes"]
        print(f"   floods the Fmask test loses (no check): {[(r['id'], tc(r)) for r in lost]}")
        print(f"   snow false yes of today, with T_cold: {sorted((round(tc(r), 1) if tc(r) is not None else None, r['id']) for r in snow if r['answer'] == 'yes')}")
        d = [(r["id"], (r.get("describe") or {}).get("fmask_on_water_after"), tc(r)) for r in flood]
        risky = [x for x in d if x[1] is not None and x[1] > 0.05]
        print(f"   flood squares described {sum(x[1] is not None for x in d)}; Fmask flags > 5 % of the after water on {len(risky)}")
        if part == "final":
            sn = [r.get("describe") or {} for r in snow]
            arrived = sum((x.get("snow_scl_after") or 0) >= 0.10 and (x.get("snow_scl_before") or 0) < 0.10 for x in sn)
            fm = sum((x.get("snow_fmask_after") or 0) >= 0.10 for x in sn)
            print(f"   new snow places: described {sum(bool(x) for x in sn)} of {len(sn)}; ESA snow arrived {arrived}; "
                  f"Fmask sees >= 10 % snow after on {fm}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "measure":
        run_measure(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        {"temps": temps, "tune": tune, "final": final, "describe": describe}[cmd]()
