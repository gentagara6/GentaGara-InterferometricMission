"""
Build results/grail_results.html: one page that shows every solution and the
algorithm comparison. Open the file in any browser.

Run:  python visualize.py
Needs: solutions/*.json (from solver.py) and, for the algorithm chart,
       results/comparison.json (from compare.py).

What the page shows, per instance:
  * an animation of the swarm over two orbits (from the STMs at 97 moments)
  * the 3 x 3 snapshots (t0, t1, t2 x XY, XZ, YZ) with the occupied squares
  * the "arrow map" of any snapshot: which baselines are covered (= fill factor)
and, for all instances: the convergence of the five algorithms, the progress
of the long multi-day search (from results/long_run.log), the speed of the
fast ArrowCounter, and the one-orbit eigenvalues of the DRO and halo orbits.
"""

import json
import re
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from grail_eval import MU, PROBLEMS, GrailProblem, _cr3bp_with_stm

HERE = Path(__file__).parent
FRAMES_PER_ORBIT = 48
# Top score on each optimize.esa.int leaderboard (read from the site, 2024 competition)
LEADERBOARD_TOP = {
    "tiny-observatory-in-dro": -0.143,
    "large-observatory-in-dro": -1.923,
    "large-observatory-in-halo": -1.596,
}
# 3rd place on the leaderboard (the professor's target was the top 3)
LEADERBOARD_THIRD = {
    "large-observatory-in-dro": -1.920,
    "large-observatory-in-halo": -1.570,
}
LABELS = {
    "tiny-observatory-in-dro": "Tiny · DRO",
    "large-observatory-in-dro": "Large · DRO",
    "large-observatory-in-halo": "Large · Halo",
}


def stms_over_time(ic, period, n_frames):
    """STMs at n_frames equally spaced moments from 0 to 2 periods."""
    t = np.linspace(0, 2 * period, n_frames)
    start = np.concatenate([ic, np.eye(6).ravel()])
    sol = solve_ivp(_cr3bp_with_stm, (0, t[-1]), start, t_eval=t, args=(MU,),
                    method="DOP853", rtol=1e-13, atol=1e-13)
    return sol.y[6:].T.reshape(n_frames, 6, 6)


def instance_data(name):
    P = GrailProblem(name)
    g, N = P.grid_size, P.n_sat
    x = np.array(json.loads((HERE / "solutions" / f"{name}.json").read_text())[0]["decisionVector"])
    state = P.decode(x)                                   # N x 6

    # positions "as seen on the grid" at the three scored snapshots
    snaps = []
    for k, pts in enumerate(P.positions(x)):
        if k:
            pts = pts / P.inflation_factor
        on = np.all(np.abs(pts) < 1, axis=1)
        cells = (pts * g / 2 + g // 2).astype(int)
        snaps.append({
            "cells": [c.tolist() if o else None for c, o in zip(cells, on)],
            "onGrid": int(on.sum()),
        })

    # animation: grid grows from 1 to 1.23 during the first orbit, then stays
    p = PROBLEMS[name]
    n_frames = 2 * FRAMES_PER_ORBIT + 1
    stms = stms_over_time(p["ic"], p["period"], n_frames)
    frames = []
    for f, stm in enumerate(stms):
        grow = 1 + (P.inflation_factor - 1) * min(f / FRAMES_PER_ORBIT, 1)
        pos = (state @ stm[:3].T) / grow
        frames.append(np.round(pos, 3).tolist())

    ff = P.fill_factors(x)
    sums = ff.sum(axis=1)
    best_plane = (N * (N - 1) + 1) / (2 * g - 1) ** 2
    return {
        "id": name, "label": LABELS[name], "N": N, "g": g,
        "fitness": round(float(P.fitness(x)[0]), 4),
        "bound": round(-3 * best_plane, 4),
        "leader": LEADERBOARD_TOP[name],
        "ff": np.round(ff, 4).tolist(),
        "worst": int(np.argmin(sums)),
        "snaps": snaps,
        "frames": frames,
        "framesPerOrbit": FRAMES_PER_ORBIT,
    }


def eigen_data():
    out = {}
    for label, name in (("DRO", "large-observatory-in-dro"), ("Halo", "large-observatory-in-halo")):
        stm = GrailProblem(name).stms[1]                  # one-orbit STM
        mags = sorted(np.abs(np.linalg.eigvals(stm)), reverse=True)
        out[label] = [round(float(m), 3) for m in mags]
    return out


LOG = HERE / "results" / "long_run.log"
PROGRESS = HERE / "results" / "long_run_progress.json"
FAST_FROM = "2026-12-03 15:26:09"   # first long run that used the fast ArrowCounter
# (round kind, slow or fast code) -> steps per round, as set in long_run.py at the time
ROUND_STEPS = {("reheat", False): 200_000, ("fresh", False): 1_000_000,
               ("reheat", True): 1_000_000, ("fresh", True): 5_000_000}
ROUND = re.compile(r"^(\S+ \S+)\s+\[(\S+) #\d+ round \d+\] (\w+)\s+temp [\d.]+: (-[\d.]+)\s+"
                   r"\(saved best was (-[\d.]+), (\d+) s\)(.*)$")


def progress_data():
    """Best score over time from results/long_run.log (kept as JSON, since the log
    itself is not in git). Also: the periods each instance was being searched
    (gaps over 90 minutes = laptop asleep or search stopped) and the time per step."""
    if not LOG.exists():
        return json.loads(PROGRESS.read_text()) if PROGRESS.exists() else None
    from datetime import datetime, timedelta
    parse = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    rounds = []
    for line in LOG.read_text(encoding="utf-8").splitlines():
        m = ROUND.match(line)
        if m:
            when, name, kind, new, old, secs, rest = m.groups()
            rounds.append((parse(when), name, kind, float(new), float(old), int(secs), "NEW BEST" in rest))
    t0 = min(r[0] for r in rounds) - timedelta(seconds=max(r[5] for r in rounds if r[0] == min(x[0] for x in rounds)))
    hours = lambda t: round((t - t0).total_seconds() / 3600, 3)
    fast_from = parse(FAST_FROM)
    out = {"start": t0.strftime("%Y-%m-%d %H:%M"), "fastFrom": hours(fast_from), "instances": {}}
    for name in ("large-observatory-in-dro", "large-observatory-in-halo"):
        rs = [r for r in rounds if r[1] == name]
        points = [[0.0, rs[0][4]]] + [[hours(r[0]), r[3]] for r in rs if r[6]]
        periods = []                     # [from, to, fast?] while this instance was searched
        for r in rs:
            fast = r[0] >= fast_from
            # a round that took over 3 hours slept in the middle: count only its end
            begin = r[0] if r[5] > 3 * 3600 else r[0] - timedelta(seconds=r[5])
            if periods and hours(begin) - periods[-1][1] < 1.5 and periods[-1][2] == fast:
                periods[-1][1] = hours(r[0])
            else:
                periods.append([max(hours(begin), periods[-1][1] if periods else 0), hours(r[0]), fast])
        ms = {False: [], True: []}
        for r in rs:
            fast = r[0] >= fast_from
            if r[5] < 3 * 3600:          # skip rounds that slept in the middle
                ms[fast].append(1000 * r[5] / ROUND_STEPS[(r[2], fast)])
        out["instances"][name] = {
            "label": LABELS[name], "leader": LEADERBOARD_TOP[name], "third": LEADERBOARD_THIRD[name],
            "points": points, "periods": periods, "end": hours(rs[-1][0]),
            "rounds": len(rs), "msPerStep": {"slow": float(np.median(ms[False])) if ms[False] else None,
                                             "fast": float(np.median(ms[True])) if ms[True] else None},
        }
    PROGRESS.write_text(json.dumps(out, indent=1))
    return out


def speed_data():
    """Time one score of a one-satellite move: full recount vs ArrowCounter."""
    from solver import ArrowCounter, Solver, saved_solution
    s = Solver("large-observatory-in-dro", seed=3)
    pos, vel = s.from_x(saved_solution("large-observatory-in-dro"))
    state = np.hstack([pos, vel])
    counter = ArrowCounter(s, state)
    rows = [s.state_from(s.rng.uniform(-1, 1, 3), s.rng.uniform(-1, 1, 3)) for _ in range(2000)]
    t = time.perf_counter()
    for k, r in enumerate(rows):
        counter.try_move(k % s.N, r)
    fast = (time.perf_counter() - t) / len(rows)
    t = time.perf_counter()
    for k, r in enumerate(rows[:400]):
        new = state.copy()
        new[k % s.N] = r
        s.score(new[:, :3], new[:, 3:])
    slow = (time.perf_counter() - t) / 400
    return {"recountMs": round(slow * 1000, 3), "counterMs": round(fast * 1000, 3)}


def main():
    data = {
        "instances": [instance_data(n) for n in LABELS],
        "eigen": eigen_data(),
        "comparison": None,
        "progress": progress_data(),
        "speed": speed_data(),
    }
    comp = HERE / "results" / "comparison.json"
    if comp.exists():
        data["comparison"] = json.loads(comp.read_text())
    else:
        print("note: results/comparison.json not found, run compare.py for the algorithm chart")

    template = (HERE / "results_template.html").read_text(encoding="utf-8")
    html = template.replace("__GRAIL_DATA__", json.dumps(data, separators=(",", ":")))
    out = HERE / "results" / "grail_results.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"saved to {out}  ({len(html) // 1024} KB)")


if __name__ == "__main__":
    main()
