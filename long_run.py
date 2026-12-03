"""
Long search for days: several searches run at the same time and keep improving
the saved solutions. Safe to stop at any moment (Ctrl+C or closing the window):
every improvement is saved as soon as a round ends (a few minutes), so at most
one round of work is lost. Start it again later and it continues from the saved best.

Run:
    python long_run.py large-dro                  # 4 searches on large DRO, until stopped
    python long_run.py large-dro large-halo       # split the searches between both
    python long_run.py large-dro --workers 6 --hours 10

What each search does, round after round:
  * half of the rounds: "reheat" -- start from the best saved solution and anneal
    at a small random temperature, to shake the pattern loose from where it is stuck
  * the other half: a completely fresh random start with a long, slow cooling,
    to explore other parts of the space
Each round is checked with the official scoring logic before saving.
The progress is written to results/long_run.log.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from solver import DEFAULTS, SHORT_NAMES, SOLUTIONS, Solver, saved_solution

HERE = Path(__file__).parent
LOG = HERE / "results" / "long_run.log"
LOCK = SOLUTIONS / ".lock"
# With the fast arrow counter (solver.ArrowCounter) a step is several times
# cheaper, so the rounds can be longer: slower cooling explores more.
FRESH_SHARE = 0.5          # share of rounds that start from scratch
FRESH_STEPS = 5_000_000
REHEAT_STEPS = 1_000_000


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_if_better(solver, name, x):
    """Save x only if it beats the saved file. A lock file stops two searches
    from writing the same file at the same moment."""
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL)
            break
        except FileExistsError:
            if time.time() - LOCK.stat().st_mtime > 60:   # left over from a crash
                LOCK.unlink(missing_ok=True)
            time.sleep(0.2)
    try:
        new = solver.P.fitness(x)[0]
        old_x = saved_solution(name)
        old = solver.P.fitness(old_x)[0] if old_x is not None else 0.0
        if new >= old:
            return False, old
        path = SOLUTIONS / f"{name}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps([{
            "decisionVector": x.tolist(),
            "problem": name,
            "challenge": "spoc-3-interferometric-mission",
        }]))
        os.replace(tmp, path)          # all at once: the file is never half-written
        return True, old
    finally:
        os.close(fd)
        LOCK.unlink(missing_ok=True)


def worker(args):
    name, wid, seed, deadline = args
    solver = Solver(name, seed=seed)
    rng = solver.rng
    rnd = 0
    while time.time() < deadline:
        rnd += 1
        best_x = saved_solution(name)
        if best_x is None or rng.random() < FRESH_SHARE:
            kind, iters, temp = "fresh", FRESH_STEPS, DEFAULTS[name][1]
            start = None
        else:
            kind, iters = "reheat", REHEAT_STEPS
            temp = float(rng.uniform(0.0003, 0.002))
            start = solver.from_x(best_x)
        t = time.time()
        pos, vel = solver.anneal(iters, temp, start=start, verbose=False)
        x = solver.to_x(pos, vel)
        saved, old = save_if_better(solver, name, x)
        new = solver.P.fitness(x)[0]
        msg = f"[{name} #{wid} round {rnd}] {kind:6s} temp {temp:.4f}: {new:.4f}"
        msg += f"  (saved best was {old:.4f}, {time.time() - t:.0f} s)"
        log(msg + ("  ** NEW BEST SAVED **" if saved else ""))
    return wid


def main():
    parser = argparse.ArgumentParser(description="multi-day GRAIL search")
    parser.add_argument("problems", nargs="+", choices=list(SHORT_NAMES))
    parser.add_argument("--workers", type=int, default=4, help="searches at the same time")
    parser.add_argument("--hours", type=float, default=1e6, help="stop after this many hours")
    args = parser.parse_args()

    names = [SHORT_NAMES[p] for p in args.problems]
    deadline = time.time() + args.hours * 3600
    seed0 = int(time.time()) % 100_000          # different random searches every start
    tasks = [(names[w % len(names)], w, seed0 + w, deadline) for w in range(args.workers)]
    log(f"start: {args.workers} searches on {', '.join(names)}  (Ctrl+C to stop)")
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(worker, tasks))
    except KeyboardInterrupt:
        log("stopped by user; the saved solutions are the best found")


if __name__ == "__main__":
    main()
