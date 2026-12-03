"""
GRAIL solver: choose where each satellite is at t0 and at t2, calculate the rest.

Run:
    python solver.py tiny            # 5 satellites, about 10 seconds
    python solver.py large-dro       # 40 satellites, about 8 minutes
    python solver.py large-halo      # 40 satellites, unstable orbit (hardest)
Options:
    --iters 50000     number of search steps
    --seed 3          a different seed gives a different random search
    --temp 0.003      starting temperature of simulated annealing
    --warm            continue from the saved solution instead of a random start
    --method velocity use the first version of the method (see below)
    --method targeted aim moves at wasteful satellites (an experiment, see below)

Two versions of the method:

  "velocity" (version 1)
    The search moves each satellite's START POSITION. Its velocity is then
    calculated by least squares so the satellite stays as close as possible
    to its start square at t1 and t2 (6 wishes, 3 unknowns: a compromise).

  "steer" (version 2, the default, much better)
    The search moves where each satellite IS at t0 AND where it IS at t2,
    directly in grid coordinates. Because the physics is linear, these two
    positions (6 numbers) fix the 6 start numbers exactly: one 6 x 6 system of
    equations, solved once as a matrix inverse. The t1 position then follows
    from the physics. So instead of hoping the satellite lands somewhere good
    at t2, the search chooses it.

  "targeted" (experiment)
    Like "steer", but half of the moves pick a satellite that causes wasted
    (duplicate) arrows in the worst snapshot, instead of a random one. Tested on
    large DRO: it did NOT help (worse from a fresh start, equal from the saved
    best), because the waste is spread over all satellites almost evenly.

In all versions the search is simulated annealing: change one satellite,
keep the change if the score gets better or stays the same, and sometimes
keep a slightly worse change early on. The result is checked with the
official scoring logic in grail_eval.py and saved in solutions/ if it beats
the saved solution.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from grail_eval import GrailProblem

SHORT_NAMES = {
    "tiny": "tiny-observatory-in-dro",
    "large-dro": "large-observatory-in-dro",
    "large-halo": "large-observatory-in-halo",
}
# Sensible defaults per instance: (search steps, starting temperature)
DEFAULTS = {
    "tiny-observatory-in-dro": (20_000, 0.02),
    "large-observatory-in-dro": (300_000, 0.003),
    "large-observatory-in-halo": (300_000, 0.003),
}
TARGETED_SHARE = 0.5   # "targeted" method: share of moves aimed at wasteful satellites
INSIDE = 0.9999   # start positions must be STRICTLY inside (-1, 1) to count at t0
SOLUTIONS = Path(__file__).parent / "solutions"


PLANES = ((0, 1), (0, 2), (1, 2))   # XY, XZ, YZ


class ArrowCounter:
    """Fast score for "change ONE satellite" moves.

    The plain score() recounts all N x N arrows after every move: O(N^2) work.
    But moving satellite i only changes the 2(N-1) arrows that start or end at i.
    So we keep, for every snapshot and every plane, a table that says HOW MANY
    pairs of satellites make each possible arrow (an arrow is (du, dw), with
    du, dw between -(g-1) and g-1, so (2g-1)^2 possible arrows).
    The number of distinct arrows = the number of table entries above zero.
    A move removes satellite i's old arrows from the tables and adds its new
    ones: O(N) work instead of O(N^2).
    """

    def __init__(self, solver, state):
        self.s = solver
        g = solver.g
        self.side = 2 * g - 1
        self.size = self.side ** 2                       # entries per table
        self.zero = (g - 1) * self.side + (g - 1)        # where the arrow (0, 0) is
        self.pa = np.array([a for a, _ in PLANES])       # first axis of each plane
        self.pc = np.array([c for _, c in PLANES])       # second axis of each plane
        # table of (time k, plane p) starts at (3k + p) * size; arrow (du, dw) sits
        # at zero + du * side + dw inside it
        self.offset = (np.arange(9) * self.size).reshape(3, 1, 3) + self.zero
        self.cells, self.on = self._cells(state)         # (3, N, 3) squares, (3, N) on grid?
        self.counts = np.zeros(9 * self.size, dtype=np.int32)
        self.counts[np.arange(9) * self.size + self.zero] = 1   # the zero arrow (i - i) always exists
        for i in range(solver.N):                        # each pair once (arrows i->j and j->i)
            np.add.at(self.counts, self._arrows(i, self.cells[:, i], self.on[:, i], only_after=True), 1)
        self.distinct = np.count_nonzero(self.counts.reshape(9, self.size), axis=1)
        self.score = self._score(self.distinct, self.on)

    def _cells(self, state):
        g = self.s.g
        pts = np.einsum("nj,kij->kni", state, self.s.R)  # (3 times, N, 3)
        on = np.all(np.abs(pts) < 1, axis=2)
        return (pts * g / 2 + g // 2).astype(int), on

    def _arrows(self, i, ci, on_i, only_after=False):
        """Table positions of all arrows between satellite i (at squares ci, on-grid
        flags on_i, for the 3 times) and the other satellites, in both directions."""
        diff = ci[:, None, :] - self.cells               # (3 times, N, 3 axes)
        du, dw = diff[:, :, self.pa], diff[:, :, self.pc]    # (3 times, N, 3 planes)
        mask = on_i[:, None] & self.on                   # both on the grid
        mask[:, i] = False                               # not with itself
        if only_after:
            mask[:, :i + 1] = False
        fwd = self.offset + du * self.side + dw          # arrow i -> j
        rev = self.offset - du * self.side - dw          # arrow j -> i
        return np.concatenate([fwd[mask].ravel(), rev[mask].ravel()])

    def _score(self, distinct, on):
        if np.any(on.sum(axis=1) == 0):
            return 0.0                                   # an empty snapshot scores 0
        return -distinct.reshape(3, 3).sum(axis=1).min() / self.size

    def try_move(self, i, new_row):
        """Score if satellite i got the 6 start numbers new_row (nothing is changed yet)."""
        ci, on_i = self._cells(new_row[None, :])
        ci, on_i = ci[:, 0], on_i[:, 0]
        old = self._arrows(i, self.cells[:, i], self.on[:, i])
        new = self._arrows(i, ci, on_i)
        counts = (self.counts + np.bincount(new, minlength=self.counts.size)
                  - np.bincount(old, minlength=self.counts.size))
        distinct = np.count_nonzero(counts.reshape(9, self.size), axis=1)
        on = self.on.copy()
        on[:, i] = on_i
        self._pending = (i, ci, on_i, counts, distinct)
        return self._score(distinct, on)

    def accept(self, new_score):
        """Keep the move tried last."""
        i, ci, on_i, counts, distinct = self._pending
        self.cells[:, i], self.on[:, i] = ci, on_i
        self.counts, self.distinct = counts, distinct
        self.score = new_score


class Solver:
    def __init__(self, problem_name, seed=0):
        self.P = GrailProblem(problem_name)
        self.N = self.P.n_sat
        self.g = self.P.grid_size
        self.rng = np.random.default_rng(seed)

        # The 3 STMs, keeping only the 3 position rows (x, y, z).
        # At t1 and t2 we divide by the inflation factor 1.23 right here,
        # so the matrices give positions "as seen on the grid".
        R = self.P.stms[:, :3, :].copy()      # shape (3 times, 3 rows, 6 columns)
        R[1:] /= self.P.inflation_factor
        self.R = R

        # ---- Version 1: calculate the velocity from the start position -------
        # Position at time k = R_k[:, :3] @ p  +  R_k[:, 3:] @ v
        # We want the position at t1 and at t2 to equal p (stay in the same square):
        #       A @ v = (I - B) @ p        6 equations, 3 unknowns -> least squares
        A = np.vstack([R[1][:, 3:], R[2][:, 3:]])        # 6 x 3
        B = np.vstack([R[1][:, :3], R[2][:, :3]])        # 6 x 3
        I = np.vstack([np.eye(3), np.eye(3)])            # 6 x 3
        self.V = np.linalg.pinv(A) @ (I - B)             # 3 x 3:  v = V @ p

        # ---- Version 2: calculate all 6 start numbers from t0 and t2 ---------
        # [position at t0; position at t2] = [R_0; R_2] @ state     (6 x 6, square)
        # so  state = inverse([R_0; R_2]) @ [position at t0; position at t2]
        self.steer_matrix = np.linalg.inv(np.vstack([R[0], R[2]]))

    # ------------------------------------------------------------------------
    def velocity_for(self, p):
        """Version 1: best-compromise start velocity for start position(s) p."""
        return np.clip(p @ self.V.T, -10, 10)

    def state_from(self, at_t0, at_t2):
        """Version 2: the 6 start numbers that put a satellite at `at_t0` (t0)
        and `at_t2` (t2, as seen on the grid). Clipped to the allowed bounds."""
        state = np.hstack([at_t0, at_t2]) @ self.steer_matrix.T
        state[..., :3] = np.clip(state[..., :3], -INSIDE, INSIDE)
        state[..., 3:] = np.clip(state[..., 3:], -10, 10)
        return state

    def score(self, pos, vel):
        """Same result as the official fitness, but faster.

        Instead of the 2D autocorrelation we count the distinct arrows directly:
        all differences between occupied squares, plus the zero arrow.
        """
        g = self.g
        state = np.hstack([pos, vel])                    # N x 6
        sums = []
        for k in range(3):
            pts = state @ self.R[k].T                    # N x 3 positions on the grid
            pts = pts[np.all(np.abs(pts) < 1, axis=1)]   # drop satellites off the grid
            if len(pts) == 0:
                return 0.0                               # empty snapshot -> score 0
            cells = (pts * g / 2 + g // 2).astype(int)   # same snapping as the official code
            total = 0
            for a, b in ((0, 1), (0, 2), (1, 2)):        # XY, XZ, YZ shadows
                occupied = np.unique(cells[:, a] * g + cells[:, b])   # one id per square
                u, w = occupied // g, occupied % g
                arrows = (u[:, None] - u[None, :]) * (2 * g) + (w[:, None] - w[None, :])
                total += len(np.unique(arrows))         # distinct arrows (includes zero)
            sums.append(total)
        return -min(sums) / (2 * g - 1) ** 2            # worst snapshot, minus sign

    def blame(self, state):
        """How much each satellite is to blame for WASTED arrows in the worst snapshot.

        A wasted arrow is one that another pair of satellites already makes (a
        duplicate), so it adds nothing to the score. For every satellite we count
        the duplicate arrows it is part of. A satellite that is off the grid
        adds no arrows at all, so it gets the biggest blame. Used by the
        "targeted" move: fix the satellites that cause the most waste.
        """
        g, N = self.g, self.N
        per_time, sums = [], []
        for k in range(3):
            pts = state @ self.R[k].T
            on = np.all(np.abs(pts) < 1, axis=1)
            cells = (pts * g / 2 + g // 2).astype(int)
            b = np.where(on, 0.0, float(N))             # off the grid: blame N
            idx = np.flatnonzero(on)
            total = 0
            for a, c in ((0, 1), (0, 2), (1, 2)):
                u, w = cells[idx, a], cells[idx, c]
                arrows = (u[:, None] - u[None, :]) * (2 * g) + (w[:, None] - w[None, :])
                _, inv, counts = np.unique(arrows, return_inverse=True, return_counts=True)
                n_dup = counts[inv.reshape(arrows.shape)] - 1   # other pairs with the same arrow
                np.fill_diagonal(n_dup, 0)                      # the zero arrow of i - i is fine
                b[idx] += n_dup.sum(axis=1)
                total += len(counts)
            per_time.append(b)
            sums.append(total)
        worst = min(sums)
        return sum(b for b, s in zip(per_time, sums) if s == worst)

    # ---- Version 1 moves ------------------------------------------------------
    def move_velocity(self, pos, vel):
        """Change ONE satellite. Returns new copies of pos and vel."""
        pos, vel = pos.copy(), vel.copy()
        i = self.rng.integers(self.N)
        r = self.rng.random()
        if r < 0.5:      # nudge: move it a little, recalculate its velocity
            pos[i] = np.clip(pos[i] + self.rng.normal(0, 0.1, 3), -INSIDE, INSIDE)
            vel[i] = self.velocity_for(pos[i])
        elif r < 0.7:    # jump: put it somewhere random, recalculate its velocity
            pos[i] = self.rng.uniform(-INSIDE, INSIDE, 3)
            vel[i] = self.velocity_for(pos[i])
        else:            # fine-tune: keep the position, adjust the velocity a little
            vel[i] = np.clip(vel[i] + self.rng.normal(0, 0.3, 3), -10, 10)
        return pos, vel

    # ---- Version 2 moves ------------------------------------------------------
    def move_steer(self, at_t0, at_t2, i=None):
        """Change where ONE satellite is at t0 and/or t2. Returns (i, new t0, new t2).
        If i is not given, the satellite is chosen at random."""
        if i is None:
            i = self.rng.integers(self.N)
        a, b = at_t0[i].copy(), at_t2[i].copy()
        cell = 2 / self.g                               # the width of one square
        r = self.rng.random()
        if r < 0.25:   a += self.rng.normal(0, cell, 3)          # nudge at t0
        elif r < 0.5:  b += self.rng.normal(0, cell, 3)          # nudge at t2
        elif r < 0.6:  a = self.rng.uniform(-1, 1, 3)            # jump at t0
        elif r < 0.7:  b = self.rng.uniform(-1, 1, 3)            # jump at t2
        elif r < 0.85:                                           # shift both the same way
            d = self.rng.normal(0, cell, 3); a += d; b += d
        else:                                                    # nudge one axis at both times
            k = self.rng.integers(3)
            a[k] += self.rng.normal(0, cell); b[k] += self.rng.normal(0, cell)
        return i, a, b

    # ------------------------------------------------------------------------
    def anneal(self, iters, temp0, method="steer", start=None, verbose=True):
        """Simulated annealing. With temp0 = 0 it is plain hill climbing
        (only better-or-equal changes are kept). `start` = (pos, vel) to continue from."""
        if start is not None:
            pos, vel = start
            pos = np.clip(pos, -INSIDE, INSIDE)
        else:
            pos = self.rng.uniform(-0.3, 0.3, (self.N, 3))   # start near the centre
            vel = self.velocity_for(pos)
        state = np.hstack([pos, vel])
        # where each satellite is at t0 and t2 (used by version 2)
        at_t0, at_t2 = state @ self.R[0].T, state @ self.R[2].T
        steer = method in ("steer", "targeted")
        if steer:                                       # fast score for one-satellite moves
            counter = ArrowCounter(self, state)
            cur = counter.score
        else:
            cur = self.score(state[:, :3], state[:, 3:])
        best, best_state = cur, state.copy()
        if method == "targeted":
            blame = self.blame(state)
        self.history = [(0, best)]                      # (step, best score so far), for plots
        record_every = max(1, iters // 200)
        t_start = time.time()
        for it in range(iters):
            temp = temp0 * (1 - it / iters) + 1e-12     # temperature falls to ~0
            if steer:
                i = None
                # targeted: half of the moves pick a satellite that causes wasted
                # arrows (the more waste, the more likely it is picked)
                if method == "targeted" and blame.sum() > 0 and self.rng.random() < TARGETED_SHARE:
                    i = self.rng.choice(self.N, p=blame / blame.sum())
                i, a, b = self.move_steer(at_t0, at_t2, i)
                new_state = state.copy()
                new_state[i] = self.state_from(a, b)
                new = counter.try_move(i, new_state[i])
            else:
                p, v = self.move_velocity(state[:, :3], state[:, 3:])
                new_state = np.hstack([p, v])
                new = self.score(new_state[:, :3], new_state[:, 3:])
            # Lower is better. Always accept better or equal; accept worse
            # with a probability that shrinks as the temperature falls.
            if new <= cur or self.rng.random() < np.exp((cur - new) / temp):
                state, cur = new_state, new
                if steer:                               # actual positions (after clipping)
                    counter.accept(new)
                    at_t0[i], at_t2[i] = state[i] @ self.R[0].T, state[i] @ self.R[2].T
                if method == "targeted":
                    blame = self.blame(state)
                if cur < best:
                    best, best_state = cur, state.copy()
            if (it + 1) % record_every == 0:
                self.history.append((it + 1, best))
            if verbose and (it + 1) % max(1, iters // 10) == 0:
                print(f"  step {it + 1:>7}/{iters}   current {cur:.4f}   best {best:.4f}"
                      f"   ({time.time() - t_start:.0f} s)", flush=True)
        return best_state[:, :3], best_state[:, 3:]

    def to_x(self, pos, vel):
        """Pack into the official order [all dx, all dy, all dz, all dvx, all dvy, all dvz]."""
        return np.concatenate([pos.T.ravel(), vel.T.ravel()])

    def from_x(self, x):
        """Unpack the official order into (pos, vel), one row per satellite."""
        table = self.P.decode(x)
        return table[:, :3].copy(), table[:, 3:].copy()


def saved_solution(name):
    path = SOLUTIONS / f"{name}.json"
    if not path.exists():
        return None
    return np.array(json.loads(path.read_text())[0]["decisionVector"])


def main():
    parser = argparse.ArgumentParser(description="GRAIL solver")
    parser.add_argument("problem", choices=list(SHORT_NAMES))
    parser.add_argument("--iters", type=int)
    parser.add_argument("--temp", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warm", action="store_true", help="continue from the saved solution")
    parser.add_argument("--method", choices=["steer", "targeted", "velocity"], default="steer")
    args = parser.parse_args()

    name = SHORT_NAMES[args.problem]
    iters = args.iters or DEFAULTS[name][0]
    temp = DEFAULTS[name][1] if args.temp is None else args.temp
    print(f"{name}: method {args.method}, {iters} steps, temperature {temp}, seed {args.seed}"
          + (", warm start" if args.warm else ""))

    solver = Solver(name, seed=args.seed)
    start = None
    if args.warm and saved_solution(name) is not None:
        start = solver.from_x(saved_solution(name))
    pos, vel = solver.anneal(iters, temp, method=args.method, start=start)
    x = solver.to_x(pos, vel)

    # Check with the official scoring logic (grail_eval.py)
    official = solver.P.fitness(x)[0]
    print(f"\nofficial fitness: {official:.4f}")
    print(solver.P.fill_factors(x).round(4), "  <- rows t0,t1,t2; columns XY,XZ,YZ")

    # Save a submission file (only if it beats the file already saved)
    old_x = saved_solution(name)
    if old_x is not None:
        old = solver.P.fitness(old_x)[0]
        if old <= official:
            print(f"kept the saved solution ({old:.4f} is at least as good)")
            return
    SOLUTIONS.mkdir(exist_ok=True)
    submission = [{
        "decisionVector": x.tolist(),
        "problem": name,
        "challenge": "spoc-3-interferometric-mission",
    }]
    (SOLUTIONS / f"{name}.json").write_text(json.dumps(submission))
    print(f"saved to {SOLUTIONS / (name + '.json')}")


if __name__ == "__main__":
    main()
