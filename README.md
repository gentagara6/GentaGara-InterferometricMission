# GRAIL – SpOC 3 Interferometric Mission

Course project for *Design and Analysis of Algorithms*, based on the GRAIL challenge
from ESA's Space Optimisation Competition (GECCO 2024):
https://optimize.esa.int/challenge/spoc-3-interferometric-mission/About

Satellites fly near a mothership in an Earth–Moon orbit. For each satellite we choose a
start position and a start velocity. The goal is a "Golomb pattern": all baselines (arrows
between satellites) different, at three times: at the start, after 1 orbit and after 2 orbits.
The score is the worst of the three snapshots. Lower fitness is better.

## Results

| Instance                  | Satellites | Fitness            | ESA leaderboard (2024) | Rank          | Upper bound                   |
| ------------------------- | ---------- | ------------------ | ---------------------- | ------------- | ----------------------------- |
| tiny-observatory-in-dro   | 5          | **−0.1429** | 1st: −0.143           | tied 1st      | −0.1429 (optimal)            |
| large-observatory-in-dro  | 40         | **−1.9340** | 1st: −1.923           | **1st** | −2.79 (probably unreachable) |
| large-observatory-in-halo | 40         | **−1.6508** | 1st: −1.596           | **1st** | −2.79 (probably unreachable) |

Version 1 of the method reached −1.42 (DRO) and −1.23 (halo). Version 2 (below) brought
them to −1.898 and −1.578 in 8-minute runs, and an overnight multi-start search with
`long_run.py` raised them to −1.9161 and −1.6187. After the fast arrow counter (point 5
below) made each step about 6× cheaper, a few more hours took large DRO to −1.9280, and an overnight run to −1.9340; a day-long run with the fast counter took large halo to −1.6437, and a second night to −1.6508. Solutions are in `solutions/` in the
competition's submission format, and they score the same under ESA's evaluation code
(no satellite is within 0.001 of a square edge at t1 or t2, far more than the difference
between the SciPy and heyoka physics).

## Method: choose where each satellite is at t0 and t2, calculate the rest

1. **Physics shortcut.** The mothership's orbit is simulated once. This gives three 6×6
   state transition matrices (STMs). A satellite's position at each snapshot is
   STM × (its 6 start numbers), so the map from start state to positions is **linear**.
2. **Version 1: calculate the velocities.** At t0 a satellite is at its start position. Its
   3 velocity numbers should keep it in the same square at t1 and t2 (6 targets, 3 unknowns:
   an overdetermined system), solved by **least squares**. The search only moves start
   positions. (`python solver.py large-dro --method velocity`)
3. **Version 2: steer two snapshots (default).** The search instead moves where each satellite
   *is* at t0 and at t2, in grid coordinates. Those 6 numbers fix the 6 start numbers
   exactly (one square 6×6 linear system, inverted once); the t1 position follows. The
   search now controls two of the three scored snapshots directly. Same search, same
   budget: about 25% better scores.
4. **Search.** Trying every placement is impossible (441 choose 40 ≈ 10^57). We use
   **simulated annealing**: repeatedly change one satellite, keep the change if the score
   improves or stays equal, and sometimes keep a slightly worse change early on, so the
   search doesn't get stuck. `--warm` continues from the saved solution.
5. **Fast scoring.** Inside the search, the distinct arrows are counted directly instead of
   with the 2D autocorrelation. Better still, a move changes only one satellite, so only its
   2(N−1) arrows change: `ArrowCounter` keeps a count of how many pairs make each possible
   arrow and updates just those, O(N) work per move instead of O(N²). It gives exactly the
   same scores (checked on thousands of random moves). One score is about 9× faster; a
   whole search step (which also builds the move and solves the start numbers) about 4×
   on an idle CPU and 6× in the 4-worker long run, so the long search can cool much more
   slowly. The final answer is always
   re-checked with the official scoring logic.
6. **Tried and rejected: targeted moves** (`--method targeted`). Half of the moves pick a
   satellite that causes many duplicate arrows instead of a random one. On large DRO it was
   worse from a fresh start and equal from the saved best: the waste is spread over all 40
   satellites almost evenly (most blamed 125, average 99), so aiming barely helps and makes
   the search less varied.

## Files

| File                                        | What it does                                                                                                                                                                                                 |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `solver.py`                               | The solver described above                                                                                                                                                                                   |
| `long_run.py`                             | Multi-day search: several searches in parallel (reheats from the best + fresh restarts), saves every improvement, safe to stop any time; log in `results/long_run.log`                                     |
| `grail_eval.py`                           | Official ESA scoring logic, with SciPy instead of heyoka for the physics, plus comments                                                                                                                      |
| `experiments.py`                          | Small experiments used to understand the problem                                                                                                                                                             |
| `recipes.py`                              | Prints the STM "recipes" for y at t1 and t2                                                                                                                                                                  |
| `grail_study_guide.html`                  | Visual study notes, including how `solver.py` and `long_run.py` work                                                                                                                                     |
| `solutions/*.json`                        | Best solutions found                                                                                                                                                                                         |
| `compare.py`                              | Compares 5 algorithms (random, random + calculated velocities, annealing version 1, hill climbing and annealing version 2) on the same evaluation budget → `results/comparison.json`                      |
| `visualize.py`, `results_template.html` | Builds `results/grail_results.html`: animation of each solution, its scored shadows and baselines, the algorithm comparison, the long search's progress and the scorer speed-up, and the orbit eigenvalues |
| `results/long_run_progress.json`          | Best score over time from the long search, extracted from `results/long_run.log` (the log itself is not in git)                                                                                            |

## Run

```bash
pip install -r requirements.txt
python solver.py tiny          # about 10 s
python solver.py large-dro     # about 2 min
python solver.py large-halo    # about 2 min
python solver.py large-dro --warm --temp 0.001 --iters 200000   # continue from the saved solution
```

For a long search (hours or days; stop with Ctrl+C, run again to continue):

```bash
python long_run.py large-dro large-halo --workers 4
```

Then, for the results page (open `results/grail_results.html` in a browser):

```bash
python compare.py       # about 8 min
python visualize.py
```

Use `--seed N` to try a different random search and `--iters N` for a longer one.
A new solution file is only written when it beats the saved one.

## Notes

- The official code uses heyoka to build the STMs. heyoka isn't available for Windows with
  Python 3.14, so `grail_eval.py` builds them with SciPy. It gives the same scores as the
  official code (tested on 6,000 random solutions).
- The website formula says "max" over the three times, but the official code uses "min":
  the worst snapshot sets the score.

## Use of AI

This project was developed with help from Claude (Anthropic).
It was used as a tutor, to explain the problem and check my answers to study questions
(see `grail_study_guide.html`), and as a coding assistant for the solver, the long search,
the fast scorer and the results page. The experiments, decisions and checks against the
official ESA evaluation code were done together.
