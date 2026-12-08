# Reproducibility check (Kyuhee, 2026-12-07)

In our Nov 20 progress report, Kyuhee cross-checks Nghia's and Cuong's runs from a clean checkout.

**Setup**

- Each branch was checked out as a fresh git worktree of the pushed commit, with no local changes.
- Machine: Apple M5, torch 2.8.0, numpy 2.0.2 (`~/split-inference-venv`).

## Cuong: `origin/Cuong` ae77dfd

| step | result |
|---|---|
| command | `cd split-inference/starter && python run_policy_eval.py` (defaults: 25x/40x, RTT 5/20/50, both models) |
| reference | `split-inference/results/policy_eval_20261201_010905/` in his commit |
| `pooled.csv` (102 rows), `per_trace.csv` (4,080 rows) | **identical** in every metric column, including cuts used |
| what differs | only `decide_us_mean` / `decide_us_p99` (wall-clock decision time) and the absolute paths in `tuned.json` |
| run time | 5.5 min |

**Verdict: reproduces exactly.**

## Nghia: `origin/Nghia` c623d72

| step | result |
|---|---|
| unit tests | `python -m unittest discover -s tests -t . -v`: **20 / 20 pass** (46.5 s) |
| fast smoke run (his §2.2) | `python -m src.run_unified_lomo_benchmark --row0-modes no_row0 --timeout-modes true --folds car --rtts 5,20 --fast-grid --workers 4`: **completes** (42 s) |
| primary run (his §2.3, ~90 min on 16 cores) | not re-run |

**Notes for the report**

- His primary command uses `taskset`, which is Linux-only. On macOS it has to be dropped.
- His BOCPD estimator has `bocpd_backend: auto`. That uses the `bayesian_changepoint_detection`
  library when it is installed, and otherwise falls back to his numpy implementation
  (`src/policy/bocpd_estimator.py::build_bocpd_detector`).
  - The library is not installed in our venv, so every run here used the numpy backend. That includes
    the smoke run, and adaptive_p1 inside `team_eval/run_all_policies.py`.
  - The primary run on ROSE tuned with `--tune-bocpd-backend numpy` and evaluated with `auto`. If
    ROSE had the library, its evaluation backend differs from ours.
  - This was not checked further.

**Verdict:** tests and the smoke pipeline run from a clean checkout. The full numbers were not
re-derived.
