# PROJECT_HISTORY.md — PABLO change & run journal

> **What this file is.** A chronological "history book" of every meaningful code change,
> experiment run, decision, and finding in this repo. Its purpose is to let a *fresh
> LLM/agent session* (or a human) reconstruct full context after an interruption, without
> re-deriving anything. **Read this top-to-bottom before starting new work.**
>
> **How to maintain it.** Append, don't rewrite. Newest entries go at the **bottom** of the
> relevant section, and every working session adds a dated block under
> [§7 Session log](#7-session-log). Convert relative dates to absolute (YYYY-MM-DD). Keep the
> [§6 Open items](#6-open-items--next-steps) list current. Companion file: `CLAUDE.md` holds
> the architecture/how-to-work guidance; this file holds the *history*.

---

## 1. Project at a glance

- **PABLO** (PAttern-Based LOcal explanations): research pipeline for pattern-aware local
  explanations in outcome-based Predictive Process Monitoring. Not a library — correctness is
  judged by re-running experiments and inspecting CSVs/plots. See `CLAUDE.md` for architecture.
- **Main driver:** `impressed_pipeline_complex.py` → `run_simple_pipeline` / `run_one_dataset_prefix`.
- **Bundled package:** `nirdizati_light/` (encoding, predictive model, DiCE counterfactuals,
  IMPresseD pattern discovery, alignment/fidelity).
- **Aggregator:** `evaluate_results.py` → writes summaries/plots to `evaluation/`.

## 2. Environment & how to run

- Server: shared, **72 logical cores**. Python **3.10.9** in `.venv/`. Install: `pip install -e .`
  (pinned/forked deps — do not bump; see `setup.py` / `CLAUDE.md`).
- Datasets under `datasets/<name>/full.xes` (gitignored; download per `README.md`).
- Run: `.venv/bin/python impressed_pipeline_complex.py`. Experiment matrix (datasets/prefixes/
  methods) and the `CONF`/`base_conf` dict live in the `__main__` block — edit in place, no CLI args.
- **Concurrency knobs (env vars, read in `__main__`):**
  - `OUTER_N_JOBS` — how many (dataset, prefix_length) pairs run at once. Default **1**.
  - `INNER_N_JOBS` — workers within one pair (method × instance). Default `cpu_total // OUTER_N_JOBS`.
  - `XGB_N_JOBS` — threads per XGBoost fit. Default `min(8, cpu_total)`.
  - `RESERVED_CORES` — cores left free for other users. Default **2** → `cpu_total = 70`.
  - `RUN_LABEL` — tags every `timing_log.csv` row; also name the archive after it. Default = timestamp.
  - `OUTPUT_ROOT` — redirect outputs away from `results/`+`results_mix/` (e.g. `results_v3_optimized`).
  - `MAX_TEST_INSTANCES` — cap test instances (default 30). `SMOKE_TEST=1` → tiny/fast plumbing check.
- Launch style used so far: `nohup .venv/bin/python impressed_pipeline_complex.py > <log> 2>&1 &`.

## 3. Run history

Fixed experiment for all runs to date: dataset **`sepsis_cases_1`**, prefixes **[7, 9, 13, 16]**,
all 4 discovery methods `['independent','independent_complex_index','dependent','dependent_True']`,
XGBoost black box, DiCE `genetic_conformance`, hyperopt AUC/20 epochs, `neighborhood_size=100`,
`max_test_instances=30`, seed **56** (sepsis). Archived under `runs_archive/` (gitignored).

| Run tag | Date | Mode | OUTER/INNER/XGB | Wall-clock | Archive | Status |
|---|---|---|---|---|---|---|
| `full_benchmark_baseline` (v1) | 2026-07-18/19 | — | — | — | `runs_archive/v1_full_benchmark_baseline/` | baseline |
| `full_benchmark_v2_fixed` (v2) | 2026-07-19 02:06→06:56 | parallel | 4 / 17 / 8 | **17,428 s (4h50m)** | `runs_archive/v2_full_benchmark_fixed/` (+`.log`) | completed |
| `v3_optimized` (v3) | 2026-07-19 18:38→21:37 | sequential | 1 / 70 / 8 | **10,742 s (2h59m)** | `runs_archive/v3_optimized/` (+`.log`, +`_precheck.log`) | completed |

**Per-prefix `run_all_methods_for_prefix` seconds** (true per-pair durations; timing measured as
deltas in `run_one_dataset_prefix`):

| prefix | v2 (parallel) | v3 (sequential) |
|---|---|---|
| 7  | 4,480 | 1,242 |
| 9  | 5,768 | 1,527 |
| 13 | 13,169 | 3,648 |
| 16 | 17,403 | 4,255 |

> **Key runtime finding (2026-07-20).** Sequential (`OUTER=1`, all 70 cores per prefix) is
> **~1.9 h faster** than parallel (`OUTER=4`). The "parallel" v2 run was *slower* because 4
> concurrent pairs × ~17 inner workers + XGBoost all contended for 70 cores. In v2 the per-pair
> "seconds" overlap in wall-clock (all 4 prefixes start ~02:06), so total ≈ max(prefix) not sum;
> in v3 they run back-to-back, so total ≈ sum, yet each pair is far faster with no contention.

## 4. Code change history

- **`27a1fe0`** — "add fixes and evaluation script" (baseline; ~v1).
- **`ee7535c`** — "Speed up pipeline via parallel processing" (branch `parallel_processing_faster`).
  Heavy rewrite of `impressed_pipeline_complex.py` (+1190/−451; split into
  `prepare_shared_artifacts` + `run_all_methods_for_prefix` + `run_one_dataset_prefix`, joblib
  outer/inner pools, `_append_csv_safely` with file locks, `log_timing`, env-var knobs), added
  `CLAUDE.md`, touched `hyperparameter_optimisation/common.py`, `predictive_model.py`,
  `dice_impressed.py`, `pattern_discovery/common.py`, `IMIPD.py`, `explanation/common.py`.
- **Uncommitted working edits (as of 2026-07-20)** — the state `v3_optimized` ran with, not yet
  committed:
  - `nirdizati_light/pattern_discovery/utils/IMIPD.py` (~38 lines) — incl. **O(1) condensed-index
    arithmetic** replacing `pair_cases.index(...)` linear search in `similarity_measuring_patterns`
    (verified equivalent by `scripts/test_condensed_index.py`).
  - `nirdizati_light/pattern_discovery/utils/Alignment_Check.py` (~44 lines).
  - `nirdizati_light/pattern_discovery/utils/Auto_IMPID.py` (~25 lines).
  - `nirdizati_light/explanation/wrappers/dice_impressed.py` (~17 lines).
  - (These edits shifted line numbers, which is why v3 tracebacks in `failed_instances.csv` point
    at different lines than v2 — expected, not a regression.)

## 5. Key findings & decisions

- **F1 — v2 ≡ v3 scientifically (2026-07-20).** `full_benchmark_v2_fixed` and `v3_optimized`
  produce **identical results**; only timing columns differ. Verified via
  `scripts/compare_runs.py`:
  - `pred_model_results.csv`: byte-identical.
  - `results_impressed.csv` (keyed by case_id + method): every scientific column identical —
    `local_fidelity`, `global_fidelity`, `number_of_patterns`.
  - `cf_eval_*.csv`: all 63 non-timing columns identical (distances, diversity, plausibility,
    conformance, fidelity, patterns). Note: cf_eval has **no `case_id`** (identity cols are
    single-valued), so compare it with an order-independent **multiset** check, not row-aligned.
  - Only `runtime`/`time_test`/`time_train` differ. ⇒ the optimization changed speed, not science.
    Pipeline is deterministic given seed 56.
- **F2 — known failing instance.** `sepsis_cases_1`, prefix 13, method `dependent_True`,
  instance 10 fails with `ValueError('n_splits=3 cannot be greater than the number of members in
  each class.')` in `Auto_IMPID.AutoStepWise_PPD → Alignment_Check.train_decision_tree`. Occurs
  in **both** v2 and v3 (recorded in `results/failed_instances.csv`). Pre-existing, not new.
- **D1 — archive convention.** Every full run is archived under
  `runs_archive/<tag>/{results,results_mix,evaluation}` + `runs_archive/<tag>.log`. `runs_archive/`
  is gitignored. Don't leave run outputs at repo root.
- **D2 — `.gitignore`.** Ignores `/datasets`, `/results`, `/results_mix`, `/runs_archive`, and
  (added 2026-07-20) `*.log`, so run logs never clutter the repo.
- **D3 — output routing.** `results/` = run/black-box level (`pred_model_results.csv`,
  `process_models/`, `timing_log.csv`, `failed_instances.csv`). `results_mix/` = per-case
  pattern/CF artifacts (`*_results_impressed.csv`, `cf_eval_*.csv`, per-case dirs with
  `EventLogGraph.pickle` caches + decision-tree SVGs). Stale pickle caches can silently corrupt
  results — clear `results_mix/` when changing encoding/data_dependency.

## 6. Open items / next steps

- [x] ~~Commit the uncommitted working edits (§4)~~ — done 2026-07-20 (commit `c452fb4`, pushed).
- [ ] Optional **clean-slate rerun** into the now-empty `results/` with the proven `v3_optimized`
      config (`OUTER_N_JOBS=1 INNER_N_JOBS=70 XGB_N_JOBS=8 RESERVED_CORES=2`, no `OUTPUT_ROOT`).
      Not needed for correctness (F1), only to refresh the working `results/` + regenerate `evaluation/`.
- [ ] Regenerate `evaluation/` (via `evaluate_results.py`) for whichever run is treated as canonical;
      `evaluation/` is now **gitignored** (regenerable output), so it lives only on disk / in archives.
- [ ] (Someday) extend beyond `sepsis_cases_1` — other datasets/prefixes are commented out in `__main__`.

## 7. Session log

### 2026-07-19 — v2 & v3 runs (prior sessions)
- Ran `full_benchmark_v2_fixed` (parallel) 02:06→06:56, then `v3_optimized` (sequential,
  `OUTPUT_ROOT=results_v3_optimized`) 18:38→21:37. Both completed. Landed the O(1) condensed-index
  optimization in `IMIPD.py` (+ equivalence test in scratchpad).

### 2026-07-20 — cleanup, comparison, documentation
- **Investigated the last run.** Established the true latest run is `v3_optimized` (2h59m), not v2
  (its outputs went to `results_v3_optimized/` via `OUTPUT_ROOT`, so the stale `results/timing_log.csv`
  was misleading at first).
- **Cleaned repo of run artifacts.** Moved `results/`, `results_mix/`, root `*.log`, and the
  `results_v3_optimized*` dirs out of the working tree; archived `v3_optimized` into
  `runs_archive/v3_optimized/` (+logs); deleted a duplicate of the already-archived v2 run;
  removed the ad-hoc `pablo_backups/`. Recreated empty `results/` + `results_mix/`.
- **Hygiene.** Added `*.log` to `.gitignore`; deleted stray `impressed_pipeline_complex.py.bak`.
- **Compared v2 vs v3** (`scripts/compare_runs.py`) → **F1**: scientifically identical, timing-only
  differences. Recorded **F2** (known failing instance).
- **Created this file** (`PROJECT_HISTORY.md`) + `scripts/` (persisted the comparator + index test).
- **Repo hygiene + GitHub push.** Untracked build artifacts (`__pycache__/*.pyc`, `*.egg-info/`,
  `.DS_Store`) and regenerable outputs (`cf_list.csv`, `evaluation/`); extended `.gitignore`
  (also `.venv/`). Two commits on `parallel_processing_faster`, pushed to
  `github.com/hosavagyan/PABLO`:
  - `bf7538b` chore: stop tracking build artifacts and run outputs
  - `c452fb4` perf: speed up pattern discovery; add project history + comparison tooling
- Still pending: optional clean-slate rerun (see §6).
