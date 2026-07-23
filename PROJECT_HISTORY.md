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
| `v5_ca_only` (v5) | 2026-07-21 02:55→14:38 | sequential | 1 / 70 / 8 | **42,261 s (11h44m)** | `runs_archive/v5_ca_only/` (+`.log`) | completed |

> v1–v3 above all used `sepsis_cases_1` [7,9,13,16] with **all 4 methods**. **v5 differs**: datasets
> `bpic2012_O_ACCEPTED-COMPLETE` [15,20,25,30] + `sepsis_cases_2` [7,9,13,16], split **70/10/20**,
> and **only the 2 CA-IMPresseD encodings** `['dependent','dependent_True']` (FCP+DCP). (There was
> also an aborted `v4_two_datasets` — same 2 datasets but 4 methods, bpic2012 prefixes [20,25,30,35],
> split 70/15/15 — stopped and discarded after prefix 20 once the paper mismatch was found; see F4.)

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

**v5_ca_only per-pair `run_all_methods_for_prefix` seconds** (sequential; FCP+DCP only):

| dataset · prefix | seconds | (h:m) |
|---|---|---|
| bpic2012 · 15 | 2,579 | 43 m |
| bpic2012 · 20 | 6,822 | 1 h 54 m |
| bpic2012 · 25 | 13,286 | 3 h 41 m |
| bpic2012 · 30 | 13,087 | 3 h 38 m |
| sepsis_2 · 7 | 664 | 11 m |
| sepsis_2 · 9 | 690 | 11.5 m |
| sepsis_2 · 13 | 1,668 | 28 m |
| sepsis_2 · 16 | 3,078 | 51 m |

bpic2012 = ~9 h 56 m (94% of run); sepsis = ~1 h 42 m. 478/480 instances succeeded.

> **F6 — v5 runtime + fidelity findings (2026-07-21).** (1) **Encoding drop 4→2 saved ~25%, not
> ~50%** at matched prefix 20: v4 (4 enc) 9,070 s → v5 (2 enc) 6,822 s. (2) **Worker utilization is
> bounded by `#families × #instances`, not `INNER_N_JOBS`.** With only CA encodings there is 1
> family, so tasks = 1 family × 30 instances = **30 tasks**, so only **30 of 70 cores** ever ran
> (40 idle; each task runs FCP then DCP sequentially in one worker). To fill 70 cores CA-only,
> raise `MAX_TEST_INSTANCES` to ~70. (3) `ps %cpu` on the parent PID is **misleading** (parent just coordinates ≈5%); measure
> real load via summed worker `%cpu` / `/proc/loadavg` (run showed ~30 active workers, load ~35).
> (4) Frozen log-line counts near end-of-pair were **stdout buffering lag**, not stalls — workers
> were active throughout. Fidelity aggregates (`evaluation/v5_*_results.csv`, gitignored):
> bpic2012 local-fidelity 0.74→0.89, sepsis_2 0.85→0.97 (both rise with prefix); global fidelity
> low (bpic2012 ~0.49–0.60, sepsis ~0.20–0.49); **FCP ≈ DCP** throughout.
- **F7 — CF-neighborhood dedup refactor (2026-07-23, branch `dedup_neighborhood`).** The
  counterfactual neighborhood (`explain()`, the dominant `time_cf` cost) was being regenerated
  **once per method** inside `_process_test_instance_impl`, even though it is **encoding-independent**
  (verified: `explain`/`dice_impressed` never read `discovery_method`) and deterministic given the
  seed — so FCP and DCP recomputed the identical neighborhood. Refactor: extracted
  `_generate_neighborhood(x, CONF, ctx)`, called **once per case** in `_process_instance_chain`, and
  the neighborhood (copied, since `synth_log`/`x_eval` are mutated downstream) is reused by every
  method in the chain. This dedups **within a family** (neighborhood gens: CA-only 2→1 per case;
  full 4-method 4→2, i.e. one per family — a further ~2× is possible by sharing across families,
  which needs the task unit changed from `(family, instance)` to `(instance)`). Expected ~35–50%
  per-case speedup (CF-dominated); wall-clock not cleanly measurable under shared-server load.
  **Verified result-identical:** full `sepsis_cases_2` rerun (all prefixes 7/9/13/16, FCP+DCP,
  30 instances, split 70/10/20, seed 56) vs the v5 baseline → **238/238 rows match, 0 diffs** on
  `local_fidelity`/`global_fidelity`/`number_of_patterns`, identical row-set (same 2 deterministic
  failures at prefix 16). Verified earlier at small scale too (3 cases). Not yet committed.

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
- **F3 — paper ↔ code terminology (verified against `docs/outcome_oriented_local_exp.pdf`,
  Vazifehdoostirani et al., EAAI 2025).** The paper = "Outcome-oriented local explanation using
  context-aware process patterns." **PABLO** (Buliga et al. 2024) is the *baseline* framework; the
  paper's contribution is **CA-IMPresseD** (Context-Aware IMPresseD), extending the **IMPresseD**
  discovery framework. Toggle `impressed_pipeline` (README: "PABLO method vs baseline method").
  The four `discovery_method`s = the paper's four encodings (Table 4):

  | `discovery_method` | Encoding | Discovery | `data_dependency` | Context-aware? |
  |---|---|---|---|---|
  | `independent` | CFP (Control-Flow Patterns) | IMPresseD (baseline) | `independent` | ❌ |
  | `independent_complex_index` | CALL (Concatenate ALL) | IMPresseD (baseline) | `independent` | ❌ |
  | `dependent` | FCP (Full Context Patterns) | **CA-IMPresseD** | `dependent` | ✅ |
  | `dependent_True` | DCP (Dynamic Context Patterns) | **CA-IMPresseD** | `dependent` | ✅ |

  The CA step = the `data_dependency == 'dependent'` branch in `Auto_IMPID.py:151` calling
  `Alignment_Check.pattern_annotation` (= paper §4.1.2 discriminative-rule detection over
  intra-/inter-/inner-pattern features, Table 2). RQ1 = pattern-discovery predictive power
  (80/20 split); RQ2 = local-fidelity of the surrogate under each encoding (70/10/20 split, the
  `impressed_pipeline_complex.py` experiment).
- **F4 — config discrepancies found vs paper (2026-07-21).** (a) code had bpic2012 prefixes
  `[20,25,30,35]` but paper Table 6 = **`[15,20,25,30]`**; (b) `train_val_test_split` was
  `[0.7,0.15,0.15]` but paper §5.2.2 (RQ2) = **70/10/20**. Both corrected on 2026-07-21. Matching:
  XGBoost black box, hyperopt TPE→AUC, 2 discovery iterations (`max_extension_step=2`),
  neighborhood 100/outcome, sepsis prefixes `[7,9,13,16]`.
- **F5 — cost structure (why dropping encodings barely speeds wall-clock).** Work =
  `2 families × ~30 instances = ~60 tasks`, all launched at once onto 70 workers (no queueing).
  CF generation (`explain`, the dominant `time_cf`) runs **once per (method, instance)** and is
  method-independent, so it's effectively recomputed per encoding. But per-pair wall-clock is
  gated by the single slowest task, which is a `dependent` (FCP/DCP) task doing the extra
  context-aware discovery — so dropping the cheaper CFP/CALL family cuts total compute ~40–50% yet
  only ~10–30% off wall-clock. Real levers: prefix length and `MAX_TEST_INSTANCES`.

## 6. Open items / next steps

- [x] ~~Commit the uncommitted working edits (§4)~~ — done 2026-07-20 (commit `c452fb4`, pushed).
- [x] ~~Extend beyond `sepsis_cases_1`~~ — v5 ran `bpic2012_O_ACCEPTED-COMPLETE` + `sepsis_cases_2`.
- [x] ~~Regenerate `evaluation/`~~ — done for v5 (per-dataset, tag-namespaced; `evaluation/` gitignored).
- [ ] **Commit the uncommitted edits.** On branch `dedup_neighborhood`: the v5 driver config
      (`__main__` dataset_list/methods, split `70/10/20`), `evaluate_results.py` per-dataset
      generalization, `.gitignore` (docs/*.pdf + *.zip), this `PROJECT_HISTORY.md`, and the **F7
      neighborhood-dedup refactor** (verified result-identical). Plan: separate the experiment-config
      commit from the refactor commit; decide branch (keep `dedup_neighborhood` vs fold into
      `parallel_processing_faster`) and whether to push.
- [ ] (Future) **Across-family neighborhood sharing** — F7 dedups within a family; sharing the
      neighborhood across both families needs the task unit changed from `(family, instance)` to
      `(instance)` (gen once, then run all encodings). ~2× further on CF cost.
- [ ] (Optional) rerun with `MAX_TEST_INSTANCES=70` to fill all 70 cores in the CA-only config (F6.2),
      or restore the CFP/CALL baselines to reproduce the paper's RQ2 CA-vs-baseline comparison.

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

### 2026-07-21 — 2-dataset experiment + paper cross-check
- **Ran `v4_two_datasets`** (bpic2012_O_ACCEPTED-COMPLETE + sepsis_cases_2, all 4 methods,
  sequential `OUTER=1 INNER=70`). bpic2012 prefix 20 = **9,070 s (2h31m)**; heavy tail from a few
  instances with `time_cf` up to ~4,900 s. **Aborted** partway — misconfigured vs paper (see F4).
- **Read the paper** (`docs/outcome_oriented_local_exp.pdf`) and cross-checked terminology/config
  against the code → recorded **F3** (encoding mapping), **F4** (discrepancies), **F5** (cost model).
- **Killed v4** (had to also `pkill -9` ~60 orphaned loky workers reparented to init — killing the
  parent alone left workers writing files), cleaned `results/`+`results_mix/`, removed v4 log.
- **Applied paper-matching edits**: split → 70/10/20; bpic2012 prefixes → `[15,20,25,30]`; `methods`
  → `['dependent','dependent_True']` (FCP+DCP, the CA-IMPresseD encodings only — drops the CFP/CALL
  baselines, so RQ2's CA-vs-baseline comparison is not reproduced by this run). `MAX_TEST_INSTANCES`
  kept at 30.
- **Launched `v5_ca_only`** (`RUN_LABEL=v5_ca_only`, log `results_v5_ca_only.log`, PID in
  `scratchpad/v5_pid.txt`), 20-min monitoring cron re-armed.
- Note: `pipelines = [True]` at `__main__` is **dead code** (never read); real toggle is
  `base_conf['impressed_pipeline']`.
- **v5_ca_only completed** 14:38, total **42,261 s (11h44m)**, 8/8 pairs (see §3 table + F6).
- **Archived** to `runs_archive/v5_ca_only/` (+`.log`); recreated empty `results/` + `results_mix/`.
- **Aggregated** via `evaluate_results.py` (generalized it to write per-dataset, tag-namespaced
  outputs pointing at the archived `results_mix/`) → `evaluation/v5_bpic2012_O_ACCEPTED_*` and
  `evaluation/v5_sepsis_cases_2_*` (CSV + 2 plots each; `evaluation/` gitignored).
- **Built `v5_results_bundle.zip`** — curated, LLM-oriented sample of the results (README +
  key CSVs + one worked example case + context docs) for onboarding another model.

### 2026-07-23 — CF-neighborhood dedup refactor + verification
- **Implemented F7** on branch `dedup_neighborhood`: extracted `_generate_neighborhood`, called once
  per case in `_process_instance_chain`; `_process_test_instance_impl` now consumes the shared
  neighborhood (copying `synth_log`/`x_eval`). Trimmed now-unused ctx unpacks. Confirmed `explain()`
  is called exactly once (in the helper) and that CF generation never reads `discovery_method`.
- **Verified result-identical** against the v5 baseline: full `sepsis_cases_2` rerun (all 4 prefixes,
  FCP+DCP, 30 instances) → **238/238 rows identical, 0 diffs** on local/global fidelity + pattern
  counts, identical row-set. (Timing was inflated by shared-server load ~97 vs v5's ~35 — environmental,
  not the refactor; wall-clock speedup not cleanly measurable under load.)
- **Hygiene:** `.gitignore` now also ignores `docs/*.pdf` (copyrighted paper) and `*.zip` (bundles).
- Not yet committed — see §6 for the pending commit plan.
