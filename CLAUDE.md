# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

PABLO (PAttern-Based LOcal explanations) is the research/experiment code for a paper on
pattern-aware local explanations for outcome-based Predictive Process Monitoring (PPM). It is
a research pipeline, not a library with a test suite: correctness is judged by re-running
experiments and inspecting the resulting CSVs/plots, not by unit tests.

The pipeline builds on a bundled package, `nirdizati_light/`, which provides the reusable PPM
building blocks (log loading, trace encoding, predictive models, hyperparameter search,
counterfactual explanation, pattern discovery). The root-level scripts (`impressed_pipeline_complex.py`,
`evaluate_results.py`, `dataset_confs.py`, `DatasetManager.py`) are the experiment drivers that
wire those building blocks together for the paper's experiments.

## Setup and running experiments

```bash
pip install -e .          # installs nirdizati_light + pinned deps from setup.py
```

Key third-party deps are pinned/forked in `setup.py`: `dice_ml` and `declare4py` are installed
from specific GitHub forks (`abuliga/DiCE`, `abuliga/declare4py`), and `pandas`/`pm4py`/`numpy`
are pinned to specific versions — don't casually bump these, the pattern-discovery and
counterfactual code depends on their exact behavior.

Datasets are not checked into git (see `.gitignore`: `/datasets`, `/results`, `/results_mix`).
Download and unzip the datasets archive linked in `README.md` into `datasets/` before running
anything; each dataset lives under `datasets/<name>/full.xes`.

Run the full experiment pipeline:

```bash
python impressed_pipeline_complex.py
```

The `dataset_list` dict and `methods` list at the bottom of `impressed_pipeline_complex.py`
(under `if __name__ == '__main__':`) control which datasets/prefix lengths/discovery methods
run — comment/uncomment entries there rather than adding CLI args. There is no argparse/config
file layer; every experiment parameter lives in the `CONF` dict literal in that `__main__` block
(predictive model, explainer, hyperopt target/epochs, seed, train/val/test split, etc.) — copy
and edit it in place for one-off experiment variants.

After a run, `evaluate_results.py` aggregates `results_mix/<dataset>_results_impressed.csv` by
`prefix_length`/`data_dependency` and writes summary CSVs/plots to `evaluation/`. Edit the
hardcoded `file_path` at the bottom of that script to point at a different results file.

Outputs land in `results/` (predictive-model metrics, decision-tree visualizations under
`results/process_models`) and `results_mix/` (per-discovery-method pattern/counterfactual CSVs
and per-case decision-tree SVGs) — both are runtime-generated and gitignored.

## Pipeline architecture

`impressed_pipeline_complex.py::run_simple_pipeline(CONF, dataset_name)` is the orchestrator. Per
run it:

1. **Loads the log** via `nirdizati_light/log/common.py::get_log` (`.xes` via `pm4py.read_xes`,
   `.csv` via `import_log_csv`), then applies dataset-specific event/trace attribute renames
   (sepsis, bpic2012, BPIC17, BPIC11 each need different column fixups — see the top of
   `run_simple_pipeline`).
2. **Encodes traces** via `nirdizati_light/encoding/common.py::get_encoded_df`, which dispatches
   on `CONF['feature_selection']` (`EncodingType`: `SIMPLE`, `SIMPLE_TRACE`, `FREQUENCY`,
   `COMPLEX`, `BINARY`, `LORELEY`, `LORELEY_COMPLEX`) to the matching module under
   `nirdizati_light/encoding/feature_encoder/`, then encodes categoricals/numerics with
   `encoding/data_encoder.py::Encoder` (label/one-hot + min-max scaling). The pipeline builds
   *two* encodings in parallel: the model-facing `full_df` (per `CONF['feature_selection']`) and
   a `COMPLEX` encoding (`full_df_timestamps`) that retains timestamps, used later for pattern
   discovery/alignment.
3. **Trains the black-box predictive model**: `predictive_model/predictive_model.py::PredictiveModel`
   wraps the model type from `ClassificationMethods` (`RANDOM_FOREST`, `XGBOOST`, `LSTM`, `PERCEPTRON`,
   `MLP`, `SVM`, `KNN`, `SGDCLASSIFIER`, `DT`); hyperparameters come from
   `hyperparameter_optimisation/common.py::retrieve_best_model` (hyperopt TPE search, target from
   `HyperoptTarget`: `AUC`/`F1`/`MAE`/`ACCURACY`).
4. **Generates local counterfactual explanations**: `explanation/common.py::explain` forwards to
   `explanation/wrappers/dice_impressed.py`, which uses a forked DiCE (`dice_ml`) to generate
   counterfactuals (genetic / genetic_conformance / random / iterative), scores them (proximity,
   sparsity, diversity, plausibility), and — this is the PABLO-specific step — calls
   `model_discovery` to mine DECLARE constraints (via `declare4py`) over the counterfactual
   neighborhood and `conformance_score` to score counterfactuals against those patterns.
5. **Runs IMPresseD pattern discovery** (only when `CONF['impressed_pipeline']` is true):
   `pattern_discovery/common.py::discovery` dispatches to
   `pattern_discovery/wrappers/impressed_wrapper.py`, which builds per-case temporal event graphs
   (`pattern_discovery/utils/IMIPD.py::Trace_graph_generator`, cached as `EventLogGraph.pickle`)
   and runs `pattern_discovery/utils/Auto_IMPID.py::AutoPatternDetection.AutoStepWise_PPD` — an
   iterative pattern-growth search scored on a Pareto front of outcome/frequency/likelihood/case-distance
   interest. Its output is an interpretable per-case pattern-occurrence feature table
   (train/test), which becomes the training data for a "glass-box" `DecisionTreeClassifier`
   surrogate (`ClassificationMethods.DT`) meant to approximate the black-box model locally.
   `CONF['discovery_method']` (`independent` / `independent_complex_index` / `dependent` /
   `dependent_True`) selects one of the four pattern encodings from the paper — see the mapping
   at the bottom of `run_simple_pipeline` (CFP / CALL / FCP / DCP respectively) and in `README.md`.
6. **Evaluates the surrogate's fidelity**: `pattern_discovery/utils/Alignment_Check.py::alignment_check`
   re-aligns the discovered patterns against held-out cases (via `nirdizati_light/evaluation/common.py::evaluate_classifier`,
   which returns `auc`/`f1_score`/`accuracy`/`precision`/`recall`), producing the `local_fidelity`
   (surrogate vs. black-box on the counterfactual neighborhood) and `global_fidelity` (surrogate
   vs. black-box/ground truth on the full test set) metrics that are the paper's core comparison
   axis across the four discovery methods and prefix lengths. Per-case decision-tree SVGs are
   rendered with `dtreeviz`.

`dataset_confs.py::DatasetConfs` is a static, per-dataset-name config (case/activity/timestamp/label
columns, static/dynamic categorical/numeric column lists) consumed throughout the pipeline above.
`DatasetManager.py::DatasetManager` is a separate, higher-level operational wrapper around
`DatasetConfs` (temporal/random train-test splitting, prefix generation, k-fold helpers) — it is
not used by `impressed_pipeline_complex.py`'s own splitting logic, so don't assume the two stay
in sync; check which one a given script actually imports.

`nirdizati_light/confusion_matrix_feedback/` (`confusion_matrix_feedback.py`,
`randomise_features.py`) is a separate, standalone feedback/debiasing utility (mines
frequent misclassification patterns via `pymining`, then randomizes the implicated features in
training data) — not wired into `impressed_pipeline_complex.py`.

## Working in this codebase

- Discovery/pattern-graph pickles are cached on disk per dataset/case (`EventLogGraph.pickle`,
  `discovery_path` directories under `results_mix/`) — stale caches from a previous run's config
  can silently produce wrong results if you change encoding/data_dependency without clearing
  `results_mix/`.
- Dataset-specific column renames (sepsis `org:group`→`Resource`, bpic2012 `AMOUNT_REQ`→`AMOUNTREQ`,
  BPIC17 `org:resource`→`Resource`, BPIC11 `Producercode`→`Resource`, etc.) live inline at the top
  of `run_simple_pipeline` — when adding a new dataset, add its fixups there and a matching entry
  in `dataset_confs.py::DatasetConfs`.
- The four `discovery_method` values are not interchangeable code paths with the same shape —
  each has different column-filtering/merging logic later in `run_simple_pipeline` (search for
  `CONF['discovery_method'] ==` to find every branch that needs updating together).
