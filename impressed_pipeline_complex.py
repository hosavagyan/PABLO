import os
import sys

# nirdizati_light's pattern-discovery code iterates over set()s of strings
# (e.g. list(set(...)), set(graph.pred[n].keys())) in ways that affect control
# flow, not just cosmetic order. Python randomizes string hashing per process
# by default, so each joblib/outer-pair subprocess could take a different path
# on identical input. Pin PYTHONHASHSEED and re-exec (it's read only at
# interpreter startup) so every child process inherits the same fixed value.
if os.environ.get('PYTHONHASHSEED') != '0':
    os.environ['PYTHONHASHSEED'] = '0'
    os.execv(sys.executable, [sys.executable] + sys.argv)

import logging
import warnings
import fcntl
import numpy as np
import pandas as pd
import pm4py
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from nirdizati_light.encoding.common import get_encoded_df, EncodingType
from nirdizati_light.encoding.constants import TaskGenerationType, PrefixLengthStrategy, EncodingTypeAttribute
from nirdizati_light.encoding.time_encoding import TimeEncodingType
from nirdizati_light.evaluation.common import evaluate_classifier
from nirdizati_light.explanation.common import ExplainerType, explain
from nirdizati_light.explanation.wrappers.dice_impressed import model_discovery
from nirdizati_light.pattern_discovery.common import discovery
from nirdizati_light.hyperparameter_optimisation.common import retrieve_best_model, HyperoptTarget
from nirdizati_light.labeling.common import LabelTypes
from nirdizati_light.log.common import get_log, import_log_csv
from sklearn.feature_selection import RFECV
from sklearn.tree import DecisionTreeClassifier
from nirdizati_light.predictive_model.common import ClassificationMethods, get_tensor
from nirdizati_light.predictive_model.predictive_model import PredictiveModel, drop_columns
import random
from dataset_confs import DatasetConfs
import pickle
import dtreeviz
from declare4py.declare4py import Declare4Py
from declare4py.enums import TraceState
from datetime import datetime
from sklearn import tree
from nirdizati_light.pattern_discovery.utils.Alignment_Check import alignment_check
import itertools
import shutil

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")
import category_encoders as ce


def dict_mean(dict_list):
    mean_dict = {}
    for key in dict_list[0].keys():
        mean_dict[key] = sum(d[key] for d in dict_list) / len(dict_list)
    return mean_dict


# Root directory for every output this script writes (pred_model_results.csv,
# timing_log.csv, process_models/, and results_mix/-equivalent discovery
# outputs). Defaults to 'results' (unchanged behavior). Override with
# `OUTPUT_ROOT=results_smoke_test` to sandbox a smoke-test run away from the
# real benchmark's outputs.
OUTPUT_ROOT = os.environ.get('OUTPUT_ROOT', 'results')
TIMING_LOG_PATH = os.path.join(OUTPUT_ROOT, 'timing_log.csv')


def _append_csv_safely(path, rows_df):
    """Append rows_df to a CSV at `path`, safe against concurrent writers
    across separate OS processes (not just threads).

    Every result CSV this script writes (pred_model_results.csv, timing_log.csv,
    the two per-dataset discovery-result CSVs, failed_instances.csv) is shared
    across every (dataset, prefix_length) pair, not per-pair. Once those pairs
    run concurrently (multiple prefix_lengths/datasets in flight at once), the
    old "check if file exists, then open in write-or-append mode" pattern is a
    race between processes. An advisory OS-level lock on a sidecar `.lock` file
    serializes just the (short) CSV write, not the actual computation.
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    lock_path = path + '.lock'
    with open(lock_path, 'w') as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            if os.path.isfile(path):
                rows_df.to_csv(path, mode='a', index=False, header=False)
            else:
                rows_df.to_csv(path, index=False)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def log_timing(run_tag, dataset_name, prefix_length, method, stage, seconds):
    """Append one wall-clock measurement to results/timing_log.csv.

    Kept separate from the per-instance time_cf/time_discovery/time_alignment
    columns already written to results_mix/*_results_impressed.csv — those
    measure sub-steps *inside* a single instance's explanation; this measures
    the stage-level wall time (shared black-box prep, one full discovery_method
    run, total script run) needed to compare pipeline-level changes across runs.
    """
    row = pd.DataFrame([{
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'run_tag': run_tag,
        'dataset': dataset_name,
        'prefix_length': prefix_length,
        'method': method,
        'stage': stage,
        'seconds': seconds,
    }])
    _append_csv_safely(TIMING_LOG_PATH, row)


def prepare_shared_artifacts(CONF, dataset_name):
    """Load the log, encode it, and train+evaluate the black-box predictive model.

    This is everything in the pipeline that is independent of `discovery_method`:
    it only depends on `dataset_name` and the prefix-length/model settings in CONF.
    It used to be recomputed once per discovery method (4x redundant work per
    dataset+prefix_length); now it runs once and its outputs are reused by
    `run_all_methods_for_prefix` for every discovery method.
    """
    random.seed(CONF['seed'])
    np.random.seed(CONF['seed'])
    dataset_confs = DatasetConfs(dataset_name=dataset_name, where_is_the_file=CONF['data'])

    logger.debug('LOAD DATA')
    log = get_log(filepath=CONF['data'], dataset_confs=dataset_confs)

    if 'sepsis' in dataset_name:
        for trace in log:
            for event in trace:
                if 'org:group' in event:
                    event['Resource'] = event['org:group']
                    del event['org:group']
    if 'bpic2012' in dataset_name:
        for trace in log:
            trace.attributes['AMOUNTREQ'] = trace.attributes['AMOUNT_REQ']
            del trace.attributes['AMOUNT_REQ']
            for event in trace:
                event['CompleteTimestamp'] = event['Complete Timestamp']
                del event['Complete Timestamp']
    if 'BPIC17' in dataset_name:
        for trace in log:
            for event in trace:
                if 'org:resource' in event:
                    event['Resource'] = event['org:resource']
                    del event['org:resource']
                    del event['@@index']
    if 'BPIC11' in dataset_name:
        for trace in log:
            for event in trace:
                if 'group' in event:
                    event['Resource'] = event['Producercode']
                    del event['Producercode']
    for trace in log:
        for event in trace:
            if 'event_nr' in event:
                event['eventnr'] = event['event_nr']
                event['opencases'] = event['open_cases']
                del event['event_nr']
                del event['open_cases']
    logger.debug('Update EVENT ATTRIBUTES')

    logger.debug('ENCODE DATA')
    encoder, full_df = get_encoded_df(log=log, CONF=CONF)

    logger.debug('TRAIN PREDICTIVE MODEL')
    train_size = CONF['train_val_test_split'][0]
    val_size = CONF['train_val_test_split'][1]
    test_size = CONF['train_val_test_split'][2]
    if train_size + val_size + test_size != 1.0:
        raise Exception('Train-val-test split does not sum up to 1')

    train_df, val_df, test_df = np.split(full_df,
                                         [int(train_size * len(full_df)), int((train_size + val_size) * len(full_df))])

    encoder.decode(full_df)
    cols = [*dataset_confs.static_cat_cols.values(), *dataset_confs.dynamic_cat_cols.values()]
    ohe_encode = list(itertools.chain.from_iterable(cols))
    cols_to_encode = list(set([col for feat in ohe_encode for col in full_df.columns if feat in col]))
    enc_ohe = ce.one_hot.OneHotEncoder(
        cols=cols_to_encode, use_cat_names=True)
    enc_ohe.fit(full_df)
    encoder.encode(full_df)

    log_conf = CONF.copy()
    log_conf['feature_selection'] = EncodingType.COMPLEX.value
    complex_encoder, full_df_timestamps = get_encoded_df(log=log, CONF=log_conf)
    train_df_alignment, val_df_alignment, test_df_alignment = np.split(full_df_timestamps,
                                                                       [int(train_size * len(full_df_timestamps)),
                                                                        int((train_size + val_size) * len(
                                                                            full_df_timestamps))])

    complex_encoder.decode(full_df_timestamps)
    complex_encoder.decode(test_df_alignment)

    predictive_model = PredictiveModel(CONF, CONF['predictive_model'], train_df, val_df)
    if CONF['hyperparameter_optimisation']:
        predictive_model.model, predictive_model.config = retrieve_best_model(
            predictive_model,
            CONF['predictive_model'],
            max_evaluations=CONF['hyperparameter_optimisation_epochs'],
            target=CONF['hyperparameter_optimisation_target'], seed=CONF['seed']
        )
    logger.debug('EVALUATE PREDICTIVE MODEL')
    if predictive_model.model_type == ClassificationMethods.LSTM.value:
        probabilities = predictive_model.model.predict(get_tensor(CONF, drop_columns(test_df)))
        predicted = np.argmax(probabilities, axis=1)
        scores = np.amax(probabilities, axis=1)
    elif predictive_model.model_type not in (ClassificationMethods.LSTM.value):
        predicted = predictive_model.model.predict(drop_columns(test_df))
        scores = predictive_model.model.predict_proba(drop_columns(test_df))[:, 1]

    actual = test_df['label']
    if predictive_model.model_type == ClassificationMethods.LSTM.value:
        actual = np.array(actual.to_list())

    initial_result = evaluate_classifier(actual, predicted, scores)
    file_path = os.path.join(OUTPUT_ROOT, 'pred_model_results.csv')
    # I want to save the results of the model given the prefix length, encoding, and dataset
    eval_df = pd.DataFrame([initial_result])

    # Add prefix_length and dataset as columns
    eval_df['prefix_length'] = CONF['prefix_length']
    eval_df['dataset'] = dataset_name

    # This runs exactly once per dataset+prefix_length now (previously once per
    # discovery_method, writing 4 identical duplicate rows). Locked because
    # multiple (dataset, prefix_length) pairs may run concurrently and all
    # write to this same file.
    _append_csv_safely(file_path, eval_df)

    return {
        'dataset_confs': dataset_confs,
        'encoder': encoder,
        'full_df': full_df,
        'train_df': train_df,
        'test_df': test_df,
        'enc_ohe': enc_ohe,
        'full_df_timestamps': full_df_timestamps,
        'test_df_alignment': test_df_alignment,
        'predictive_model': predictive_model,
        'predicted': predicted,
        'actual': actual,
    }


FAILED_INSTANCES_LOG_PATH = os.path.join(OUTPUT_ROOT, 'failed_instances.csv')


def _log_failed_instance(dataset_name, CONF, x, error):
    """Record a per-instance failure instead of letting it kill the whole run.

    IMPresseD's pattern-discovery code (nirdizati_light/pattern_discovery) has
    pre-existing data-dependent edge cases (e.g. a numeric event attribute that
    ends up as the string 'True'/'False' for a particular case, breaking a
    groupby().agg({...: 'mean'}) call) that are unrelated to this script and
    out of scope to chase down here. One bad instance shouldn't cost the rest
    of a multi-hour run, so we log it and move on; check this file afterwards
    to see what's missing from the results.
    """
    import traceback
    row = pd.DataFrame([{
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'dataset': dataset_name,
        'prefix_length': CONF.get('prefix_length'),
        'method': CONF.get('discovery_method'),
        'instance_index': x,
        'error': repr(error),
        'traceback': traceback.format_exc(),
    }])
    _append_csv_safely(FAILED_INSTANCES_LOG_PATH, row)
    print('INSTANCE FAILED: dataset=%s prefix_length=%s method=%s instance=%s error=%r' % (
        dataset_name, CONF.get('prefix_length'), CONF.get('discovery_method'), x, error))


def _generate_neighborhood(x, CONF, ctx):
    """Generate the counterfactual neighborhood for one inquiry case (via DiCE
    `explain`). This step is **encoding-independent**: it does not read
    `CONF['discovery_method']` (verified — `explain`/`dice_impressed` never
    reference discovery_method/data_dependency) and is deterministic given the
    seed. It is therefore computed ONCE per (case, prefix) and reused across every
    discovery method in the chain, instead of being regenerated identically per
    method as before.

    Returns a dict of the method-independent artifacts the per-method step needs.
    `synth_log`/`x_eval` are mutated downstream, so callers must `.copy()` them.
    """
    encoder = ctx['encoder']
    full_df = ctx['full_df']
    train_df = ctx['train_df']
    full_df_timestamps = ctx['full_df_timestamps']
    predictive_model = ctx['predictive_model']
    test_df_correct = ctx['test_df_correct']
    method = ctx['method']
    optimization = ctx['optimization']
    adapted = ctx['adapted']
    diversity = ctx['diversity']
    sparsity = ctx['sparsity']
    proximity = ctx['proximity']
    timestamp = ctx['timestamp']
    neighborhood_size = ctx['neighborhood_size']
    dynamic_cols = ctx['dynamic_cols']
    support = ctx['support']
    model_path = ctx['model_path']
    impressed_pipeline = ctx['impressed_pipeline']

    query_instance = test_df_correct.iloc[x, :].to_frame().T
    case_id = query_instance.iloc[0, 0]
    query_instance = query_instance.drop(columns=['trace_id'])
    output_path = OUTPUT_ROOT

    columns = drop_columns(train_df).columns
    features_to_vary = [column for column in columns if 'Timestamp' not in column]
    if len(features_to_vary) == 0:
        features_to_vary = [column for column in columns if 'time' not in column]

    timestamps = [col for col in full_df_timestamps.iloc[query_instance.index].columns if 'timestamp' in col]
    if len(timestamps) == 0:
        timestamps = [col for col in full_df_timestamps.iloc[query_instance.index].columns if
                      'Timestamp' in col]
    df = full_df_timestamps.loc[query_instance.index][timestamps].reset_index()
    timestamps_query = pd.DataFrame(np.repeat(df.values, neighborhood_size * 2, axis=0))
    timestamps_query.columns = df.columns
    timestamps_query.drop(columns=['index'], inplace=True)
    time_start = datetime.now()

    synth_log, x_eval, label_list = explain(CONF, predictive_model, encoder=encoder, cf_df=full_df.iloc[:, 1:],
                                            query_instance=query_instance,
                                            method=method, optimization=optimization,
                                            timestamp_col_name=timestamp,
                                            model_path=model_path, random_seed=CONF['seed'],
                                            neighborhood_size=neighborhood_size
                                            , sparsity_weight=sparsity,
                                            diversity_weight=diversity, proximity_weight=proximity,
                                            features_to_vary=features_to_vary,
                                            impressed_pipeline=impressed_pipeline,
                                            dynamic_cols=dynamic_cols, timestamps=timestamps_query,
                                            support=support, adapted=adapted)
    time_cf = (datetime.now() - time_start).total_seconds()

    return {
        'synth_log': synth_log,
        'x_eval': x_eval,
        'label_list': label_list,
        'time_cf': time_cf,
        'query_instance': query_instance,
        'case_id': case_id,
        'output_path': output_path,
    }


def _process_instance_chain(x, CONF, dataset_name, ctx, method_chain):
    """Run one instance through each method in `method_chain`, in order,
    within a single worker task. Methods in the same chain share a
    discovery_path/cache dir, so they must not run concurrently (see caller);
    different chains/instances get their own worker and run in parallel.

    The counterfactual neighborhood is generated ONCE here (encoding-independent)
    and reused across every method in the chain, so the dominant `explain()` cost
    is paid once per case instead of once per method.
    Returns a list of (method, output) pairs, output being whatever
    `_process_test_instance` returns (None on failure).
    """
    try:
        neighborhood = _generate_neighborhood(x, CONF, ctx)
    except Exception as error:
        # The neighborhood is a prerequisite for every method in the chain, so if
        # it fails, every method for this instance fails (logged once per method
        # to keep failed_instances.csv semantics identical to the old per-method flow).
        for method in method_chain:
            _log_failed_instance(dataset_name, {**CONF, 'discovery_method': method}, x, error)
        return [(method, None) for method in method_chain]
    return [(method, _process_test_instance(x, {**CONF, 'discovery_method': method}, dataset_name, ctx, neighborhood))
            for method in method_chain]


def _process_test_instance(x, CONF, dataset_name, ctx, neighborhood):
    """Resilient wrapper around `_process_test_instance_impl`: catches any
    exception, logs it via `_log_failed_instance`, and returns None so
    `run_all_methods_for_prefix` simply skips this instance instead of the whole
    (dataset, prefix_length, discovery_method) run dying.
    """
    try:
        return _process_test_instance_impl(x, CONF, dataset_name, ctx, neighborhood)
    except Exception as error:
        _log_failed_instance(dataset_name, CONF, x, error)
        return None


def _process_test_instance_impl(x, CONF, dataset_name, ctx, neighborhood):
    """Run DiCE explanation + IMPresseD discovery + glass-box surrogate training
    and evaluation for a single test instance.

    Returns (results_row, x_eval_row, output_path) instead of writing the shared
    per-dataset result CSVs directly, so `run_all_methods_for_prefix` can collect
    every instance's row and write each CSV exactly once after the parallel loop
    completes (writing from many worker processes into the same file at the same
    time is not safe). Per-instance artifacts with unique file names (decision
    tree SVGs, discovery pattern caches) are still written directly from here,
    since those paths don't collide across instances.
    """
    # ctx fields used only for neighborhood generation (full_df, train_df,
    # method, optimization, adapted, diversity, sparsity, proximity, support,
    # model_path, full_df_timestamps) are consumed in `_generate_neighborhood`;
    # only the fields below are needed for the discovery/encoding/surrogate step.
    dataset_confs = ctx['dataset_confs']
    encoder = ctx['encoder']
    test_df = ctx['test_df']
    enc_ohe = ctx['enc_ohe']
    test_df_alignment = ctx['test_df_alignment']
    predictive_model = ctx['predictive_model']
    actual = ctx['actual']
    timestamp = ctx['timestamp']
    neighborhood_size = ctx['neighborhood_size']
    dynamic_cols = ctx['dynamic_cols']
    impressed_pipeline = ctx['impressed_pipeline']

    # The counterfactual neighborhood is generated once per case in
    # `_generate_neighborhood` and passed in here, then reused across every
    # discovery method. Copy the mutable frames because the code below
    # drops/renames columns on synth_log and appends fields to x_eval.
    synth_log = neighborhood['synth_log'].copy()
    x_eval = neighborhood['x_eval'].copy()
    time_cf = neighborhood['time_cf']
    query_instance = neighborhood['query_instance']
    case_id = neighborhood['case_id']
    output_path = neighborhood['output_path']

    logger.debug('RUN IMPRESSED DISCOVERY AND DECISION TREE PIPELINE')
    local_fidelity = None
    global_fidelity = None
    if impressed_pipeline:
        discovery_type = 'auto'
        case_id_col = 'case:concept:name'
        activity = 'concept:name'
        outcome = 'case:label'
        outcome_type = 'binary'
        delta_time = -1
        max_gap = CONF['prefix_length'] // 3
        max_extension_step = 2
        testing_percentage = 0.2
        factual_outcome = query_instance['label'].values[0]
        likelihood = 'likelihood'
        encoding = True
        discovery_algorithm = 'impressed'
        extension_style = 'Pareto'
        model = 'DT'
        pattern_extension_strategy = 'activities'  # 'activities', 'attributes'
        aggregation_style = 'mix'  # 'all', 'none', 'pareto', 'mix
        frequency_type = 'relative'  # 'absolute', 'relative'
        distance_style = 'all'  # 'case' or 'all'
        time_start = datetime.now()
        trace_encoding = CONF['feature_selection']

        if CONF['discovery_method'] == 'independent':
            data_dependency = 'independent'
            only_event_attributes = False
        elif CONF['discovery_method'] == 'dependent':
            data_dependency = 'dependent'
            only_event_attributes = False
        elif CONF['discovery_method'] == 'dependent_True':
            data_dependency = 'dependent'
            only_event_attributes = True
        elif CONF['discovery_method'] == 'independent_complex_index':
            data_dependency = 'independent'
            only_event_attributes = False

        output_path = output_path + '_' + aggregation_style + '/'
        os.makedirs(output_path, exist_ok=True)
        # WHEN RUNNING CTEP (dependent) OR CALL (independent) data_dependency, the discovery path should have
        # an extra argument otherwise it is the same and will throw an error if launchin things in parallel
        # prefix_length MUST be part of the cache key: the discovery pickles
        # (dist_all.pickle, color_dict.pickle, EventLogGraph.pickle) are per-case
        # but their contents (case set, activity set, event graph) depend on the
        # prefix length. Omitting it made these caches shared across prefixes,
        # causing IndexError/KeyError/TypeError crashes and silent contamination.
        discovery_path = output_path + '%s_discovery_%s_%s_%s_%s_%s_complex' % (
            dataset_name, impressed_pipeline, CONF['seed'], case_id, data_dependency, CONF['prefix_length'])
        # Reseed right before discovery(): worker processes get reused across
        # tasks, so ambient random/np.random state otherwise depends on which
        # other tasks that worker happened to run first (not reproducible).
        random.seed(CONF['seed'])
        np.random.seed(CONF['seed'])
        train_X, test_X = discovery(discovery_algorithm, synth_log, discovery_path, discovery_type, case_id_col,
                                    activity, timestamp, outcome,
                                    outcome_type, delta_time,
                                    max_gap, max_extension_step, factual_outcome, likelihood, encoding,
                                    testing_percentage, extension_style, data_dependency,
                                    model, pattern_extension_strategy, aggregation_style, frequency_type,
                                    distance_style, trace_encoding, only_event_attributes)

        test_ids = test_X['Case_ID'].unique()
        if 'BPIC17' in dataset_name:
            synth_log['case:label'].replace({0: 'deviant', 1: 'regular'}, inplace=True)
        else:
            synth_log['case:label'].replace({0: 'false', 1: 'true'}, inplace=True)
        time_discovery = (datetime.now() - time_start).total_seconds()

        #### Update trace attributes
        synth_log = synth_log.drop(columns=['likelihood'])
        cols = [*dataset_confs.static_cat_cols.values(), *dataset_confs.static_num_cols.values()]
        to_remove = list(set(list(itertools.chain.from_iterable(cols))))
        to_remove_with_case_prefix = ['case:' + x for x in to_remove]
        synth_log = synth_log.rename(columns=dict(zip(to_remove, to_remove_with_case_prefix)))
        event_log_pred = pm4py.convert_to_event_log(synth_log)

        _, synth_df = get_encoded_df(log=event_log_pred, CONF=CONF, encoder=encoder)
        encoder.decode(synth_df)

        test = synth_df[synth_df['trace_id'].isin(test_ids)]
        encoder.encode(test)

        synth_df = enc_ohe.transform(synth_df)
        train_X = train_X.rename(columns={'Case_ID': 'trace_id', 'Outcome': 'label'})
        test_X = test_X.rename(columns={'Case_ID': 'trace_id', 'Outcome': 'label'})

        if discovery_type == 'interactive':
            train_X = train_X.rename(columns={'case:concept:name': 'trace_id', 'case:label': 'label'})
            test_X = test_X.rename(columns={'case:concept:name': 'trace_id', 'case:label': 'label'})
        try:
            train_X['label'] = train_X['label'].astype(int)
            test_X['label'] = test_X['label'].astype(int)
        except:
            print('Not possible to convert to int')

        if CONF['discovery_method'] == 'independent_complex_index':
            synth_df_subset = synth_df.drop(
                columns=[col for col in synth_df.columns if 'prefix' in col] + ['label'])
            update_train_X = pd.merge(synth_df_subset, train_X, on='trace_id', how='left')
            update_train_X = update_train_X.dropna()
            update_train_X['label'] = update_train_X['label'].map(int)
            update_test_X = pd.merge(synth_df_subset, test_X, on='trace_id', how='left')
            update_test_X = update_test_X.dropna()
            update_test_X['label'] = update_test_X['label'].map(int)
        elif CONF['discovery_method'] in ['dependent', 'independent']:
            update_train_X = train_X
            update_train_X = update_train_X.dropna()
            update_train_X['label'] = update_train_X['label'].map(int)
            update_test_X = test_X
            update_test_X = update_test_X.dropna()
            update_test_X['label'] = update_test_X['label'].map(int)
        elif CONF['discovery_method'] == 'dependent_True':
            to_remove += ['trace_id']
            # This takes all the one hot encoded trace attributes
            filtered_columns = [col for col in synth_df.columns if any(sub in col for sub in to_remove)]
            # Create a new DataFrame with the filtered columns
            synth_df_subset = synth_df[filtered_columns]
            update_train_X = pd.merge(synth_df_subset, train_X, on='trace_id', how='left')
            update_train_X = update_train_X.dropna()
            update_train_X['label'] = update_train_X['label'].map(int)
            update_test_X = pd.merge(synth_df_subset, test_X, on='trace_id', how='left')
            update_test_X = update_test_X.dropna()
            update_test_X['label'] = update_test_X['label'].map(int)

        #### Update trace attributes

        DT_CONF = CONF.copy()
        DT_CONF['predictive_model'] = ClassificationMethods.DT.value
        DT_CONF['hyperparameter_optimisation_target'] = HyperoptTarget.F1.value
        print('df columns', update_train_X.columns)
        glass_box = PredictiveModel(DT_CONF, DT_CONF['predictive_model'], update_train_X, update_test_X)
        if DT_CONF['hyperparameter_optimisation']:
            glass_box.model, glass_box.config = retrieve_best_model(
                glass_box,
                DT_CONF['predictive_model'],
                max_evaluations=DT_CONF['hyperparameter_optimisation_epochs'],
                target=DT_CONF['hyperparameter_optimisation_target'], seed=DT_CONF['seed']
            )

        if CONF['discovery_method'] == 'independent_complex_index':
            rfecv = RFECV(estimator=glass_box.model, step=0.1, cv=5,
                          scoring='accuracy')

            rfecv.fit(drop_columns(update_train_X), update_train_X['label'])
            X_train_selected = rfecv.transform(drop_columns(update_train_X))
            feature_names = [drop_columns(update_train_X).columns[i] for i in
                             range(drop_columns(update_train_X).shape[1]) if rfecv.support_[i]]
            final_tree = DecisionTreeClassifier(max_depth=len(feature_names) + 1,
                                                min_samples_split=0.2, random_state=CONF['seed'],
                                                ccp_alpha=0.05)
            final_tree.fit(X_train_selected, update_train_X['label'])
            glass_box.model = final_tree

            glass_box_result = evaluate_classifier(update_test_X['label'], glass_box.model.predict(
                np.array(update_test_X[feature_names])),
                                                   glass_box.model.predict_proba(
                                                       np.array(update_test_X[feature_names])))
        else:
            glass_box_result = evaluate_classifier(update_test_X['label'], glass_box.model.predict(
            np.array(drop_columns(update_test_X))),
            glass_box.model.predict_proba(np.array(drop_columns(update_test_X))))
        local_fidelity = glass_box_result['accuracy']
        print('Local fidelity', local_fidelity)

        logger.debug("EVALUATE GLOBAL GLASS-BOX MODEL")
        encoder.decode(test_df)
        test_df_dummy = enc_ohe.transform(test_df)
        stub_cols = ['prefix', timestamp] + dynamic_cols
        test_log_df = pd.wide_to_long(test_df_alignment, stubnames=dynamic_cols, i='trace_id',
                                      j='order', sep='_', suffix=r'\w+').reset_index()
        start_time = datetime.now()
        impressed_test_df = alignment_check(log_df=test_log_df, case_id='trace_id', timestamp=timestamp, activity='prefix',
                                            outcome='label', pattern_folder=discovery_path, delta_time=delta_time)
        time_alignment = (datetime.now() - start_time).total_seconds()
        impressed_test_df.drop(columns=[timestamp, 'prefix'], inplace=True)
        if CONF['discovery_method'] == 'independent_complex_index':
            test_df_dummy_subset = test_df_dummy.drop(
                columns=[col for col in test_df_dummy.columns if 'prefix' in col] + ['label'])
            update_impressed_test_df = pd.merge(impressed_test_df, test_df_dummy_subset,
                                            on='trace_id', how='left')
        elif CONF['discovery_method'] in ['dependent', 'independent']:
            update_impressed_test_df = impressed_test_df
        elif CONF['discovery_method'] == 'dependent_True':
            to_remove += ['trace_id']
            # This takes all the one hot encoded trace attributes
            filtered_columns = [col for col in test_df_dummy.columns if any(sub in col for sub in to_remove)]
            # Create a new DataFrame with the filtered columns
            test_df_dummy_subset = test_df_dummy[filtered_columns]
            update_impressed_test_df = pd.merge(impressed_test_df, test_df_dummy_subset,
                                            on='trace_id', how='left')

        update_impressed_test_df.dropna(inplace=True)
        print('update_impressed_test_df', update_impressed_test_df.columns)

        # Fix for KeyError: Ensure all columns from the training set are present in the test set
        cols_needed = drop_columns(update_train_X).columns
        missing_cols = [c for c in cols_needed if c not in update_impressed_test_df.columns]
        for c in missing_cols:
            update_impressed_test_df[c] = 0

        update_impressed_test_df = update_impressed_test_df[cols_needed]

        if CONF['discovery_method'] == 'independent_complex_index':
            update_impressed_test_df = update_impressed_test_df[feature_names]
        global_preds = glass_box.model.predict(update_impressed_test_df)
        global_probs = glass_box.model.predict_proba(update_impressed_test_df)
        encoder.encode(test_df)
        predicted = predictive_model.model.predict(drop_columns(test_df))
        pred_evaluate_glassbox = evaluate_classifier(predicted, global_preds.astype(int), global_probs)
        real_evaluate_glassbox = evaluate_classifier(actual, global_preds.astype(int), global_probs)
        global_fidelity = pred_evaluate_glassbox['accuracy'] if pred_evaluate_glassbox['accuracy'] > real_evaluate_glassbox['accuracy'] else real_evaluate_glassbox['accuracy']

        if CONF['discovery_method'] == 'independent_complex_index':
            viz = dtreeviz.model(glass_box.model,
                                 update_train_X[feature_names],
                                 update_train_X['label'],
                                 feature_names=feature_names,
                                 class_names=['false', 'true'],
                                 )
        else:
            viz = dtreeviz.model(glass_box.model,
                                 drop_columns(update_train_X),
                                 update_train_X['label'],
                                 feature_names=drop_columns(update_train_X).columns,
                                 class_names=['false', 'true'],

                                 )
        v = viz.view(orientation="LR", scale=2, label_fontsize=5.5)
        svg_dir = output_path + 'decision_trees' + '/'
        os.makedirs(svg_dir, exist_ok=True)
        v.save(
            svg_dir + '%s_impressed_encoding_%s_%s_%s' % (
                dataset_name, case_id, CONF['prefix_length'], data_dependency + '_complex_index') + '.svg')

        #shutil.rmtree(discovery_path)

    logger.info('RESULT')
    logger.info('Done, cheers!')
    results = {}
    results['dataset'] = dataset_name
    results['case_id'] = case_id
    results['prefix_length'] = CONF['prefix_length']
    results['impressed_pipeline'] = impressed_pipeline
    # Add the other parameters
    results['local_fidelity'] = local_fidelity
    results['global_fidelity'] = global_fidelity
    results['time_discovery'] = time_discovery
    results['time_cf'] = time_cf
    results['time_alignment'] = time_alignment
    results['neighborhood_size'] = neighborhood_size
    results['encoding'] = CONF['feature_selection']
    x_eval['impressed_pipeline'] = impressed_pipeline
    x_eval['extension_step'] = max_extension_step
    x_eval['seed'] = CONF['seed']
    results['pattern_extension_strategy'] = pattern_extension_strategy
    results['aggregation_style'] = aggregation_style
    results['frequency_type'] = frequency_type
    results['distance_style'] = distance_style
    if CONF['discovery_method'] == 'independent':
        results['data_dependency'] = 'CFP'
    elif CONF['discovery_method'] == 'dependent':
        results['data_dependency'] = 'FCP'
    elif CONF['discovery_method'] == 'dependent_True':
        results['data_dependency'] = 'DCP'
    elif CONF['discovery_method'] == 'independent_complex_index':
        results['data_dependency'] = 'CALL'
    try:
        results['number_of_patterns'] = impressed_test_df.shape[1]
        results['extension_style'] = extension_style
    except:
        results['number_of_patterns'] = 0
        results['extension_style'] = extension_style
        # results['pareto_only'] = False
    results['extension_step'] = max_extension_step
    results['seed'] = CONF['seed']

    try:
        x_eval['number_of_patterns'] = Impressed_X.shape[1]
        x_eval['extension_style'] = extension_style
    except:
        x_eval['number_of_patterns'] = 0
        x_eval['extension_style'] = extension_style
    x_eval['local_fidelity'] = local_fidelity
    x_eval['global_fidelity'] = global_fidelity
    print(dataset_name, 'impressed_pipeline', impressed_pipeline,
          'LOCAL FIDELITY', local_fidelity, 'GLOBAL FIDELITY', global_fidelity, 'time_discovery',
          time_discovery, 'time_cf', time_cf,
          'time_alignment', time_alignment, 'neighborhood_size', neighborhood_size, 'number_of_patterns')

    return results, x_eval, output_path


def run_all_methods_for_prefix(CONF, dataset_name, shared, methods, n_jobs=None):
    """Run the DiCE explanation + IMPresseD discovery + surrogate evaluation for
    every (up to 30) correctly-classified test instance, for every discovery
    method in `methods`, as a single flat pool of (method, instance) tasks.

    Previously this ran once per method, each call parallelizing its own 30
    instances and then *waiting for all of them* before the next method could
    start — 4 sequential barriers, with idle workers whenever one instance in
    a batch ran long. Since every method reads the same shared, read-only
    artifacts and (per the original code) all 4 methods' results land in the
    *same* two output CSVs anyway (distinguished by a `data_dependency` column,
    not separate files), there's no reason to keep them in separate batches:
    flattening into one pool of up to `len(methods) * 30` tasks keeps workers
    continuously fed and removes the artificial serialization between methods.

    Using a process-based backend (loky) matters for correctness here, not
    just speed: several steps mutate shared DataFrames in place (e.g.
    `encoder.decode(test_df)` / `encoder.encode(test_df)`), which would race
    under threads but is safe under separate processes, since each process
    gets its own pickled copy of `shared`.
    """
    dataset_confs = shared['dataset_confs']
    test_df = shared['test_df']
    predicted = shared['predicted']

    model_path = os.path.join(OUTPUT_ROOT, 'process_models')
    logger.debug('COMPUTE EXPLANATION')
    if CONF['explanator'] != ExplainerType.DICE_IMPRESSED.value:
        return

    impressed_pipeline = CONF['impressed_pipeline']
    if dataset_name == 'sepsis_cases_4':
        test_df_correct = test_df[(test_df['label'] == predicted) & (test_df['label'] == 1)]
    else:
        test_df_correct = test_df[(test_df['label'] == predicted) & (test_df['label'] == 0)]
    method = 'oneshot'
    optimization = 'genetic_conformance'
    if optimization == 'genetic_conformance':
        adapted = False
    else:
        adapted = None
    diversity = 1.0
    sparsity = 0.5
    proximity = 1.0
    timestamp = [*dataset_confs.timestamp_col.values()][0]
    neighborhood_size = CONF.get('neighborhood_size', 100)
    if CONF['feature_selection'] == EncodingType.COMPLEX.value:
        dynamic_cols = list(itertools.chain(
            dataset_confs.activity_col.values(),
            itertools.chain.from_iterable(dataset_confs.dynamic_cat_cols.values()),
            itertools.chain.from_iterable(dataset_confs.dynamic_num_cols.values()),
            [timestamp]
        ))
    else:
        dynamic_cols = [*dataset_confs.activity_col.values()] + [timestamp]

    if dataset_name == 'Production':
        support = 0.5
    elif 'BPIC11' in dataset_name:
        support = 0.5
    else:
        support = 0.9

    ctx = {
        'dataset_confs': dataset_confs,
        'encoder': shared['encoder'],
        'full_df': shared['full_df'],
        'train_df': shared['train_df'],
        'test_df': test_df,
        'enc_ohe': shared['enc_ohe'],
        'full_df_timestamps': shared['full_df_timestamps'],
        'test_df_alignment': shared['test_df_alignment'],
        'predictive_model': shared['predictive_model'],
        'actual': shared['actual'],
        'test_df_correct': test_df_correct,
        'method': method,
        'optimization': optimization,
        'adapted': adapted,
        'diversity': diversity,
        'sparsity': sparsity,
        'proximity': proximity,
        'timestamp': timestamp,
        'neighborhood_size': neighborhood_size,
        'dynamic_cols': dynamic_cols,
        'support': support,
        'model_path': model_path,
        'impressed_pipeline': impressed_pipeline,
    }

    max_test_instances = CONF.get('max_test_instances', 30)
    n_instances = len(test_df_correct.iloc[:max_test_instances, :])

    # Methods sharing a data_dependency share a discovery_path/cache dir
    # (impressed_wrapper.py's EventLogGraph.pickle/color_dict.pickle) and will
    # race if run concurrently for the same instance. Chain them; different
    # chains/instances use different paths and stay safely parallel.
    method_families = [
        [m for m in methods if m in ('independent', 'independent_complex_index')],
        [m for m in methods if m in ('dependent', 'dependent_True')],
    ]
    method_families = [family for family in method_families if family]

    tasks = [
        (family, x)
        for family in method_families
        for x in range(n_instances)
    ]
    n_jobs = n_jobs if n_jobs is not None else CONF.get('n_jobs', 1)
    n_jobs = max(1, min(n_jobs, len(tasks))) if tasks else 1

    outputs = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(_process_instance_chain)(x, CONF, dataset_name, ctx, family) for family, x in tasks
    )

    results_rows = []
    x_eval_rows = []
    output_path = 'results_mix/'
    failed_by_method = {}
    for chain_result in outputs:
        for method, out in chain_result:
            if out is None:
                failed_by_method[method] = failed_by_method.get(method, 0) + 1
                continue
            results_row, x_eval_row, output_path = out
            results_rows.append(results_row)
            x_eval_rows.append(x_eval_row)

    for method, n_failed in failed_by_method.items():
        print('%s prefix_length=%s method=%s: %d/%d instances failed (see %s)' % (
            dataset_name, CONF['prefix_length'], method, n_failed, n_instances,
            FAILED_INSTANCES_LOG_PATH))

    if not results_rows:
        return

    results_file = output_path + '%s_results_impressed.csv' % dataset_name
    _append_csv_safely(results_file, pd.DataFrame(results_rows))

    eval_file = output_path + 'cf_eval_%s_impressed_%s.csv' % (dataset_name, impressed_pipeline)
    _append_csv_safely(eval_file, pd.DataFrame(x_eval_rows))


def run_one_dataset_prefix(dataset, prefix_length, methods, run_tag, smoke_test, inner_n_jobs, xgb_n_jobs):
    """Run the full pipeline (black-box prep + every discovery method) for one
    (dataset, prefix_length) pair. This is the unit dispatched to the outer
    parallel pool in `__main__` below, since different (dataset, prefix_length)
    pairs are fully independent of each other — separate data, separate
    black-box model, no shared mutable state (only the small CSV outputs are
    shared, and those go through `_append_csv_safely`).
    """
    if 'bpic2012' in dataset:
        seed = 48
    elif 'sepsis' in dataset:
        seed = 56
    else:
        seed = 48
    print(os.path.join('datasets', dataset, 'full.xes'))
    base_conf = {
        'data': os.path.join('datasets', dataset, 'full.xes'),
        'train_val_test_split': [0.7, 0.10, 0.20],
        'output': os.path.join('..', 'output_data'),
        'prefix_length_strategy': PrefixLengthStrategy.FIXED.value,
        'prefix_length': prefix_length,
        'padding': True,  # TODO, why use of padding?
        'feature_selection': EncodingType.COMPLEX.value,
        'task_generation_type': TaskGenerationType.ONLY_THIS.value,
        'attribute_encoding': EncodingTypeAttribute.LABEL.value,  # LABEL, ONEHOT
        'labeling_type': LabelTypes.ATTRIBUTE_STRING.value,
        'predictive_model': ClassificationMethods.XGBOOST.value,  # RANDOM_FOREST, LSTM, PERCEPTRON
        'explanator': ExplainerType.DICE_IMPRESSED.value,  # SHAP, LRP, ICE, DICE
        'threshold': 13,
        'top_k': 10,
        'hyperparameter_optimisation': True,  # TODO, this parameter is not used
        'hyperparameter_optimisation_target': HyperoptTarget.AUC.value,
        'hyperparameter_optimisation_epochs': 3 if smoke_test else 20,
        'time_encoding': TimeEncodingType.NONE.value,
        'target_event': None,
        'seed': seed,
        'impressed_pipeline': True,
        'n_jobs': inner_n_jobs,
        'xgb_n_jobs': xgb_n_jobs,
        'neighborhood_size': 10 if smoke_test else 100,
        'max_test_instances': 1 if smoke_test else int(os.environ.get('MAX_TEST_INSTANCES', 30)),
    }

    # Loading the log, encoding it, and hyperopt-training the black-box
    # predictive model is identical across every discovery_method for a given
    # dataset+prefix_length, so it runs once here instead of once per method.
    stage_start = datetime.now()
    shared = prepare_shared_artifacts(CONF=base_conf, dataset_name=dataset)
    log_timing(run_tag, dataset, prefix_length, method=None, stage='prepare_shared_artifacts',
               seconds=(datetime.now() - stage_start).total_seconds())

    stage_start = datetime.now()
    run_all_methods_for_prefix(CONF=base_conf, dataset_name=dataset, shared=shared, methods=methods,
                               n_jobs=inner_n_jobs)
    log_timing(run_tag, dataset, prefix_length, method='ALL', stage='run_all_methods_for_prefix',
               seconds=(datetime.now() - stage_start).total_seconds())


if __name__ == '__main__':
    dataset_list = {
       #  'BPIC11_f1':[10,15,20,25],
       # 'BPIC11_f2':[10,15,20,25],
       #  'BPIC11_f3':[10,15,20,25],
       # 'BPIC11_f4':[10,15,20,25],
        'bpic2012_O_ACCEPTED-COMPLETE': [15, 20, 25, 30],
       #  'bpic2012_O_CANCELLED-COMPLETE':[20,25,30,35],
       #   'bpic2012_O_DECLINED-COMPLETE':[20,25,30,35],
       #  'sepsis_cases_1': [7, 9, 13, 16],
        'sepsis_cases_2': [7, 9, 13, 16],
       #  'sepsis_cases_4':[7,9,13,16],
       # 'BPIC17_O_ACCEPTED':[15,20,25,30],
       #   'BPIC17_O_CANCELLED':[15,20,25,30],
       #  'BPIC17_O_REFUSED':[15,20,25,30],
       #  "Production": [7, 11, 15, 19]

    }
    pipelines = [True]
    # methods = ['independent', 'independent_complex_index', 'dependent', 'dependent_True']
    methods = ['dependent', 'dependent_True']
    
    # Flatten to a list of independent (dataset, prefix_length) units of work —
    # each is a full, self-contained prepare + discovery pipeline that shares
    # no mutable state with any other pair, so they can run concurrently.
    pairs = [(dataset, prefix_length)
            for dataset, prefix_lengths in dataset_list.items()
            for prefix_length in prefix_lengths]

    # Three concurrency knobs, all env-overridable, sized so no level tries to
    # grab every core at once:
    # - OUTER_N_JOBS: how many (dataset, prefix_length) pairs run at the same time.
    # - INNER_N_JOBS: within one pair, how many (method, instance) tasks run at
    #   the same time (each is a full DiCE + IMPresseD run).
    # - XGB_N_JOBS: threads used by a single XGBoost fit during that pair's
    #   black-box hyperopt search (defaults to unset/-1 = all cores, which is
    #   fine with OUTER_N_JOBS=1 but would cause severe contention once several
    #   pairs run their hyperopt search concurrently).
    # This is a shared, multi-tenant server — leave a couple of cores off the
    # budget entirely so this script never claims 100% of the machine and
    # starves other sessions/users. Override with RESERVED_CORES if needed.
    reserved_cores = int(os.environ.get('RESERVED_CORES', 2))
    cpu_total = max(1, (os.cpu_count() or 1) - reserved_cores)
    # One pair at a time, each with all budgeted cores: avoids the tail imbalance of
    # fixed per-pair pools that aren't redistributed when a pair finishes early.
    OUTER_N_JOBS = int(os.environ.get('OUTER_N_JOBS', 1))
    # Inner pool sized so OUTER*INNER ~= cpu_total keeps every budgeted core busy.
    INNER_N_JOBS = int(os.environ.get('INNER_N_JOBS', max(1, cpu_total // max(1, OUTER_N_JOBS))))
    # Fixed default so XGBoost fits use the same thread count across runs (v1/v2/v3 used 8).
    XGB_N_JOBS = int(os.environ.get('XGB_N_JOBS', min(8, cpu_total)))
    print('Concurrency: %d pair(s) at a time, %d worker(s) per pair, %d thread(s) per XGBoost fit '
          '(%d pair(s) total, %d cores budgeted of %d logical cores, %d reserved)' % (
              OUTER_N_JOBS, INNER_N_JOBS, XGB_N_JOBS, len(pairs), cpu_total, os.cpu_count() or 1,
              reserved_cores))

    # SMOKE_TEST=1 runs the exact same dataset/prefix_length/discovery_method
    # matrix below, but with tiny hyperopt/neighborhood/instance-count knobs, so
    # every code path (all 4 discovery methods x all prefix lengths) gets
    # exercised end-to-end in minutes instead of hours. Use it to catch bugs
    # (like the is-vs-== one) before committing to a full run. Combine with
    # OUTPUT_ROOT=results_smoke_test so it never touches the real results.
    smoke_test = os.environ.get('SMOKE_TEST', '0') == '1'
    if smoke_test:
        print('SMOKE_TEST=1: using hyperparameter_optimisation_epochs=3, '
              'neighborhood_size=10, max_test_instances=1. Results are NOT '
              'representative of real accuracy/fidelity, only a plumbing check.')

    # Tag every timing row with this run so future runs (after further changes)
    # can be grouped/compared. Override with e.g. `RUN_LABEL=baseline python
    # impressed_pipeline_complex.py` to give a run a memorable name.
    default_run_tag = 'smoke_test' if smoke_test else datetime.now().strftime('%Y%m%d_%H%M%S')
    run_tag = os.environ.get('RUN_LABEL', default_run_tag)
    script_start = datetime.now()

    Parallel(n_jobs=OUTER_N_JOBS, backend='loky')(
        delayed(run_one_dataset_prefix)(dataset, prefix_length, methods, run_tag, smoke_test,
                                        INNER_N_JOBS, XGB_N_JOBS)
        for dataset, prefix_length in pairs
    )

    log_timing(run_tag, dataset_name='ALL', prefix_length='ALL', method='ALL', stage='total_script_runtime',
               seconds=(datetime.now() - script_start).total_seconds())
