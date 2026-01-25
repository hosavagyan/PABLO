import itertools
import logging
import os
import random
import warnings
from datetime import datetime

import category_encoders as ce
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pm4py
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression

from dataset_confs import DatasetConfs
from nirdizati_light.encoding.common import get_encoded_df, EncodingType
from nirdizati_light.encoding.constants import TaskGenerationType, PrefixLengthStrategy, EncodingTypeAttribute
from nirdizati_light.encoding.time_encoding import TimeEncodingType
from nirdizati_light.evaluation.common import evaluate_classifier
from nirdizati_light.explanation.common import ExplainerType, explain
from nirdizati_light.hyperparameter_optimisation.common import retrieve_best_model, HyperoptTarget
from nirdizati_light.labeling.common import LabelTypes
from nirdizati_light.log.common import get_log
from nirdizati_light.pattern_discovery.common import discovery
from nirdizati_light.pattern_discovery.utils.Alignment_Check import alignment_check
from nirdizati_light.predictive_model.common import ClassificationMethods, get_tensor
from nirdizati_light.predictive_model.predictive_model import PredictiveModel, drop_columns

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


def explain_logreg_case(glass_box, train_df, factual_trace_id, output_dir, prefix_length, discovery_method,
                        feature_names=None, top_k=10):
    """
    Build a local explanation for one case using the Logistic Regression surrogate.

    - glass_box: PredictiveModel instance with model = fitted LogisticRegression
    - train_df:  DataFrame containing the case to explain (must have 'trace_id' and feature columns)
    - factual_trace_id: the case_id we are explaining
    - discovery_method: The method/encoding used, to be included in filename
    """
    # Features (use the features the model was trained on)
    if feature_names is not None:
        feature_cols = feature_names
    else:
        # Ensure we only use model features, not identifiers/targets
        feature_cols = [c for c in train_df.columns if c not in ("trace_id", "label")]

    # Row for the factual case
    # We look for the trace_id in the provided dataframe
    if 'trace_id' not in train_df.columns:
        print(f"Error: 'trace_id' column not found in the provided dataframe for explanation.")
        return

    case_rows = train_df.loc[train_df['trace_id'] == factual_trace_id, feature_cols]
    if case_rows.empty:
        print(f"Warning: Case {factual_trace_id} not found in the provided dataframe.")
        return  # nothing to explain

    case_vec = case_rows.iloc[0].values

    # Handle Pipeline (StandardScaler + LR) - DISABLED/REVERTED
    model = glass_box.model
    # Standard logic for raw model
    if not hasattr(glass_box.model, "coef_") or glass_box.model.coef_.shape[0] != 1:
        return  # guardrail
    coefs = glass_box.model.coef_[0]
    contributions = coefs * case_vec

    intercept = float(model.intercept_[0]) if hasattr(model, "intercept_") else 0.0

    expl_df = pd.DataFrame({
        "pattern": feature_cols,
        "coef": coefs,
        "value": case_vec,
        "contribution": contributions,
    })

    expl_df = pd.concat([
        pd.DataFrame([{"pattern": "__intercept__", "coef": np.nan, "value": np.nan, "contribution": intercept}]),
        expl_df
    ], ignore_index=True)

    expl_df["abs_contribution"] = expl_df["contribution"].abs()
    expl_df = expl_df.sort_values("abs_contribution", ascending=False).head(top_k)

    os.makedirs(output_dir, exist_ok=True)
    base_name = f"logreg_explanation_{factual_trace_id}_prefix_{prefix_length}_{discovery_method}"

    # Save as CSV
    csv_path = os.path.join(output_dir, base_name + ".csv")
    expl_df.to_csv(csv_path, index=False)
    print(f"Saved Logistic Regression explanation to INNER: {csv_path} ")
    # Optional bar plot
    plt.figure(figsize=(8, 4))
    plt.barh(expl_df["pattern"], expl_df["contribution"])
    plt.gca().invert_yaxis()
    plt.xlabel("Contribution to logit")
    plt.tight_layout()
    png_path = os.path.join(output_dir, base_name + ".png")
    plt.savefig(png_path)
    plt.close()


def dict_mean(dict_list):
    mean_dict = {}
    for key in dict_list[0].keys():
        mean_dict[key] = sum(d[key] for d in dict_list) / len(dict_list)
    return mean_dict


def clean_log(log, dataset_name):
    """
    Applies dataset-specific preprocessing to the event log.
    Handles renaming/removing attributes or events based on known dataset schemas.
    """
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
    return log


def run_simple_pipeline(CONF=None, dataset_name=None):
    """
    Main execution pipeline for running model training, pattern discovery, and explanation generation.
    
    Steps:
    1. Load and clean event log.
    2. Enhance event log with complex features (prefix, time, etc.).
    3. Train a predictive model (black box) on the enhanced data.
    4. Run IMPRESSED discovery to find relevant patterns.
    5. Train a surrogate model (Logistic Regression) to explain the black box locally.
    """
    random.seed(CONF['seed'])
    np.random.seed(CONF['seed'])
    dataset_confs = DatasetConfs(dataset_name=dataset_name, where_is_the_file=CONF['data'])

    # --- 1. Load & Encode Data ---
    logger.debug('LOAD DATA')
    log = get_log(filepath=CONF['data'], dataset_confs=dataset_confs)
    log = clean_log(log, dataset_name)
    logger.debug('Update EVENT ATTRIBUTES')
    logger.debug('Update EVENT ATTRIBUTES')

    logger.debug('ENCODE DATA')
    encoder, full_df = get_encoded_df(log=log, CONF=CONF)

    # --- 2. Train Predictive Model (Black-Box) ---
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
    if predictive_model.model_type is ClassificationMethods.LSTM.value:
        probabilities = predictive_model.model.predict(get_tensor(CONF, drop_columns(test_df)))
        predicted = np.argmax(probabilities, axis=1)
        scores = np.amax(probabilities, axis=1)
    elif predictive_model.model_type not in (ClassificationMethods.LSTM.value):
        predicted = predictive_model.model.predict(drop_columns(test_df))
        scores = predictive_model.model.predict_proba(drop_columns(test_df))[:, 1]

    actual = test_df['label']
    if predictive_model.model_type is ClassificationMethods.LSTM.value:
        actual = np.array(actual.to_list())

    initial_result = evaluate_classifier(actual, predicted, scores)
    file_path = 'results/pred_model_results.csv'
    # I want to save the results of the model given the prefix length, encoding, and dataset
    eval_df = pd.DataFrame([initial_result])

    # Add prefix_length and dataset as columns
    eval_df['prefix_length'] = prefix_length
    eval_df['dataset'] = dataset

    # Check if the file already exists to decide if we need to write the header
    if os.path.exists(file_path):
        eval_df.to_csv(file_path, mode='a', header=False, index=False)  # Append without header
    else:
        eval_df.to_csv(file_path, mode='w', header=True, index=False)
        # csv file save of initial results


    model_path = 'results/process_models'
    logger.debug('COMPUTE EXPLANATION')
    
    # --- 3. Explanation Loop (DICE + IMPRESSED) ---
    if CONF['explanator'] is ExplainerType.DICE_IMPRESSED.value:
        impressed_pipeline = CONF['impressed_pipeline']
        # Select correct cases to explain (True Positives vs True Negatives depending on dataset)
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
        neighborhood_size = 100
        hit_rate = None
        if CONF['feature_selection'] == EncodingType.COMPLEX.value:
            dynamic_cols = list(itertools.chain(
                dataset_confs.activity_col.values(),
                itertools.chain.from_iterable(dataset_confs.dynamic_cat_cols.values()),
                itertools.chain.from_iterable(dataset_confs.dynamic_num_cols.values()),
                [timestamp]
            ))
        else:
            dynamic_cols = [*dataset_confs.activity_col.values()] + [timestamp]

        for x in range(len(test_df_correct.iloc[:3, :])):
            query_instance = test_df_correct.iloc[x, :].to_frame().T
            case_id = query_instance.iloc[0, 0]
            query_instance = query_instance.drop(columns=['trace_id'])
            output_path = 'results'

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
            if dataset_name == 'Production':
                support = 0.5
            elif 'BPIC11' in dataset_name:
                support = 0.5
            else:
                support = 0.9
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

            logger.debug('RUN IMPRESSED DISCOVERY AND DECISION TREE PIPELINE')
            if impressed_pipeline:
                # Configuration for Pattern Discovery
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
                if not os.path.exists(output_path):
                    os.makedirs(output_path)
                # WHEN RUNNING CTEP (dependent) OR CALL (independent) data_dependency, the discovery path should have
                # an extra argument otherwise it is the same and will throw an error if launchin things in parallel
                discovery_path = output_path + '%s_discovery_%s_%s_%s_%s_complex' % (
                    dataset, impressed_pipeline, CONF['seed'], case_id, data_dependency)
                train_X, test_X = discovery(discovery_algorithm, synth_log, discovery_path, discovery_type, case_id_col,
                                            activity, timestamp, outcome,
                                            outcome_type, delta_time,
                                            max_gap, max_extension_step, factual_outcome, likelihood, encoding,
                                            testing_percentage, extension_style, data_dependency,
                                            model, pattern_extension_strategy, aggregation_style, frequency_type,
                                            distance_style, trace_encoding, only_event_attributes)

                test_ids = test_X['Case_ID'].unique()
                if 'BPIC17' in dataset:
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

                VIZ_CONF = CONF.copy()
                # --- 4. Surrogate Training (Logistic Regression) ---
                # Configuring the white-box surrogate model.
                # Note: We use LogisticRegression by default here (overriding original VIZ_CONF).
                VIZ_CONF['predictive_model'] = ClassificationMethods.LR.value
                VIZ_CONF['hyperparameter_optimisation_target'] = HyperoptTarget.F1.value
                print('df columns', update_train_X.columns)
                
                # Training on unscaled data to preserve local fidelity logic
                glass_box = PredictiveModel(VIZ_CONF, VIZ_CONF['predictive_model'], update_train_X, update_test_X)
                if VIZ_CONF['hyperparameter_optimisation']:
                    glass_box.model, glass_box.config = retrieve_best_model(
                        glass_box,
                        VIZ_CONF['predictive_model'],
                        max_evaluations=VIZ_CONF['hyperparameter_optimisation_epochs'],
                        target=VIZ_CONF['hyperparameter_optimisation_target'], seed=VIZ_CONF['seed']
                    )

                if CONF['discovery_method'] == 'independent_complex_index':
                    rfecv = RFECV(estimator=glass_box.model, step=0.1, cv=5,
                                  scoring='accuracy')

                    rfecv.fit(drop_columns(update_train_X), update_train_X['label'])
                    X_train_selected = rfecv.transform(drop_columns(update_train_X))

                    X_test_selected = rfecv.transform(drop_columns(update_test_X))

                    feature_names = [drop_columns(update_train_X).columns[i] for i in
                                     range(drop_columns(update_train_X).shape[1]) if rfecv.support_[i]]

                    final_model = LogisticRegression(random_state=CONF['seed'])
                    final_model.fit(X_train_selected, update_train_X['label'])
                    glass_box.model = final_model

                    glass_box_result = evaluate_classifier(
                        update_test_X['label'],
                        glass_box.model.predict(X_test_selected),
                        glass_box.model.predict_proba(X_test_selected))
                else:
                    glass_box_result = evaluate_classifier(
                        update_test_X['label'],
                        glass_box.model.predict(np.array(drop_columns(update_test_X))),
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
                impressed_test_df = alignment_check(log_df=test_log_df, case_id='trace_id', timestamp=timestamp,
                                                    activity='prefix',
                                                    outcome='label', pattern_folder=discovery_path,
                                                    delta_time=delta_time)
                time_alignment = (datetime.now() - start_time).total_seconds()
                impressed_test_df.drop(columns=[timestamp, 'prefix'], inplace=True)
                if CONF["discovery_method"] == 'independent_complex_index':
                    test_df_dummy_subset = test_df_dummy.drop(
                        columns=[col for col in test_df_dummy.columns if 'prefix' in col] + ['label'])
                    update_impressed_test_df = pd.merge(impressed_test_df, test_df_dummy_subset,
                                                        on='trace_id', how='left')
                elif CONF["discovery_method"] in ['dependent', 'independent']:
                    update_impressed_test_df = impressed_test_df
                elif CONF["discovery_method"] == 'dependent_True':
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

                # Save dataframe with trace_id for explanation before dropping/filtering columns
                explanation_source_df = update_impressed_test_df.copy()

                update_impressed_test_df = update_impressed_test_df[cols_needed]

                if CONF["discovery_method"] == 'independent_complex_index':
                    update_impressed_test_df = update_impressed_test_df[feature_names]
                global_preds = glass_box.model.predict(update_impressed_test_df)
                global_probs = glass_box.model.predict_proba(update_impressed_test_df)
                encoder.encode(test_df)
                predicted = predictive_model.model.predict(drop_columns(test_df))
                pred_evaluate_glassbox = evaluate_classifier(predicted, global_preds.astype(int), global_probs)
                real_evaluate_glassbox = evaluate_classifier(actual, global_preds.astype(int), global_probs)
                global_fidelity = pred_evaluate_glassbox['accuracy'] if pred_evaluate_glassbox['accuracy'] > \
                                                                        real_evaluate_glassbox['accuracy'] else \
                real_evaluate_glassbox['accuracy']

                if CONF["discovery_method"] != 'independent_complex_index':
                    feature_names = drop_columns(update_train_X).columns

                explain_logreg_case(glass_box, explanation_source_df, case_id, output_path + 'explanations/',
                                    CONF['prefix_length'], CONF['discovery_method'], feature_names=feature_names)

            logger.info('RESULT')
            logger.info('INITIAL', initial_result)
            logger.info('Done, cheers!')
            results = {}
            results['dataset'] = dataset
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
            results['surrogate_model'] = VIZ_CONF['predictive_model']
            res_df = pd.DataFrame(results, index=[0])

            if not os.path.isfile(output_path + '%s_results_impressed.csv' % (dataset)):
                res_df.to_csv(output_path + '%s_results_impressed.csv' % (dataset), index=False)
            else:
                res_df.to_csv(output_path + '%s_results_impressed.csv' % (dataset), mode='a', index=False, header=False)

            try:
                x_eval['number_of_patterns'] = Impressed_X.shape[1]
                x_eval['extension_style'] = extension_style
            except:
                x_eval['number_of_patterns'] = 0
                x_eval['extension_style'] = extension_style
            x_eval['local_fidelity'] = local_fidelity
            x_eval['global_fidelity'] = global_fidelity
            x_eval['surrogate_model'] = VIZ_CONF['predictive_model']
            x_eval = pd.DataFrame(x_eval, index=[0])
            filename_results = output_path + 'cf_eval_%s_impressed_%s.csv' % (dataset, impressed_pipeline)
            if not os.path.isfile(filename_results):
                x_eval.to_csv(filename_results, index=False)
            else:
                x_eval.to_csv(filename_results, mode='a', index=False, header=False)
            print(dataset, 'impressed_pipeline', impressed_pipeline,
                  'LOCAL FIDELITY', local_fidelity, 'GLOBAL FIDELITY', global_fidelity, 'time_discovery',
                  time_discovery, 'time_cf', time_cf,
                  'time_alignment', time_alignment, 'neighborhood_size', neighborhood_size, 'number_of_patterns')


if __name__ == '__main__':
    dataset_list = {
        #  'BPIC11_f1':[10,15,20,25],
        # 'BPIC11_f2':[10,15,20,25],
        #  'BPIC11_f3':[10,15,20,25],
        # 'BPIC11_f4':[10,15,20,25],
        #   'bpic2012_O_ACCEPTED-COMPLETE': [20,25,30,35],
        #  'bpic2012_O_CANCELLED-COMPLETE':[20,25,30,35],
        #   'bpic2012_O_DECLINED-COMPLETE':[20,25,30,35],
        'sepsis_cases_1': [3]  # ,9,13,16],
        #  'sepsis_cases_2':[7,9,13,16],
        #  'sepsis_cases_4':[7,9,13,16],
        # 'BPIC17_O_ACCEPTED':[15,20,25,30],
        #   'BPIC17_O_CANCELLED':[15,20,25,30],
        #  'BPIC17_O_REFUSED':[15,20,25,30],
        #  "Production": [7, 11, 15, 19]

    }
    pipelines = [True]
    methods = ['independent', 'independent_complex_index', 'dependent', 'dependent_True']
    for dataset, prefix_lengths in dataset_list.items():
        for prefix_length in prefix_lengths:
            for method in methods:
                if 'bpic2012' in dataset:
                    seed = 48
                elif 'sepsis' in dataset:
                    seed = 56
                else:
                    seed = 48
                print(os.path.join('datasets', dataset, 'full.xes'))
                CONF = {
                    'data': os.path.join('datasets', dataset, 'full.xes'),
                    'train_val_test_split': [0.7, 0.15, 0.15],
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
                    'hyperparameter_optimisation_epochs': 20,
                    'time_encoding': TimeEncodingType.NONE.value,
                    'target_event': None,
                    'seed': seed,
                    'impressed_pipeline': True,
                    'discovery_method': method
                }

                run_simple_pipeline(CONF=CONF, dataset_name=dataset)
