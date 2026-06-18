"""
Single-feature ablation runner for the ranker.

目标：
    在 baseline 排序特征基础上，每次只额外加入一个特征，计算 MAP@12，
    用于填写报告中的特征级消融表。

说明：
    当前代码框架中的真实列名与报告里的自然语言命名不完全一致。
    例如：
        - 报告中的 `DaysSinceLastPurchased`
          对应代码列 `DaysSinceCustLastPurchasedArt`
        - 报告中的 `NumTimesCustPurchasedArt`
          对应代码列 `UniqueDaysCustBoughtArt`

用法：
    python feature_ablation.py --feature DaysSinceCustLastPurchasedArt
    python feature_ablation.py --feature LastWeekPopularity --baseline-map 0.02312
"""

import argparse
import os

import pandas as pd

from baseline_ranker import BASELINE_FEATURES, select_feature_columns
from config import OUTPUT_DIR, PROCESSED_DIR, RANKER_MODEL_PARAMS, ranker_weeks
from ranker_model import (
    add_derived_features,
    calculate_precision,
    format_outputs,
    load_rank_files,
    load_training_data,
    predict_on_test,
    prepare_ranker_data,
    train_ranker_ensemble,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Run a single-feature ablation experiment.')
    parser.add_argument('--feature', required=True, help='Feature name to add on top of baseline.')
    parser.add_argument(
        '--test-set-ind',
        type=int,
        default=RANKER_MODEL_PARAMS['test_set_ind'],
        help='Validation week index in ranker_weeks.',
    )
    parser.add_argument(
        '--n-models',
        type=int,
        default=RANKER_MODEL_PARAMS['n_models'],
        help='Number of ranker models in the ensemble.',
    )
    parser.add_argument(
        '--baseline-map',
        type=float,
        default=None,
        help='Optional baseline MAP@12 for printing delta.',
    )
    return parser.parse_args()


def run_single_feature_experiment(feature_name, test_set_ind, n_models, baseline_map=None):
    if not (0 <= test_set_ind < len(ranker_weeks)):
        raise ValueError(
            f'test_set_ind must be between 0 and {len(ranker_weeks) - 1}, got {test_set_ind}.'
        )

    pct_sample = ''
    files = load_rank_files(pct_sample)

    print('=' * 60)
    print('H&M Single-Feature Ablation')
    print('=' * 60)
    print(f'Baseline features: {BASELINE_FEATURES}')
    print(f'Added feature: {feature_name}')

    print('\n[Step 1] Loading training data ...')
    df_train_set = load_training_data(files, test_set_ind)
    print(f'  Combined training set: {len(df_train_set):,} rows')

    print('\n[Step 2] Feature engineering ...')
    df_train = add_derived_features(df_train_set)
    feature_cols = select_feature_columns(df_train, [feature_name])
    df_train = df_train[['Response', 'Key'] + feature_cols].copy()
    X_train, y_train, qids_train = prepare_ranker_data(df_train)
    print(f'  Using {len(feature_cols)} features: {feature_cols}')
    del df_train_set, df_train

    print(f'\n[Step 3] Training LGBMRanker ensemble ({n_models} models) ...')
    models = train_ranker_ensemble(
        X_train,
        y_train,
        qids_train,
        n_models=n_models,
    )
    del X_train, y_train, qids_train

    print('\n[Step 4] Predicting on validation/test set ...')
    df_valid_set, _ = predict_on_test(models, files[test_set_ind], feature_cols)

    print('\n[Step 5] Loading customer and fallback data ...')
    df_cust = pd.read_parquet(f'{PROCESSED_DIR}/customers.parquet')
    df_cust['Age_Bracket'] = pd.cut(
        df_cust['age'], [1, 19, 29, 39, 49, 59, 200],
        labels=[1, 2, 3, 4, 5, 6]
    ).fillna(2)

    gen_pred_path = f'{PROCESSED_DIR}/gen_pred_dict.feather'
    if not os.path.exists(gen_pred_path):
        raise FileNotFoundError(
            f'Missing {gen_pred_path}; cannot complete 12-item predictions.'
        )
    gen_pred_dict = pd.read_feather(gen_pred_path)

    print('\n[Step 6] Formatting outputs ...')
    df_final = format_outputs(df_valid_set, df_cust=df_cust, gen_pred_dict=gen_pred_dict)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    safe_feature_name = feature_name.replace('/', '_')
    output_path = f'{OUTPUT_DIR}/submission_ablation_{safe_feature_name}.csv'
    df_final.to_csv(output_path, index=False)
    print(f'  Saved predictions: {output_path}')

    test_start, test_end = ranker_weeks[test_set_ind]
    if test_set_ind >= len(ranker_weeks) - 1:
        print(f'\n[Step 7] Skipping MAP@12 (FULL week {test_start}–{test_end}, no ground truth)')
        return None

    print('\n[Step 7] Computing MAP@12 ...')
    df_trans = pd.read_parquet(f'{PROCESSED_DIR}/transactions.parquet')
    df_trans['t_dat'] = pd.to_datetime(df_trans['t_dat'])
    df_trans['article_id'] = df_trans['article_id'].astype(str).str.zfill(10)
    df_trans_test = df_trans.loc[
        (df_trans['t_dat'] >= test_start) & (df_trans['t_dat'] <= test_end),
        ['customer_id', 'article_id']
    ].drop_duplicates()
    score = calculate_precision(df_final, df_trans_test)
    print(f'  MAP@12: {score:.6f}')

    delta = None if baseline_map is None else score - baseline_map
    if delta is not None:
        print(f'  Delta vs baseline: {delta:+.6f}')

    result_df = pd.DataFrame([{
        'feature': feature_name,
        'map12': score,
        'baseline_map12': baseline_map,
        'delta_map12': delta,
        'test_set_ind': test_set_ind,
    }])
    result_path = f'{OUTPUT_DIR}/ablation_result_{safe_feature_name}.csv'
    result_df.to_csv(result_path, index=False)
    print(f'  Saved metrics: {result_path}')

    return score


def main():
    args = parse_args()
    run_single_feature_experiment(
        feature_name=args.feature,
        test_set_ind=args.test_set_ind,
        n_models=args.n_models,
        baseline_map=args.baseline_map,
    )


if __name__ == '__main__':
    main()
