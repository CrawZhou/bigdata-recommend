"""
Baseline Ranker

目的：
    在不改动现有召回与候选构建流程的前提下，提供一个“无额外排序特征”的 baseline。

Baseline 定义：
    仅使用候选来源相关的基础特征进行排序，不加入复购强度、时间热度、
    价格状态、人货匹配等额外人工构造特征。

用法：
    python baseline_ranker.py
    python baseline_ranker.py --test-set-ind 14 --compute-map
    python baseline_ranker.py --add-features DaysSinceCustLastPurchasedArt,LastWeekPopularity
"""

import argparse
import os

import pandas as pd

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


BASELINE_FEATURES = [
    'IsRepeat',
    'IsLast30Days',
    'IsAssociation',
    'IsGenPred',
    'IsNeighbor',
    'NumListsAppeared',
]

DEFAULT_SUBMISSION_SET_IND = len(ranker_weeks) - 1


def parse_args():
    parser = argparse.ArgumentParser(description='Train and evaluate the ranker baseline.')
    parser.add_argument(
        '--test-set-ind',
        type=int,
        default=DEFAULT_SUBMISSION_SET_IND,
        help='Target week index in ranker_weeks. Defaults to FULL week for Kaggle submission.',
    )
    parser.add_argument(
        '--n-models',
        type=int,
        default=RANKER_MODEL_PARAMS['n_models'],
        help='Number of ranker models in the ensemble.',
    )
    parser.add_argument(
        '--add-features',
        type=str,
        default='',
        help='Comma-separated extra feature names to add on top of the baseline.',
    )
    parser.add_argument(
        '--compute-map',
        action='store_true',
        help='Compute local MAP@12. Requires a labeled non-FULL validation week.',
    )
    return parser.parse_args()


def select_feature_columns(df, extra_features):
    extra_features = [f.strip() for f in extra_features if f.strip()]
    requested = BASELINE_FEATURES + extra_features
    missing = [f for f in requested if f not in df.columns]
    if missing:
        raise ValueError(
            f'Missing requested features: {missing}. '
            f'Available columns include: {df.columns.tolist()[:30]} ...'
        )
    return requested


def main():
    args = parse_args()
    pct_sample = ''
    test_set_ind = args.test_set_ind

    if not (0 <= test_set_ind < len(ranker_weeks)):
        raise ValueError(
            f'test_set_ind must be between 0 and {len(ranker_weeks) - 1}, got {test_set_ind}.'
        )
    extra_features = [f for f in args.add_features.split(',') if f.strip()]

    print('=' * 50)
    print('H&M Baseline Ranker')
    print('=' * 50)
    print(f'Baseline features: {BASELINE_FEATURES}')
    print(f'Extra features: {extra_features if extra_features else "None"}')

    print('\n[Step 1] Loading training data ...')
    files = load_rank_files(pct_sample)
    df_train_set = load_training_data(files, test_set_ind)
    print(f'  Combined training set: {len(df_train_set):,} rows')

    print('\n[Step 2] Feature engineering ...')
    df_train = add_derived_features(df_train_set)
    feature_cols = select_feature_columns(df_train, extra_features)
    df_train = df_train[['Response', 'Key'] + feature_cols].copy()
    X_train, y_train, qids_train = prepare_ranker_data(df_train)
    print(f'  Using {len(feature_cols)} features: {feature_cols}')
    del df_train_set, df_train

    print(f'\n[Step 3] Training LGBMRanker ensemble ({args.n_models} models) ...')
    models = train_ranker_ensemble(
        X_train,
        y_train,
        qids_train,
        n_models=args.n_models,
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
    suffix = 'baseline'
    if extra_features:
        suffix += '_' + '_'.join(extra_features)
    output_path = f'{OUTPUT_DIR}/submission_{suffix}.csv'
    df_final.to_csv(output_path, index=False)
    print(f'  Saved: {output_path}')

    test_start, test_end = ranker_weeks[test_set_ind]
    if args.compute_map:
        if test_set_ind >= len(ranker_weeks) - 1:
            raise ValueError(
                'FULL week has no ground truth. Use a labeled validation week with --compute-map.'
            )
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
    else:
        print(f'\n[Step 7] Skipping local MAP@12. Generated submission for {test_start}–{test_end}.')

    print('\nDone.')


if __name__ == '__main__':
    main()
