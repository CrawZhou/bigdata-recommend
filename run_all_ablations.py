"""
Run baseline and all single-feature ablation experiments with the same setup.

This script generates one Kaggle submission CSV for the baseline and one CSV for
each single-feature variant using the same FULL-week setup.

Usage:
    python run_all_ablations.py
    python run_all_ablations.py --n-models 3
"""

import argparse
import os

from config import OUTPUT_DIR, ranker_weeks
from feature_ablation import run_feature_set_experiment


FEATURES_TO_TEST = [
    ('DaysSinceLastPurchased', 'DaysSinceCustLastPurchasedArt'),
    ('NumTimesCustPurchasedArt', 'UniqueDaysCustBoughtArt'),
    ('LastWeekPopularity', 'LastWeekPopularity'),
    ('LastMonthPopularity', 'LastMonthPopularity'),
    ('WeeksFromPeak', 'WeeksFromPeak'),
    ('AgePropensity', 'AgePropensity'),
    ('overall_metadata_similarity', 'overall_metadata_similarity'),
]


def parse_args():
    parser = argparse.ArgumentParser(description='Run baseline plus all single-feature ablations.')
    parser.add_argument(
        '--test-set-ind',
        type=int,
        default=len(ranker_weeks) - 1,
        help='Target week index. Defaults to FULL week for Kaggle submission.',
    )
    parser.add_argument(
        '--n-models',
        type=int,
        default=10,
        help='Number of ranker models in the ensemble.',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('=' * 60)
    print('Running baseline + feature submissions')
    print('=' * 60)
    print(f'Validation week index: {args.test_set_ind} ({ranker_weeks[args.test_set_ind]})')
    print(f'n_models: {args.n_models}')

    baseline_output = run_feature_set_experiment(
        extra_features=[],
        experiment_name='baseline',
        test_set_ind=args.test_set_ind,
        n_models=args.n_models,
        compute_map=False,
    )
    outputs = [('Baseline（无额外特征）', baseline_output)]

    for report_name, code_feature in FEATURES_TO_TEST:
        output_path = run_feature_set_experiment(
            extra_features=[code_feature],
            experiment_name=code_feature,
            test_set_ind=args.test_set_ind,
            n_models=args.n_models,
            compute_map=False,
        )
        outputs.append((report_name, output_path))

    print('\nGenerated submissions:')
    for report_name, output_path in outputs:
        print(f'  {report_name}: {output_path}')


if __name__ == '__main__':
    main()
