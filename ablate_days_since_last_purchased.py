from feature_ablation import run_single_feature_experiment


if __name__ == '__main__':
    run_single_feature_experiment(
        feature_name='DaysSinceCustLastPurchasedArt',
        test_set_ind=15,
        n_models=10,
        compute_map=False,
    )
