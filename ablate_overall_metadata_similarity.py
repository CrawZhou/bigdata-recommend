from feature_ablation import run_single_feature_experiment


if __name__ == '__main__':
    run_single_feature_experiment(
        feature_name='overall_metadata_similarity',
        test_set_ind=14,
        n_models=10,
        baseline_map=0.02312,
    )
