"""
排序模型训练模块

使用 LightGBM Ranker 对候选商品排序，生成最终推荐

流程：
    python ranker_model.py
"""

import datetime as dt
import re
import os

import numpy as np
import pandas as pd
import lightgbm as lgb
from tqdm import tqdm

from config import PROCESSED_DIR, OUTPUT_DIR, get_ranker_file_prefixes, RANKER_MODEL_PARAMS, ranker_weeks

# ===================== 评估函数 =====================


def calculate_precision(df_temp, df_trans_test):
    """
    计算 MAP@12
    """
    df = df_temp.copy()
    df[list(range(1, 13))] = pd.DataFrame(
        df['prediction'].str.split(' ').tolist(), index=df.index
    )
    del df['prediction']
    df2 = df.melt(id_vars=['customer_id'])
    df2.columns = ['customer_id', 'ranking', 'article_id']

    df_combined = df2.merge(
        df_trans_test[['customer_id', 'article_id']].drop_duplicates(),
        how='inner'
    )
    df_combined['CumCount'] = (
        df_combined.sort_values(['customer_id', 'ranking'])
        .groupby('customer_id')
        .cumcount() + 1
    )
    df_combined['Precision'] = df_combined['CumCount'] / df_combined['ranking']
    return df_combined['Precision'].sum() / df_trans_test['customer_id'].nunique()


# ===================== 数据加载 =====================


def load_rank_files(pct_sample=''):
    """
    返回排序数据集 feather 文件列表
    """
    ranker_dir = f'{PROCESSED_DIR}/Full_Test'
    return [f'{ranker_dir}/Repurchase_{p}_yes.feather' for p in get_ranker_file_prefixes()]


def load_training_data(files, test_set_ind):
    """
    合并 test_set_ind 之前所有周的数据，只保留正样本（有过购买的用户）
    Key = customer_id[:20] + '_' + str(week_index)，与原始 notebook 一致
    """
    df_train_set = pd.DataFrame()
    for i, f in enumerate(files):
        if i == test_set_ind:
            break
        print(f"  Loading: {f}")
        df_temp = pd.read_feather(f)
        df_temp['Key'] = df_temp['customer_id'].str[:20] + '_' + str(i)
        df_yes_custs = df_temp.loc[df_temp['Response'] == 1, 'customer_id'].unique()
        df_train_set = pd.concat([
            df_train_set,
            df_temp[df_temp['customer_id'].isin(df_yes_custs)]
        ])
        del df_temp, df_yes_custs

    return df_train_set.reset_index(drop=True)


def add_derived_features(df):
    """添加派生特征"""
    df = df.rename(columns=lambda x: re.sub(r'[^A-Za-z0-9_]+', '', x))
    if 'HasCustomerBoughtArticle' in df.columns:
        del df['HasCustomerBoughtArticle']
    if 'article_id' in df.columns:
        del df['article_id']
    if 'customer_id' in df.columns:
        del df['customer_id']

    df['SaleChangeLastWeek'] = df['PriceLastWeekVsMean'] / df['Price2WeeksAgoVsMean']
    df['SaleChangeLastMonth'] = df['PriceLastWeekVsMean'] / df['PriceLastMonthVsMean']
    return df


def prepare_ranker_data(df):
    """
    准备 LGBMRanker 的 X, y, qids
    """
    df = df.sort_values(by=['Key'])
    qids_train = df.groupby('Key')['Key'].count().to_numpy()
    X = df.drop(['Response', 'Key'], axis=1)
    y = df['Response']
    return X, y, qids_train


# ===================== 训练 =====================


def train_ranker_ensemble(X_train, y_train, qids_train,
                          params=None, n_models=10):
    """
    训练 LGBMRanker ensemble
    """
    if params is None:
        # Full data 超参数（来自 Optuna 结果）
        params = {
            'reg_lambda': 35.71755773124274,
            'reg_alpha': 0.2518721758654253,
            'min_split_gain': 0.00011623209704661628,
            'colsample_bytree': 0.9,
            'subsample': 0.8,
            'learning_rate': 0.11023533624106883,
            'n_estimators': 700,
            'max_depth': 5,
            'min_child_weight': 450,
            'num_leaves': 15,
        }

    models = []
    for rs in range(n_models):
        print(f"  Training model {rs + 1}/{n_models} ...")
        lgbr = lgb.LGBMRanker(
            boosting_type='goss',
            random_state=rs,
            metric='map',
            **params
        )
        lgbr.fit(
            X_train, y_train,
            group=qids_train,
            callbacks=[lgb.log_evaluation(period=0)]
        )
        models.append(lgbr)

    return models


# ===================== 预测 =====================


def predict_on_test(models, file, feature_cols):
    """
    对测试集预测并返回排名结果

    参数：
        models: 训练好的模型列表
        file: 测试集 feather 文件路径
        feature_cols: 训练时的特征列顺序（用于对齐）
    """
    df_test_set = pd.read_feather(file)
    print(f"  Test file: {file} ({len(df_test_set):,} rows)")

    if 'HasCustomerBoughtArticle' in df_test_set.columns:
        del df_test_set['HasCustomerBoughtArticle']

    # 保存 ID 列（add_derived_features 会删除它们）
    test_custs = df_test_set['customer_id'].unique()
    cust_ids = df_test_set['customer_id'].values.copy()
    article_ids = df_test_set['article_id'].values.copy()

    df_test_set = add_derived_features(df_test_set.copy())

    # 强制对齐特征列，缺失列填 0（与训练时一致）
    df_testX = df_test_set.reindex(columns=feature_cols, fill_value=0).copy()

    # Ensemble 平均预测
    df_result = pd.DataFrame({'customer_id': cust_ids, 'article_id': article_ids})
    df_result['predict_score'] = 0.0

    for m in models:
        df_result['predict_score'] += m.predict(df_testX)

    df_result['predict_score'] /= len(models)
    df_result['rank'] = df_result.groupby('customer_id')['predict_score'].rank(
        'first', ascending=False
    )

    # 取 top 12
    N = 12
    df_ans = df_result.loc[df_result['rank'] <= N, ['customer_id', 'article_id', 'rank']].copy()
    return df_ans, len(test_custs)


# ===================== 格式化输出 =====================


def format_outputs(df_vs, df_cust=None, gen_pred_dict=None):
    """
    将排名结果格式化为 submission 格式

    参数：
        df_vs: predict_on_test() 返回的 DataFrame（含 customer_id, article_id, rank）
        df_cust: 全量客户 DataFrame（可选，用于保证所有客户都有输出）
        gen_pred_dict: 通用推荐 DataFrame（可选，用于补足不足 12 件的客户）

    返回：
        DataFrame，含 customer_id, prediction（12 个 article_id 空格分隔）
    """
    N = 12

    # ---- 1. 透视并拼接每位客户的 top-N 列表 ----
    df_vs = df_vs.copy()
    df_vs['rank'] = pd.to_numeric(df_vs['rank'], errors='coerce').astype('Int64')
    # 过滤 rank > N 的行，避免 pivot 后列数与预期不符
    df_vs = df_vs[df_vs['rank'] <= N]
    df_pivoted = df_vs.pivot_table(
        index='customer_id', columns='rank', values='article_id', aggfunc='first'
    )
    # 某些测试集可能没有覆盖全部排名列，显式补齐 1..12
    df_pivoted = df_pivoted.reindex(columns=list(range(1, N + 1))).fillna('')
    df_pivoted['pred_model_list'] = df_pivoted[list(range(1, N + 1))].apply(
        lambda row: ' '.join(str(v) for v in row.values if v != '').strip(), axis=1
    )
    df_pivoted = df_pivoted[['pred_model_list']].reset_index()
    df_pivoted['prediction'] = df_pivoted['pred_model_list'].apply(
        lambda x: x if isinstance(x, str) else ''
    )
    del df_pivoted['pred_model_list']

    # ---- 2. 合并全量客户，保证每个客户都有输出 ----
    if df_cust is not None:
        df_pivoted = df_cust[['customer_id']].merge(
            df_pivoted, on='customer_id', how='left'
        )
        df_pivoted['prediction'] = df_pivoted['prediction'].fillna('')

    # ---- 3. 不足 12 件时用通用推荐补足 ----
    if gen_pred_dict is not None and 'prediction' in df_pivoted.columns:
        # 解析通用推荐（每个 Age_Bracket 12 个 article_id 列表）
        gen_pred_dict = gen_pred_dict.copy()
        gen_pred_dict[list(range(12))] = pd.DataFrame(
            gen_pred_dict['prediction'].tolist(), index=gen_pred_dict.index
        )
        gen_pred_dict = gen_pred_dict.drop(columns=['prediction'])
        g2 = gen_pred_dict.melt(id_vars='Age_Bracket', var_name='rank', value_name='article_id')
        g2 = g2[['Age_Bracket', 'article_id']]

        # 合并年龄分组，并统一为整数，避免 categorical / object 比较不一致
        df_cust_ab = df_cust[['customer_id', 'Age_Bracket']].copy()
        df_cust_ab['Age_Bracket'] = pd.to_numeric(
            df_cust_ab['Age_Bracket'].astype(object), errors='coerce'
        ).fillna(2).astype(int)
        g2['Age_Bracket'] = pd.to_numeric(
            g2['Age_Bracket'].astype(object), errors='coerce'
        ).fillna(2).astype(int)
        g2['article_id'] = g2['article_id'].astype(str).str.replace('.0', '', regex=False).str.zfill(10)
        df_pivoted = df_pivoted.merge(df_cust_ab, on='customer_id', how='left')

        # 全局热门作为最后兜底，确保每位客户恰好 12 个且无重复
        global_fallback = g2['article_id'].drop_duplicates().tolist()
        final_prediction = []
        for _, row in df_pivoted.iterrows():
            pred_list = [str(x).replace('.0', '').zfill(10) for x in row['prediction'].split()] if row['prediction'] else []
            age_br = int(row.get('Age_Bracket', 2) if pd.notna(row.get('Age_Bracket', 2)) else 2)
            gen_list = g2.loc[g2['Age_Bracket'] == age_br, 'article_id'].tolist()

            ans = []
            for article_id in pred_list + gen_list + global_fallback:
                if article_id and article_id not in ans:
                    ans.append(article_id)
                if len(ans) == N:
                    break
            if len(ans) != N:
                raise ValueError(
                    f'Unable to build {N} unique predictions for customer {row["customer_id"]}; got {len(ans)}.'
                )
            final_prediction.append(' '.join(ans))

        df_pivoted['prediction'] = final_prediction
        df_pivoted = df_pivoted[['customer_id', 'prediction']]

    return df_pivoted


# ===================== 主流程 =====================


def main():
    print("=" * 50)
    print("H&M Ranker Model Training")
    print("=" * 50)

    # ---- 参数配置 ----
    pct_sample = ''
    test_set_ind = RANKER_MODEL_PARAMS['test_set_ind']

    # ---- 1. 加载训练数据 ----
    print("\n[Step 1] Loading training data ...")
    files = load_rank_files(pct_sample)
    df_train_set = load_training_data(files, test_set_ind)
    print(f"  Combined training set: {len(df_train_set):,} rows")

    # ---- 2. 特征工程 ----
    print("\n[Step 2] Feature engineering ...")
    df_train = add_derived_features(df_train_set)
    X_train, y_train, qids_train = prepare_ranker_data(df_train)
    print(f"  Features: {X_train.shape[1]}, Groups: {len(qids_train)}")
    del df_train_set, df_train

    # ---- 3. 训练 ensemble ----
    n_models = RANKER_MODEL_PARAMS['n_models']
    print(f"\n[Step 3] Training LGBMRanker ensemble ({n_models} models) ...")
    start = dt.datetime.now()
    feature_cols = X_train.columns.tolist()
    models = train_ranker_ensemble(X_train, y_train, qids_train, n_models=n_models)
    print(f"  Training done in {dt.datetime.now() - start}")
    del X_train, y_train, qids_train

    # ---- 4. 预测 ----
    print(f"\n[Step 4] Predicting on test set ...")
    df_valid_set, n_custs = predict_on_test(models, files[test_set_ind], feature_cols)
    print(f"  Customers with predictions: {len(df_valid_set):,}")

    # ---- 5. 加载客户数据和通用推荐 ----
    print("\n[Step 5] Loading customer and general prediction data ...")
    df_cust = pd.read_parquet(f'{PROCESSED_DIR}/customers.parquet')
    df_cust['Age_Bracket'] = pd.cut(
        df_cust['age'], [1, 19, 29, 39, 49, 59, 200],
        labels=[1, 2, 3, 4, 5, 6]
    ).fillna(2)

    gen_pred_path = f'{PROCESSED_DIR}/gen_pred_dict.feather'
    if os.path.exists(gen_pred_path):
        gen_pred_dict = pd.read_feather(gen_pred_path)
    else:
        raise FileNotFoundError(
            f"Missing {gen_pred_path}; cannot fill cold-start customers to 12 items for FULL week submission."
        )

    # ---- 6. 格式化 ----
    print("\n[Step 6] Formatting outputs ...")
    df_final = format_outputs(df_valid_set, df_cust=df_cust, gen_pred_dict=gen_pred_dict)
    print(f"  Final predictions: {len(df_final):,} customers")

    # 验证：每位客户必须恰好 12 件商品
    pred_lens = df_final['prediction'].str.split().str.len()
    n_invalid = (pred_lens != 12).sum()
    print(f"  Customers with != 12 predictions: {n_invalid}")
    if n_invalid > 0:
        # 列出不足 12 件的客户（调试用）
        print(f"  WARNING: {n_invalid} customers have incomplete predictions!")
        print(f"  Min items: {pred_lens.min()}, Max items: {pred_lens.max()}")

    # ---- 7. 保存 ----
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = f'{OUTPUT_DIR}/submission.csv'
    df_final.to_csv(output_path, index=False)
    print(f"\n  Saved: {output_path}")

    # ---- 8. 计算 MAP@12（仅非 FULL 周有真实标签）----
    test_start, test_end = ranker_weeks[test_set_ind]
    if test_set_ind < len(ranker_weeks) - 1:
        print("\n[Step 8] Computing MAP@12 ...")
        df_trans = pd.read_parquet(f'{PROCESSED_DIR}/transactions.parquet')
        df_trans['t_dat'] = pd.to_datetime(df_trans['t_dat'])
        df_trans['article_id'] = df_trans['article_id'].astype(str).str.zfill(10)
        df_trans_test = df_trans.loc[
            (df_trans['t_dat'] >= test_start) & (df_trans['t_dat'] <= test_end),
            ['customer_id', 'article_id']
        ].drop_duplicates()
        score = calculate_precision(df_final, df_trans_test)
        print(f"  MAP@12: {score:.6f}")
    else:
        print(f"\n[Step 8] Skipping MAP@12 (FULL week {test_start}–{test_end}, no ground-truth labels)")

    print("\n" + "=" * 50)
    print("Done!")


if __name__ == '__main__':
    main()
