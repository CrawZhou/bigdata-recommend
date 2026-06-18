"""
复购预测模型模块

训练 XGBoost ensemble，对每个测试周预测商品的复购概率

流程：
    python repurchase_model.py
"""

import datetime as dt
import os

import numpy as np
import pandas as pd
from tqdm import tqdm
import xgboost as xgb

from config import PROCESSED_DIR, get_repurchase_file_prefixes, REPURCHASE_MODEL_PARAMS

# ===================== 评估函数 =====================


def calculate_precision(df_temp, df_trans_test):
    """
    计算 MAP@12（按 submission 格式的 DataFrame）
    """
    df = df_temp.copy()
    df[list(range(1, 13))] = pd.DataFrame(
        df['prediction'].str.split(' ').tolist(), index=df.index
    )
    del df['prediction']
    df2 = pd.melt(df, id_vars=['customer_id'])
    df2.columns = ['customer_id', 'ranking', 'article_id']

    df_combined = pd.merge(
        df2, df_trans_test[['customer_id', 'article_id']].drop_duplicates(),
        how='inner'
    )
    df_combined['CumCount'] = (
        df_combined.sort_values(['customer_id', 'ranking'])
        .groupby('customer_id')
        .cumcount() + 1
    )
    df_combined['Precision'] = df_combined['CumCount'] / df_combined['ranking']
    return df_combined['Precision'].sum() / df_trans_test['customer_id'].nunique()


# ===================== 核心训练 =====================


def load_repurchase_files(pct_sample=''):
    """
    返回复购数据集 feather 文件列表
    """
    repeat_dir = f'{PROCESSED_DIR}/Repeat{pct_sample}'
    return [f'{repeat_dir}/Repurchase_{p}.feather' for p in get_repurchase_file_prefixes()]


def build_training_set(files, test_set_ind):
    """
    加载 test_set_ind 之前所有周的数据，合并为训练集
    - 正样本（Response==1）全量保留
    - 负样本降采样，采样率随历史周数递减
    """
    df_train_set = pd.DataFrame()

    for i, f in enumerate(files):
        if i == test_set_ind:
            break
        df_temp = pd.read_feather(f)
        df_yes = df_temp.loc[df_temp['Response'] == 1]
        # 负样本降采样：frac = 1/(test_set_ind - 1)
        df_no_sample = df_temp.loc[df_temp['Response'] == 0].sample(
            frac=1 / (test_set_ind - 1), random_state=i
        )
        df_train_set = pd.concat([df_train_set, df_yes, df_no_sample])
        del df_temp, df_yes, df_no_sample

    return df_train_set.reset_index(drop=True)


def prepare_features(df):
    """
    去掉非特征列，返回 (X, y, feature_cols)
    """
    df = df.loc[:, [c for c in df.columns if c not in ['customer_id', 'article_id', 't_dat']]].copy()
    if 'LastMonthPopularity' in df.columns:
        del df['LastMonthPopularity']
    y = df['Response']
    X = df.drop('Response', axis=1)
    feature_cols = X.columns.tolist()
    return X, y, feature_cols


def train_ensemble(X, y, feature_cols=None, n_iterations=50, no_multiplier=3):
    """
    训练 XGBoost ensemble：n_iterations 个模型，每个用不同的随机负样本
    返回 (模型列表, feature_cols)
    """
    yeses = X.loc[y == 1]
    models = []
    model_n = min(len(yeses) * no_multiplier, int((y == 0).sum()))

    for rs in range(n_iterations):
        if rs % 10 == 0:
            print(f"  Training model {rs}/{n_iterations}")

        # 随机负样本 + 有放回正样本（用 y 的索引来追踪 Response）
        idx_no = y.loc[y == 0].sample(n=model_n, random_state=rs).index
        idx_yes = yeses.sample(n=model_n, replace=True, random_state=rs).index
        train_idx = idx_yes.append(idx_no).tolist()
        np.random.seed(rs)
        np.random.shuffle(train_idx)
        trainX = X.loc[train_idx]
        trainy = y.loc[train_idx]

        clf = xgb.XGBClassifier(
            random_state=123,
            use_label_encoder=False,
            n_estimators=250,
            min_child_weight=5,
            colsample_bytree=0.8,
            max_depth=4,
            verbosity=0,
            reg_alpha=0.1,
            reg_lambda=0.1,
            learning_rate=0.14
        )
        clf.fit(trainX, trainy)

        models.append(clf)
        del trainX, trainy

    return models, feature_cols


def predict_ensemble(models, df_test_set, feature_cols=None):
    """
    用 ensemble 对测试集预测，返回预测概率

    参数：
        models: 训练好的模型列表
        df_test_set: 测试集 DataFrame
        feature_cols: 训练时的特征列顺序（用于对齐，若为 None 则从 df_test_set 推断）
    """
    if feature_cols is None:
        feature_cols = [c for c in df_test_set.columns
                        if c not in ['Response', 'customer_id', 'article_id', 't_dat']]
    else:
        feature_cols = list(feature_cols)  # 避免修改原始列表
    if 'LastMonthPopularity' in feature_cols:
        feature_cols.remove('LastMonthPopularity')

    # 强制对齐特征列，缺失列填 0
    df_testX = df_test_set.reindex(columns=feature_cols, fill_value=0).copy()
    df_ensemble = df_test_set[['customer_id', 'article_id']].copy()
    df_ensemble['sum_prob'] = 0.0

    for m in models:
        df_ensemble['sum_prob'] += m.predict_proba(df_testX)[:, 1]

    df_ensemble['predict_prob'] = df_ensemble['sum_prob'] / len(models)
    df_ensemble['rank'] = df_ensemble.groupby('customer_id')['predict_prob'].rank(
        'first', ascending=False
    )
    return df_ensemble


def run_training_pipeline(test_set_ind_start=None, test_set_ind_end=None,
                          n_iterations=None, no_multiplier=None, pct_sample=''):
    """
    完整训练流程：遍历指定周范围，训练并输出预测结果
    """
    if test_set_ind_start is None:
        test_set_ind_start = REPURCHASE_MODEL_PARAMS['test_set_ind_start']
    if test_set_ind_end is None:
        test_set_ind_end = REPURCHASE_MODEL_PARAMS['test_set_ind_end']
    if n_iterations is None:
        n_iterations = REPURCHASE_MODEL_PARAMS['n_iterations']
    if no_multiplier is None:
        no_multiplier = REPURCHASE_MODEL_PARAMS['no_multiplier']

    files = load_repurchase_files(pct_sample)

    for test_set_ind in range(test_set_ind_start, test_set_ind_end):
        f = files[test_set_ind]
        print(f"\n[{test_set_ind}] {f}")
        print(f"  {dt.datetime.now()}")

        # ---- 1. 构建训练集 ----
        print("  Building training set ...")
        df_train_set = build_training_set(files, test_set_ind)
        print(f"  Train size: {len(df_train_set):,}")

        # ---- 2. 准备特征 ----
        print("  Preparing features ...")
        X, y, feature_cols = prepare_features(df_train_set)
        print(f"  Yes: {int(y.sum()):,}, No: {int((y == 0).sum()):,}")
        del df_train_set

        # ---- 3. 训练 ensemble ----
        print(f"  Training {n_iterations} models ...")
        models, _ = train_ensemble(X, y, feature_cols=feature_cols,
                                    n_iterations=n_iterations, no_multiplier=no_multiplier)
        del X, y

        # ---- 4. 读取测试集并预测 ----
        print("  Predicting on test set ...")
        df_test_set = pd.read_feather(files[test_set_ind])
        df_ensemble = predict_ensemble(models, df_test_set, feature_cols=feature_cols)
        del df_test_set, models

        # ---- 5. 保存 ----
        if 'FULL' in files[test_set_ind]:
            date_part = 'FULL'
        else:
            date_part = files[test_set_ind][-17:-8]

        output_dir = f'{PROCESSED_DIR}/Outputs{pct_sample}'
        os.makedirs(output_dir, exist_ok=True)
        output_path = f'{output_dir}/RepeatFULL_{date_part}.feather'
        df_ensemble[['customer_id', 'article_id', 'predict_prob', 'rank']].to_feather(output_path)
        print(f"  Saved: {output_path}")
        del df_ensemble


# ===================== 关联列表构建 =====================


def build_assn_list(df_final, assoc_df, n=3):
    """
    根据预测结果和关联表，补充关联推荐商品
    """
    # 构建 article -> [assoc articles] 字典
    art_dict2 = {}
    for _, row in assoc_df.iterrows():
        art_id = str(row['article_id']).zfill(10)
        assocs = []
        for c in assoc_df.columns[1:]:
            v = row[c]
            if v == v:  # not NaN
                assocs.append(str(v).zfill(10))
        art_dict2[art_id] = assocs

    assn_list = []
    for _, row in tqdm(df_final.iterrows(), total=len(df_final), desc='Building association list'):
        pred_list = row['pred_model_list'] if isinstance(row['pred_model_list'], list) else []
        if len(pred_list) == 0:
            assn_list.append([])
            continue

        matches = [i for i in pred_list if i in art_dict2]

        if len(matches) == 0:
            l = []
        elif len(matches) == 1:
            available = [i for i in art_dict2[matches[0]] if i not in pred_list]
            l = available[:n]
        elif len(matches) == 2:
            available1 = [i for i in art_dict2[matches[0]] if i not in pred_list]
            available2 = [i for i in art_dict2[matches[1]]
                          if i not in pred_list and i not in available1[:2]]
            l = (available1[:2] + [available2[0]]) if available2 else available1[:2]
        else:
            a1 = art_dict2[matches[0]]
            a2 = art_dict2[matches[1]]
            a3 = art_dict2[matches[2]]
            available1 = [i for i in a1 if i not in pred_list]
            available2 = [i for i in a2 if i not in pred_list and i not in available1[:1]]
            available3 = [i for i in a3 if i not in pred_list and
                          i not in available1[:1] and i not in available2[:1]]
            l = ([available1[0]] if available1 else []) + \
                ([available2[0]] if available2 else []) + \
                ([available3[0]] if available3 else [])
            l = l[:3]

        assn_list.append(l)

    return assn_list


# ===================== 格式化最终结果 =====================


def format_final_results(df_valid_set, df_cust):
    """
    将预测结果格式化为 submission 格式
    """
    N = 12
    df_valid_set = df_valid_set[df_valid_set['rank'] <= N].copy()
    df_pivoted = df_valid_set.pivot_table(
        index='customer_id', columns='rank', values='article_id'
    ).fillna('')
    df_pivoted.columns = list(range(1, N + 1))
    df_pivoted['pred_model_list'] = df_pivoted[list(range(1, N + 1))].apply(
        lambda row: ' '.join(str(v) for v in row.values if v != '').strip(), axis=1
    )
    df_pivoted = df_pivoted[['pred_model_list']].reset_index()

    df_final = df_cust[['customer_id']].merge(df_pivoted, how='left', on='customer_id')
    df_final['pred_model_list'] = df_final['pred_model_list'].fillna('').str.split(' ')
    return df_final


def make_final_predictions(df_final, df_cust, assoc_df, gen_pred_dict):
    """
    生成最终 submission：
    1. 复购预测列表
    2. 关联推荐列表
    3. 冷启动（按年龄分组的通用推荐）
    """
    if not assoc_df.empty:
        df_final['Associations'] = build_assn_list(df_final, assoc_df)

    # 合并年龄分组和通用推荐
    df_final2 = df_final.merge(
        df_cust[['customer_id', 'Age_Bracket']], how='left', on='customer_id'
    ).fillna({'Age_Bracket': 2})
    df_final2 = df_final2.merge(gen_pred_dict, how='left', on='Age_Bracket')

    # 拼接三种来源，取前 12
    final_prediction = []
    for _, row in tqdm(df_final2.iterrows(), total=len(df_final2), desc='Final prediction'):
        repurchases = row['pred_model_list'] if isinstance(row['pred_model_list'], list) else []
        assocs = row.get('Associations', []) or []
        gen = list(row['prediction']) if isinstance(row['prediction'], (list, np.ndarray)) else []

        ans = repurchases + assocs + [i for i in gen
                                      if i not in repurchases and i not in assocs]
        ans = [str(i).zfill(10) for i in ans if i != ''][:12]
        if len(ans) != len(set(ans)) or len(ans) < 12:
            print(f"Warning: customer {row['customer_id']} has {len(ans)} predictions (not 12)")
        final_prediction.append(' '.join(ans))

    df_score = df_final2[['customer_id']].copy()
    df_score['prediction'] = final_prediction
    return df_score


# ===================== 主流程 =====================


def main():
    print("=" * 50)
    print("H&M Repurchase Model Training")
    print("=" * 50)

    # ---- 1. 训练 XGBoost ensemble ----
    print("\n[Step 1] Training XGBoost ensemble ...")
    run_training_pipeline()  # 参数来自 config.py

    # ---- 2. 加载辅助数据 ----
    print("\n[Step 2] Loading auxiliary data ...")
    df_cust = pd.read_csv(f'{PROCESSED_DIR}/customers.csv')
    df_cust['Age_Bracket'] = pd.cut(
        df_cust['age'], [1, 19, 29, 39, 49, 59, 200],
        labels=[1, 2, 3, 4, 5, 6]
    ).fillna(2)

    gen_pred_path = f'{PROCESSED_DIR}/gen_pred_dict.feather'
    if os.path.exists(gen_pred_path):
        gen_pred_dict = pd.read_feather(gen_pred_path)
    else:
        print(f"  Warning: {gen_pred_path} not found, cold-start predictions will be empty")
        gen_pred_dict = pd.DataFrame(columns=['Age_Bracket', 'prediction'])

    assoc_path = f'{PROCESSED_DIR}/association_v2.csv'
    if os.path.exists(assoc_path):
        assoc_df = pd.read_csv(assoc_path)
    else:
        print(f"  Warning: {assoc_path} not found, skipping association step")
        assoc_df = pd.DataFrame()

    # ---- 3. 格式化最终结果（以最后一测试周为例）----
    print("\n[Step 3] Formatting final results ...")
    output_files = [
        f'{PROCESSED_DIR}/Outputs/RepeatFULL_0916_0922.feather',
        f'{PROCESSED_DIR}/Outputs/RepeatFULL_FULL.feather',
    ]
    df_valid_set = None
    for p in output_files:
        if os.path.exists(p):
            df_valid_set = pd.read_feather(p)
            break

    if df_valid_set is None:
        print("  No output files found, skipping formatting step")
        return

    df_final = format_final_results(df_valid_set, df_cust)
    print(f"  Formatted predictions for {len(df_final):,} customers")

    df_score = make_final_predictions(df_final, df_cust, assoc_df, gen_pred_dict)
    df_score.to_csv(f'{PROCESSED_DIR}/submission_repurchase.csv', index=False)
    print(f"  Saved: {PROCESSED_DIR}/submission_repurchase.csv")

    print("\n" + "=" * 50)
    print("Done!")


if __name__ == '__main__':
    main()
