"""
排序模型数据集构建模块

生成候选商品 + 排序特征，供排序模型训练

候选商品来源：
    1. 复购预测 >0.5 的商品
    2. 近 30 天购买过的商品（退货期内）
    3. 关联推荐商品
    4. 冷启动通用推荐（按年龄分组）
    5. 近邻商品（article_id ±N 范围内的商品）

用法：
    python ranker.py
"""

import datetime as dt
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import PROCESSED_DIR, DATA_DIR, ranker_weeks, RANKER_CANDIDATE_PARAMS, date_to_prefix

# ===================== 辅助函数 =====================


def _date_range(date1, date2):
    """日期字符串转文件名前缀（委托给 config）"""
    return date_to_prefix(date1, date2)


# ===================== 候选构建 =====================


def build_options(df_trans, df_cust, df_art,
                  date1, date2,
                  generate_test=True,
                  num_general=12, num_assoc=5, num_neighbors=12,
                  pct_sample=''):
    """
    构建候选商品集合

    参数：
        df_trans: 交易数据
        df_cust: 客户数据（含 Age_Bracket）
        df_art: 商品数据
        date1/date2: 窗口起止日期
        generate_test: 是否生成测试标签
        num_assoc: 每个商品关联推荐数
        num_neighbors: 近邻商品范围（两边各 N 个）
        pct_sample: 采样比例（如 '' 或 '_05'）

    返回：
        DataFrame，含 customer_id, article_id, IsRepeat, IsLast30Days,
        IsAssociation, IsGenPred, IsNeighbor, NumListsAppeared, Response
    """
    df_avail = df_trans.loc[df_trans['t_dat'] < date1].copy()
    df_trans_test = df_trans.loc[
        (df_trans['t_dat'] >= date1) & (df_trans['t_dat'] <= date2),
        ['customer_id', 'article_id']
    ].drop_duplicates()
    curr_arts = df_trans.loc[df_trans['t_dat'] >= '2020-09-08', 'article_id'].unique()

    # ---- 1. 复购预测（从 repurchase_model 输出目录读取）----
    daterange = _date_range(date1, date2)
    repeat_path = f'{PROCESSED_DIR}/Outputs{pct_sample}/RepeatFULL_{daterange}.feather'
    df_repeat = pd.read_feather(repeat_path)
    df_repeat = df_repeat.loc[df_repeat['predict_prob'] >= 0.5].copy()
    df_repeat['article_id'] = df_repeat['article_id'].astype(str).str.zfill(10)
    df_repeat = df_repeat[['customer_id', 'article_id']].drop_duplicates()
    df_repeat['IsRepeat'] = 1

    # ---- 2. 近 30 天购买 ----
    start_30d = dt.datetime.strptime(date1, '%Y-%m-%d') + dt.timedelta(days=-30)
    df_last30days = (
        df_avail.loc[df_avail['t_dat'] >= start_30d, ['customer_id', 'article_id']]
        .drop_duplicates()
    )
    df_last30days['IsLast30Days'] = 1

    # ---- 3. 关联推荐（优先读 parquet，类型安全）----
    parquet_path = f'{PROCESSED_DIR}/association_v2.parquet'
    csv_path = f'{PROCESSED_DIR}/association_v2.csv'
    df_artdict = None
    if os.path.exists(parquet_path):
        df_artdict = pd.read_parquet(parquet_path)
        df_artdict['article_id'] = df_artdict['article_id'].astype(str).str.zfill(10)
    elif os.path.exists(csv_path):
        df_artdict = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

    if df_artdict is not None:
        # 辅助函数：规范化 article_id（去掉 '.0' 后缀并补 0）
        def normalize_article_id(v):
            if not v or v == '' or v == 'nan':
                return None
            return str(v).replace('.0', '').zfill(10)

        # 构建 article -> [assoc articles] 列表（去空值，前 num_assoc 个）
        assoc_cols = [c for c in df_artdict.columns if c != 'article_id']
        df_artdict['assoc_list'] = df_artdict[assoc_cols].apply(
            lambda row: [
                normalize_article_id(v)
                for v in row
                if normalize_article_id(v) is not None
            ][:num_assoc],
            axis=1
        )
        df_artdict['article_id'] = df_artdict['article_id'].apply(normalize_article_id)
        df_artdict = df_artdict[df_artdict['article_id'].notna()]
        art_dict2 = dict(zip(df_artdict['article_id'], df_artdict['assoc_list']))
        # 用 explode 替代 iterrows：每个用户-商品对展开关联列表
        df_last30d_unique = df_last30days[['customer_id', 'article_id']].drop_duplicates()
        df_last30d_unique['assoc_list'] = df_last30d_unique['article_id'].map(art_dict2)
        df_last30d_unique = df_last30d_unique[df_last30d_unique['assoc_list'].notna()]
        df_exploded = df_last30d_unique.explode('assoc_list')
        df_association = df_exploded[['customer_id', 'assoc_list']].rename(
            columns={'assoc_list': 'article_id'}
        ).drop_duplicates()
        df_association['IsAssociation'] = 1
        df_association = df_association[df_association['article_id'].isin(curr_arts)].copy()
    else:
        df_association = pd.DataFrame(columns=['customer_id', 'article_id', 'IsAssociation'])

    # ---- 4. 冷启动通用推荐（原 notebook 实际加入全部 12 个）----
    gen_path = f'{PROCESSED_DIR}/gen_pred_dict.feather'
    if os.path.exists(gen_path):
        gen_pred = pd.read_feather(gen_path)
        gen_pred[list(range(12))] = pd.DataFrame(gen_pred['prediction'].tolist(), index=gen_pred.index)
        gen_pred = gen_pred.drop(columns=['prediction'])
        g2 = gen_pred.melt(id_vars='Age_Bracket', var_name='rank', value_name='article_id')
        # 默认取全部 12 个；保留参数便于显式控制，配置值为 12 时与原 notebook 一致
        if num_general is not None:
            g2 = g2[g2['rank'].astype(int) < int(num_general)]
        g2 = g2[['Age_Bracket', 'article_id']]
        df_gen = df_cust[['customer_id', 'Age_Bracket']].merge(g2, on='Age_Bracket')
        df_gen = df_gen.drop(columns=['Age_Bracket'])
        df_gen['IsGenPred'] = 1
    else:
        df_gen = pd.DataFrame(columns=['customer_id', 'article_id', 'IsGenPred'])

    # ---- 5. 近邻商品（优化：去循环，改一次 merge）----
    df_last30d_uniq = df_last30days[['customer_id', 'article_id']].drop_duplicates()
    df_last30d_uniq['article_num'] = df_last30d_uniq['article_id'].astype('int64')
    # 一次性生成所有偏移量
    offsets = []
    for inc in range(1, num_neighbors + 1):
        for sign in [1, -1]:
            offsets.append(sign * inc)
    # Cross join：用 key 技巧（笛卡尔积）
    df_cart = df_last30d_uniq[['customer_id', 'article_num']].copy()
    df_cart['_key'] = 1
    df_off = pd.DataFrame({'offset': offsets})
    df_off['_key'] = 1
    df_cart = df_cart.merge(df_off, on='_key').drop(columns='_key')
    df_cart['offset_id'] = df_cart['article_num'] + df_cart['offset']
    df_cart['offset_id'] = df_cart['offset_id'].astype(str).str.zfill(10)
    # 一次 merge 过滤有效商品
    df_neighbor = df_cart.merge(
        df_art[['article_id']].assign(offset_id=df_art['article_id']),
        on='offset_id'
    )[['customer_id', 'article_id']].drop_duplicates()
    df_neighbor['IsNeighbor'] = 1
    df_neighbor = df_neighbor[df_neighbor['article_id'].isin(curr_arts)].copy()
    del df_last30d_uniq, df_cart

    # ---- 合并所有候选 ----
    df_full = pd.concat([df_repeat, df_last30days, df_association, df_gen, df_neighbor]).fillna(0)
    df_full = df_full.groupby(['customer_id', 'article_id']).sum().reset_index()
    df_full['NumListsAppeared'] = df_full[
        ['IsRepeat', 'IsAssociation', 'IsGenPred', 'IsLast30Days', 'IsNeighbor']
    ].sum(axis=1)

    # ---- 生成测试标签 ----
    if generate_test:
        # 过滤前召回诊断（覆盖所有候选用户）
        df_trans_test_dedup = df_trans_test.drop_duplicates()
        recall_before = _compute_recall_at_k(df_full, df_trans_test_dedup, k_values=(100, 500, 800))

        df_trans_test['Response'] = 1
        df_full = df_full.merge(df_trans_test, on=['customer_id', 'article_id'], how='left').fillna(0)
        yes_custs = df_full.loc[df_full['Response'] == 1, 'customer_id']
        df_full = df_full.loc[df_full['customer_id'].isin(yes_custs)].copy()

        # 过滤后召回诊断（与过滤前对比，看召回损失）
        recall_after = _compute_recall_at_k(df_full, df_trans_test_dedup, k_values=(100, 500, 800))
        # 通过返回值传递（附加在 df_full 上作为属性）
        df_full.attrs['_recall_before'] = recall_before
        df_full.attrs['_recall_after'] = recall_after

    return df_full


# ===================== 特征构建 =====================


def get_general_pred(dfx):
    """计算商品热度系数"""
    df_build = dfx.copy()
    last_ts = df_build['t_dat'].max()
    last_day = last_ts.strftime('%Y-%m-%d')
    df_build['subdays'] = (last_ts - df_build['t_dat'])
    df_build['temp'] = df_build['subdays'].dt.floor('7D')
    df_build['ldbw'] = last_ts - df_build['temp']
    del df_build['subdays']
    del df_build['temp']
    weekly_sales = (
        df_build.drop('customer_id', axis=1)
        .groupby(['ldbw', 'article_id'])
        .count()
        .reset_index()
    )
    weekly_sales = weekly_sales.rename(columns={'t_dat': 'count'})
    weekly_sales = weekly_sales[['ldbw', 'article_id', 'count']].copy()
    df_build = df_build.merge(weekly_sales, on=['ldbw', 'article_id'])
    weekly_sales = weekly_sales.reset_index().set_index('article_id')
    df = df_build.merge(
        weekly_sales.loc[weekly_sales['ldbw'] == last_day, ['count']],
        on='article_id', suffixes=('', '_targ')
    )
    df['count_targ'].fillna(0, inplace=True)
    df['quotient'] = df['count_targ'] / df['count']
    target_sales = df.drop('customer_id', axis=1).groupby('article_id')['quotient'].sum()
    return target_sales


def build_full_dataset(df_full, df_trans, df_cust, df_art, date1, date2):
    """
    给候选集合 df_full 附加排序特征

    返回含所有排序特征的 DataFrame
    """
    df_avail = df_trans.loc[df_trans['t_dat'] < date1].copy()
    df_unique = df_avail.groupby(
        ['customer_id', 'article_id', 't_dat']
    ).agg({'price': 'mean'}).reset_index()
    df_lastpurchase = df_avail.groupby(
        ['customer_id', 'article_id']
    ).agg({'t_dat': 'max'}).reset_index()

    # ---- Step 1: 购买天数 ----
    df_num_times = df_avail.groupby(
        ['customer_id', 'article_id']
    ).agg({'t_dat': 'nunique'}).reset_index().rename(
        columns={'t_dat': 'UniqueDaysCustBoughtArt'}
    )
    df_full = df_full.merge(df_num_times, on=['customer_id', 'article_id'], how='left').fillna(0)

    # ---- Step 2: 距上次购买天数 ----
    df_full['thres'] = pd.to_datetime(date1)
    df_full = df_full.merge(df_lastpurchase, on=['customer_id', 'article_id'], how='left')
    df_full['DaysSinceCustLastPurchasedArt'] = (
        (df_full['thres'] - df_full['t_dat']).dt.days
    ).fillna(9999)
    del df_full['thres']
    del df_full['t_dat']

    # ---- Step 3: 年龄 ----
    df_full = df_full.merge(df_cust[['customer_id', 'age']], on='customer_id', how='left')
    df_full['age'] = df_full['age'].fillna(32)

    # ---- Step 4: 距商品销售峰值周数 ----
    test_week = dt.datetime.strptime(date1, '%Y-%m-%d').isocalendar()[1]
    df_avail['weekNum'] = df_avail['t_dat'].dt.isocalendar().week
    df_week_count = df_avail.groupby(['article_id', 'weekNum']).size().reset_index()
    df_week_count['rank'] = df_week_count.groupby('article_id')[0].rank('first', ascending=False)
    df_week_count = df_week_count.loc[df_week_count['rank'] == 1, ['article_id', 'weekNum']]
    df_full = df_full.merge(df_week_count, on='article_id', how='left')
    df_full['TestWeekNum'] = test_week
    df_full['Try1'] = (df_full['weekNum'] - df_full['TestWeekNum']).abs()
    df_full['Try2'] = (52 + df_full['weekNum'] - df_full['TestWeekNum']).abs()
    df_full['WeeksFromPeak'] = df_full[['Try1', 'Try2']].min(axis=1)
    del df_full['weekNum'], df_full['TestWeekNum'], df_full['Try1'], df_full['Try2']

    # ---- Step 5: 当周折扣率 ----
    week_before_start = dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=7)
    week_before_end = dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=1)
    df_mean_price = df_avail.loc[df_avail['t_dat'] <= week_before_end].groupby('article_id').agg({'price': 'mean'})
    train_purchases = df_avail.loc[
        (df_avail['t_dat'] <= week_before_end) & (df_avail['t_dat'] >= week_before_start)
    ].groupby('article_id').agg({'price': 'mean'})
    train_purchases = train_purchases.merge(df_mean_price, left_index=True, right_index=True)
    train_purchases['PriceLastWeekVsMean'] = train_purchases['price_x'] / train_purchases['price_y']
    train_purchases = train_purchases[['PriceLastWeekVsMean']].reset_index()
    df_full = df_full.merge(train_purchases, on='article_id', how='left').fillna(1)

    sale_behavior = df_avail.merge(df_mean_price, on='article_id', suffixes=('', '_mean'))
    sale_behavior['BoughtOnSale'] = (sale_behavior['price'] < sale_behavior['price_mean']).astype(int)
    sale_behavior = sale_behavior.groupby('customer_id').agg(
        {'BoughtOnSale': ['count', 'sum']}
    ).reset_index()
    sale_behavior.columns = ['customer_id', 'num_purchases', 'num_sale_purchases']
    sale_behavior['CustomerPropensityToBuySales'] = (
        sale_behavior['num_sale_purchases'] / sale_behavior['num_purchases']
    )
    df_full = df_full.merge(
        sale_behavior[['customer_id', 'CustomerPropensityToBuySales']],
        on='customer_id', how='left'
    ).fillna(0)
    df_full['ArtCustSalePropensity'] = np.where(
        df_full['PriceLastWeekVsMean'] < 1,
        df_full['CustomerPropensityToBuySales'], 0
    )
    del df_mean_price, train_purchases, sale_behavior

    # ---- Step 6: 2 周前折扣率 ----
    week_before_start2 = dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=14)
    week_before_end2 = dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=8)
    df_mean_price = df_avail.loc[df_avail['t_dat'] <= week_before_end2].groupby('article_id').agg({'price': 'mean'})
    train_purchases = df_avail.loc[
        (df_avail['t_dat'] <= week_before_end2) & (df_avail['t_dat'] >= week_before_start2)
    ].groupby('article_id').agg({'price': 'mean'})
    train_purchases = train_purchases.merge(df_mean_price, left_index=True, right_index=True)
    train_purchases['Price2WeeksAgoVsMean'] = train_purchases['price_x'] / train_purchases['price_y']
    train_purchases = train_purchases[['Price2WeeksAgoVsMean']].reset_index()
    df_full = df_full.merge(train_purchases, on='article_id', how='left').fillna(1)
    del df_mean_price, train_purchases

    # ---- Step 7: 上月折扣率 ----
    week_before_start3 = dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=30)
    week_before_end3 = dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=8)
    df_mean_price = df_avail.loc[df_avail['t_dat'] <= week_before_end3].groupby('article_id').agg({'price': 'mean'})
    train_purchases = df_avail.loc[
        (df_avail['t_dat'] <= week_before_end3) & (df_avail['t_dat'] >= week_before_start3)
    ].groupby('article_id').agg({'price': 'mean'})
    train_purchases = train_purchases.merge(df_mean_price, left_index=True, right_index=True)
    train_purchases['PriceLastMonthVsMean'] = train_purchases['price_x'] / train_purchases['price_y']
    train_purchases = train_purchases[['PriceLastMonthVsMean']].reset_index()
    df_full = df_full.merge(train_purchases, on='article_id', how='left').fillna(1)
    del df_mean_price, train_purchases

    # ---- Step 8: 客户性别/年龄购买偏好 ----
    df_avail = df_avail.merge(
        df_art[['article_id', 'Gender_Category', 'Age_Category']],
        on='article_id'
    ).rename(columns={'Gender_Category': 'ArtGender', 'Age_Category': 'ArtAge'})
    df_avail['Purchase'] = 1

    # 性别偏好
    df_pivot = df_avail.pivot_table(
        index='customer_id', columns='ArtGender', values='Purchase', aggfunc='sum', fill_value=0
    ).reset_index()
    df_pivot['Total'] = df_pivot[['F', 'M', 'U']].sum(axis=1)
    df_pivot['F'] = df_pivot['F'] / df_pivot['Total']
    df_pivot['M'] = df_pivot['M'] / df_pivot['Total']
    df_full = df_full.merge(df_art[['article_id', 'Gender_Category', 'Age_Category']], on='article_id', how='left')
    df_full = df_full.merge(df_pivot[['customer_id', 'F', 'M']], on='customer_id', how='left')
    df_full['GenderPropensity'] = np.where(
        df_full['Gender_Category'] == 'U', 0.5,
        np.where(df_full['Gender_Category'] == 'F', df_full['F'], df_full['M'])
    )
    del df_full['F'], df_full['M'], df_full['Gender_Category']

    # 年龄偏好
    df_pivot = df_avail.pivot_table(
        index='customer_id', columns='ArtAge', values='Purchase', aggfunc='sum', fill_value=0
    ).reset_index()
    df_pivot['Total'] = df_pivot[['Adult', 'Kids', 'YA']].sum(axis=1)
    df_pivot['Adult'] = df_pivot['Adult'] / df_pivot['Total']
    df_pivot['Kids'] = df_pivot['Kids'] / df_pivot['Total']
    df_pivot['YA'] = df_pivot['YA'] / df_pivot['Total']
    df_full = df_full.merge(df_pivot[['customer_id', 'Adult', 'Kids', 'YA']], on='customer_id', how='left')
    df_full['AgePropensity'] = np.where(
        df_full['Age_Category'] == 'Adult', df_full['Adult'],
        np.where(df_full['Age_Category'] == 'YA', df_full['YA'], df_full['Kids'])
    )
    del df_full['Adult'], df_full['YA'], df_full['Kids'], df_full['Age_Category']
    del df_pivot

    # ---- Step 9: 销售季节性 ----
    df_total = df_avail.groupby('article_id').size().reset_index().rename(columns={0: 'OverallSales'})
    curr_week = dt.datetime.strptime(date1, '%Y-%m-%d').isocalendar()[1]
    df_avail['weekNum'] = df_avail['t_dat'].dt.isocalendar().week
    df_curr_week = df_avail.loc[
        df_avail['weekNum'].isin([curr_week, (curr_week + 1) % 52, (curr_week - 1) % 52])
    ].groupby('article_id').size().reset_index().rename(columns={0: 'TimeFrameSales'})
    df_total = df_total.merge(df_curr_week, on='article_id', how='left').fillna(0)
    df_total['PctTimeFrame'] = df_total['TimeFrameSales'] / df_total['OverallSales']
    df_full = df_full.merge(df_total[['article_id', 'PctTimeFrame']], on='article_id', how='left').fillna(1 / 52)
    del df_total, df_curr_week

    # ---- Step 10: 各分组上周热度 ----
    for section in ['garment_group_no', 'product_type_no', 'section_no']:
        df_transart = df_avail.merge(df_art[['article_id', section]], on='article_id', how='left')
        df_overall = df_transart.groupby(section).size().reset_index().rename(columns={0: 'OverallGroupSales'})
        df_last_wk = df_transart.loc[
            df_transart['t_dat'] >= (dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=7))
        ].groupby(section).size().reset_index().rename(columns={0: 'LastWkGroupSales'})
        df_overall = df_overall.merge(df_last_wk, on=section, how='left').fillna(0)
        total_days = (dt.datetime.strptime(date1, '%Y-%m-%d') - dt.datetime(2018, 9, 23)).days / 7
        df_overall['OverallGroupSalesPerWeek'] = df_overall['OverallGroupSales'] / total_days
        df_overall[section + 'PopularityLastWeek'] = (
            df_overall['LastWkGroupSales'] / df_overall['OverallGroupSalesPerWeek']
        )
        df_full = df_full.merge(df_art[['article_id', section]], on='article_id', how='left')
        df_full = df_full.merge(
            df_overall[[section, section + 'PopularityLastWeek']],
            on=section, how='left'
        )
        del df_full[section], df_transart, df_overall

    # ---- Step 11+12: 客户/商品复购率（合并一次 groupby 算出两层聚合）----
    # 一次 groupby算出每对 customer_id+article_id 的购买次数，
    # 再分别按 customer 和 article 汇总，避免对 df_unique 做两次全量扫描
    df_cust_art_count = df_unique.groupby(['customer_id', 'article_id']).size().reset_index(name='n')
    # 客户维度
    df_returns = df_cust_art_count.groupby('customer_id').agg(
        num_articles=('n', 'sum'), num_unique=('article_id', 'nunique')
    ).reset_index()
    df_returns['RepurchaseFactor_cust'] = df_returns['num_articles'] / df_returns['num_unique']
    df_full = df_full.merge(df_returns[['customer_id', 'RepurchaseFactor_cust']], on='customer_id', how='left').fillna(1)
    # 商品维度
    df_art_rep = df_cust_art_count.groupby('article_id').agg(
        num_cust=('n', 'sum'), num_unique=('customer_id', 'nunique')
    ).reset_index()
    df_art_rep['RepurchaseFactor_art'] = df_art_rep['num_cust'] / df_art_rep['num_unique']
    df_full = df_full.merge(df_art_rep[['article_id', 'RepurchaseFactor_art']], on='article_id', how='left').fillna(1)
    del df_cust_art_count, df_returns, df_art_rep

    # ---- Step 13: 购买者中位年龄 ----
    df_lastpurchase = df_lastpurchase.merge(df_cust[['customer_id', 'age']], on='customer_id', how='left').fillna(32)
    df_midage = df_lastpurchase.groupby('article_id').agg({'age': 'median'}).reset_index().rename(columns={'age': 'MedianAge'})
    df_full = df_full.merge(df_midage, on='article_id', how='left').fillna(32)
    df_full['YearsFromMedianAge'] = df_full['age'] - df_full['MedianAge']
    del df_midage, df_lastpurchase

    # ---- Step 14: 商品销售天数 ----
    df_sold = df_avail.groupby('article_id').agg({'t_dat': ['min', 'max']}).reset_index()
    df_sold.columns = ['article_id', 'FirstSold', 'LastSold']
    df_sold['DaysSinceFirstSold'] = (dt.datetime.strptime(date1, '%Y-%m-%d') - df_sold['FirstSold']).dt.days
    df_sold['DaysSinceLastSold'] = (dt.datetime.strptime(date1, '%Y-%m-%d') - df_sold['LastSold']).dt.days
    df_full = df_full.merge(df_sold[['article_id', 'DaysSinceFirstSold', 'DaysSinceLastSold']], on='article_id', how='left').fillna(0)
    del df_sold

    # ---- Step 15: 价格特征 ----
    df_avg_price = df_avail.groupby('article_id').agg({'price': 'mean'}).reset_index().rename(
        columns={'price': 'AverageSalePriceOverall'}
    )
    df_full = df_full.merge(df_avg_price, on='article_id', how='left')
    df_avg_price_last = df_avail.loc[
        df_avail['t_dat'] >= week_before_start
    ].groupby('article_id').agg({'price': 'mean'}).reset_index().rename(columns={'price': 'AverageSalePriceLastWk'})
    df_full = df_full.merge(df_avg_price_last, on='article_id', how='left')
    df_full['AverageSalePriceLastWk'] = np.where(
        df_full['AverageSalePriceLastWk'].isna(),
        df_full['AverageSalePriceOverall'],
        df_full['AverageSalePriceLastWk']
    )
    del df_avg_price, df_avg_price_last

    df_avg_cust = df_avail.groupby('customer_id').agg({'price': ['mean', 'std']}).reset_index()
    df_avg_cust.columns = ['customer_id', 'CustPurchasePriceAvg', 'CustPurchasePriceStd']
    df_full = df_full.merge(df_avg_cust, on='customer_id', how='left')
    df_full['PriceOverallStdFromCustomerMean'] = (
        (df_full['AverageSalePriceOverall'] - df_full['CustPurchasePriceAvg']) /
        df_full['CustPurchasePriceStd']
    ).fillna(0).replace({np.inf: 0, -np.inf: 0})
    df_full['PriceLastWkStdFromCustomerMean'] = (
        (df_full['AverageSalePriceLastWk'] - df_full['CustPurchasePriceAvg']) /
        df_full['CustPurchasePriceStd']
    ).fillna(0).replace({np.inf: 0, -np.inf: 0})
    del df_full['CustPurchasePriceAvg'], df_full['CustPurchasePriceStd'], df_avg_cust

    # ---- Step 16: 周/月销量比 ----
    df_avail['year'] = df_avail['t_dat'].dt.year
    df_avail['week'] = df_avail['t_dat'].dt.isocalendar().week
    num_weeks = (dt.datetime.strptime(date1, '%Y-%m-%d') - dt.datetime(2018, 9, 23)).days / 7
    df_weekly = df_avail.groupby(['article_id', 'year', 'week']).size().reset_index().rename(columns={0: 'count'})

    df_weeklymax = df_weekly.groupby('article_id').agg({'count': 'max'})
    df_currweek = df_weekly.loc[
        (df_weekly['year'] == 2020) &
        (df_weekly['week'] == dt.datetime.strptime(date1, '%Y-%m-%d').isocalendar()[1]),
        ['article_id', 'count']
    ]
    df_weeklymax = df_weeklymax.merge(df_currweek, on='article_id', suffixes=('_Top', '_Curr')).fillna(0)
    df_weeklymax['PctOfPeakWeeklySales'] = df_weeklymax['count_Curr'] / df_weeklymax['count_Top']
    df_full = df_full.merge(df_weeklymax[['article_id', 'PctOfPeakWeeklySales']], on='article_id', how='left').fillna(0)
    del df_currweek, df_weeklymax

    df_avg = df_weekly.groupby('article_id').agg({'count': 'sum'}).reset_index()
    df_avg.columns = ['article_id', 'PurchaseRatePerWeek']
    df_avg['PurchaseRatePerWeek'] = df_avg['PurchaseRatePerWeek'] / num_weeks
    df_full = df_full.merge(df_avg, on='article_id', how='left').fillna(0)
    del df_weekly, df_avg

    df_last_week = df_avail.loc[
        df_avail['t_dat'] >= (dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=7))
    ].groupby('article_id').size().reset_index().rename(columns={0: 'PurchaseRateLastWeek'})
    df_full = df_full.merge(df_last_week, on='article_id', how='left').fillna(0)
    df_full['LastWeekPopularity'] = np.where(
        df_full['PurchaseRatePerWeek'] == 0, 0,
        df_full['PurchaseRateLastWeek'] / df_full['PurchaseRatePerWeek']
    )
    del df_last_week

    df_last_month = df_avail.loc[
        df_avail['t_dat'] >= (dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=28))
    ].groupby('article_id').size().reset_index().rename(columns={0: 'PurchaseRateLastMonth'})
    df_last_month['PurchaseRateLastMonth'] = df_last_month['PurchaseRateLastMonth'] / 4
    df_full = df_full.merge(df_last_month, on='article_id', how='left').fillna(0)
    df_full['LastMonthPopularity'] = np.where(
        df_full['PurchaseRatePerWeek'] == 0, 0,
        df_full['PurchaseRateLastMonth'] / df_full['PurchaseRatePerWeek']
    )
    del df_last_month

    # ---- Step 17: 线上/线下偏好相似度 ----
    df_avail['purchase'] = 1
    df_cust_online = df_avail.pivot_table(
        columns='sales_channel_id', index='customer_id', values='purchase', aggfunc='sum', fill_value=0
    ).reset_index()
    df_art_online = df_avail.pivot_table(
        columns='sales_channel_id', index='article_id', values='purchase', aggfunc='sum', fill_value=0
    ).reset_index()
    del df_avail['purchase']

    df_cust_online['PctCustInStore'] = df_cust_online[1] / (df_cust_online[1] + df_cust_online[2])
    df_cust_online['PctCustOnline'] = 1 - df_cust_online['PctCustInStore']
    df_cust_online.columns = ['customer_id', 'NumStore', 'NumOnline', 'PctCustInStore', 'PctCustOnline']
    df_art_online['PctArtInStore'] = df_art_online[1] / (df_art_online[1] + df_art_online[2])
    df_art_online['PctArtOnline'] = 1 - df_art_online['PctArtInStore']
    df_art_online.columns = ['article_id', 'NumStore', 'NumOnline', 'PctArtInStore', 'PctArtOnline']

    df_full = df_full.merge(df_cust_online[['customer_id', 'PctCustInStore', 'PctCustOnline']], on='customer_id', how='left').fillna(0)
    df_full = df_full.merge(df_art_online[['article_id', 'PctArtInStore', 'PctArtOnline']], on='article_id', how='left').fillna(0)
    df_full['SalesChannelSimilarity'] = (
        df_full['PctCustInStore'] * df_full['PctArtInStore'] +
        df_full['PctCustOnline'] * df_full['PctArtOnline']
    )
    del df_full['PctCustInStore'], df_full['PctArtInStore'], df_full['PctCustOnline'], df_full['PctArtOnline']
    del df_cust_online, df_art_online

    # ---- Step 18: 热度系数 ----
    df_pop = pd.DataFrame(get_general_pred(df_avail)).reset_index()
    df_pop.columns = ['article_id', 'popularity_quotient']
    df_full = df_full.merge(df_pop, on='article_id', how='left').fillna(0)
    del df_pop

    # ---- Step 19: 商品元数据相似度 ----
    df_dummies = pd.get_dummies(
        df_art[['product_group_name', 'perceived_colour_value_name', 'color', 'index_code', 'garment_group_name']]
    )
    df_dummies.index = df_art['article_id']
    df_dummies = df_dummies[[
        i for i in df_dummies.columns
        if 'Unknown' not in i and 'Undefined' not in i and 'undefined' not in i
    ]]
    df_dummies = df_dummies.loc[:, df_dummies.sum() > 500].reset_index()

    df_trans_dummy = df_avail[['customer_id', 'article_id']].drop_duplicates().merge(df_dummies, on='article_id')
    del df_dummies

    df_groups = df_trans_dummy.groupby('customer_id').sum(numeric_only=True).reset_index()
    df_num_purchases = pd.DataFrame(
        df_trans_dummy.groupby('customer_id').size()
    ).rename(columns={0: 'num_purchases'}).reset_index()
    df_groups = df_groups.merge(df_num_purchases, on='customer_id')
    del df_num_purchases

    for col in [i for i in df_groups.columns if i not in ['customer_id', 'num_purchases']]:
        df_groups[col] = df_groups[col] / df_groups['num_purchases']
    del df_groups['num_purchases']

    df_trans_full = df_trans_dummy.merge(df_groups, on='customer_id', suffixes=('', '_cust'))
    df_trans_join = df_trans_full[['customer_id', 'article_id']].copy()
    del df_trans_dummy, df_groups

    for col_type in ['product_group_name', 'perceived_colour_value_name', 'color', 'index_code', 'garment_group_name']:
        df_trans_join[col_type + '_similarity'] = 0
        for col in [j for j in df_trans_full.columns
                    if j[:len(col_type)] == col_type and j[-5:] != '_cust']:
            df_trans_join[col_type + '_similarity'] += (
                df_trans_full[col] * df_trans_full[col + '_cust']
            )
    df_trans_join['overall_metadata_similarity'] = df_trans_join.iloc[:, 2:].sum(axis=1)
    del df_trans_full
    df_full = df_full.merge(df_trans_join, on=['customer_id', 'article_id'], how='left').fillna(0)
    del df_trans_join

    return df_full


# ===================== 召回诊断 =====================


def _compute_recall_at_k(df_full, df_trans_test, k_values=(100, 500, 800)):
    """
    计算候选池对测试集用户的召回率

    参数：
        df_full: build_options() 输出的候选 DataFrame（含 customer_id, article_id）
        df_trans_test: 真实购买（date1-date2 期间）
        k_values: 取 top-K 候选时计算的 K 值元组

    返回：
        dict {k: recall_float}
    """
    # 只对测试集用户计算（避免过滤掉的用户干扰）
    test_custs = df_trans_test['customer_id'].unique()
    df_full_custs = df_full[df_full['customer_id'].isin(test_custs)]

    results = {}
    for k in k_values:
        # 取每个用户前 k 个候选（按 NumListsAppeared 倒排，即出现列表数越多越优先）
        df_topk = (
            df_full_custs.sort_values('NumListsAppeared', ascending=False)
            .groupby('customer_id')
            .head(k)
        )
        # 命中的真实购买
        hit = df_topk.merge(df_trans_test, on=['customer_id', 'article_id'])
        recall = hit['customer_id'].nunique() / len(test_custs) if len(test_custs) > 0 else 0
        results[k] = recall
    return results


# ===================== 主流程 =====================


def main():
    print("=" * 50)
    print("H&M Ranker Dataset Build")
    print("=" * 50)

    # ---- 加载数据 ----
    print("\n[1/3] Loading data ...")
    df_art = pd.read_parquet(f'{PROCESSED_DIR}/articles.parquet')
    df_cust = pd.read_parquet(f'{PROCESSED_DIR}/customers.parquet')
    df_trans = pd.read_parquet(f'{PROCESSED_DIR}/transactions.parquet')

    df_art['article_id'] = df_art['article_id'].astype(str).str.zfill(10)
    df_art['detail_desc'] = df_art['detail_desc'].astype(str)
    df_trans['article_id'] = df_trans['article_id'].astype(str).str.zfill(10)
    df_trans['t_dat'] = pd.to_datetime(df_trans['t_dat'])
    df_cust['Age_Bracket'] = pd.cut(
        df_cust['age'], [1, 19, 29, 39, 49, 59, 200],
        labels=[1, 2, 3, 4, 5, 6]
    ).fillna(2)

    print(f"  articles: {len(df_art):,}, customers: {len(df_cust):,}, transactions: {len(df_trans):,}")

    # ---- 周列表（来自 config）----
    full_train_months = ranker_weeks

    # ---- 构建每周期排序数据集 ----
    print("\n[2/3] Building ranker datasets ...")
    output_dir = f'{PROCESSED_DIR}/Full_Test'
    os.makedirs(output_dir, exist_ok=True)

    start = dt.datetime.now()
    for dates in full_train_months:
        gt = dates[0] != '2020-09-23'
        date_range = _date_range(dates[0], dates[1])
        print(f"\n{dates} ({date_range}) | {dt.datetime.now() - start}")

        df_full = build_options(
            df_trans, df_cust, df_art,
            dates[0], dates[1],
            generate_test=gt,
            **RANKER_CANDIDATE_PARAMS
        )
        print(f"  Candidates: {len(df_full):,}")

        # ---- 召回诊断（过滤前 + 过滤后）----
        if gt:
            r_before = df_full.attrs.get('_recall_before', {})
            r_after = df_full.attrs.get('_recall_after', {})
            print(f"  Recall(before filter) @100: {r_before.get(100, 0):.4f} | @500: {r_before.get(500, 0):.4f} | @800: {r_before.get(800, 0):.4f}")
            print(f"  Recall(after filter)  @100: {r_after.get(100, 0):.4f} | @500: {r_after.get(500, 0):.4f} | @800: {r_after.get(800, 0):.4f}")

        df_train = build_full_dataset(
            df_full, df_trans, df_cust, df_art, dates[0], dates[1]
        )
        df_train.to_feather(f'{output_dir}/Repurchase_{date_range}_yes.feather')
        print(f"  Saved: {output_dir}/Repurchase_{date_range}_yes.feather ({len(df_train):,} rows)")
        del df_full, df_train

    print("\n[3/3] Done!")
    print("=" * 50)


if __name__ == '__main__':
    main()
