"""
复购数据集构建模块
生成每周的复购标签数据集（用于训练复购预测模型）
"""

import datetime as dt
import os

import numpy as np
import pandas as pd
from tqdm import tqdm
from config import PROCESSED_DIR, repurchase_weeks

# ===================== 性能开关 =====================
# FAST_MODE=True：跳过 Step 12（PCA）和 Step 13（元数据相似度），大幅提速
# 注意：FAST_MODE=False 恢复与原始 notebook 完全一致的特征集
FAST_MODE = False


def load_data(sample=''):
    """
    加载原始数据（已处理好的版本）
    sample: '' 使用全量, '_05' 使用 5% 采样

    使用 Polars 读取，转换回 pandas 供其他函数使用
    """
    import polars as pl

    # Polars 读取 parquet（比 CSV 快 5-10x）
    df_trans = pl.read_parquet(f'{PROCESSED_DIR}/transactions.parquet')
    df_art = pl.read_parquet(f'{PROCESSED_DIR}/articles.parquet')
    df_cust = pl.read_parquet(f'{PROCESSED_DIR}/customers.parquet')

    # 修复格式
    # t_dat 在 parquet 里可能是 Datetime（已转换）、Date 或 str（直接从 CSV 读 parquet 时）
    # Datetime/Date 类型直接 cast 到 Date，str 类型才走 str.to_date()
    t_dat_dtype = df_trans['t_dat'].dtype
    if t_dat_dtype == pl.Datetime or t_dat_dtype == pl.Date:
        df_trans = df_trans.with_columns(pl.col('t_dat').cast(pl.Date))
    else:
        df_trans = df_trans.with_columns(pl.col('t_dat').str.to_date())
    df_trans = df_trans.with_columns(
        pl.col('article_id').cast(pl.Utf8).str.zfill(10)
    )
    df_art = df_art.with_columns(
        pl.col('article_id').cast(pl.Utf8).str.zfill(10),
        pl.col('detail_desc').cast(pl.Utf8)
    )

    # 客户年龄分组（polars cut 不支持 int labels，用 pandas 做再转回）
    df_cust = df_cust.to_pandas()
    df_cust['Age_Bracket'] = pd.cut(
        df_cust['age'], [1, 19, 29, 39, 49, 59, 200],
        labels=[1, 2, 3, 4, 5, 6]
    ).fillna(2)
    df_cust = pl.DataFrame(df_cust)

    # 商品颜色归类
    color_map = {
        'Blue': ['Blue', 'Turquoise', 'Bluish Green'],
        'Green': ['Green', 'Yellowish Green', 'Khaki green'],
        'Brown': ['Brown', 'Beige', 'Mole'],
        'Grey': ['Grey', 'Metal'],
    }
    all_blue = color_map['Blue']
    all_green = color_map['Green']
    all_brown = color_map['Brown']
    all_grey = color_map['Grey']

    df_art = df_art.with_columns(
        pl.when(pl.col('perceived_colour_master_name').is_in(all_blue)).then(pl.lit('Blue'))
        .when(pl.col('perceived_colour_master_name').is_in(all_green)).then(pl.lit('Green'))
        .when(pl.col('perceived_colour_master_name').is_in(all_brown)).then(pl.lit('Brown'))
        .when(pl.col('perceived_colour_master_name').is_in(all_grey)).then(pl.lit('Grey'))
        .otherwise(pl.col('perceived_colour_master_name'))
        .alias('color')
    )

    # 转 pandas（后续函数依赖 pandas）
    return df_art.to_pandas(), df_cust.to_pandas(), df_trans.to_pandas()


# ===================== 核心函数 =====================


def get_general_pred(dfx):
    """
    计算商品的通用热度和目标周转化率

    返回每个 article_id 的 popularity_quotient
    """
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

    df_build = pd.merge(df_build, weekly_sales, on=['ldbw', 'article_id'])
    weekly_sales = weekly_sales.reset_index().set_index('article_id')

    df = pd.merge(
        df_build,
        weekly_sales.loc[weekly_sales['ldbw'] == last_day, ['count']],
        on='article_id', suffixes=('', '_targ')
    )

    df['count_targ'].fillna(0, inplace=True)
    df['quotient'] = df['count_targ'] / df['count']

    target_sales = df.drop('customer_id', axis=1).groupby('article_id')['quotient'].sum()

    return target_sales


def build_dataset(df_trans, df_cust, df_art, date1, date2, generate_test=True,
                  pca_df=None, article_dummies=None):
    """
    构建单周复购数据集

    参数：
        df_trans: 交易数据
        df_cust: 客户数据
        df_art: 商品数据
        date1: 窗口起始日期（如 '2020-09-02'）
        date2: 窗口结束日期（如 '2020-09-08'）
        generate_test: 是否生成测试标签（最后一周期望为 False）
        pca_df: 预加载的 PCA DataFrame（可选，避免每周重复读 CSV）
        article_dummies: 预计算的 article dummy 表（可选，避免每周重复 get_dummies）

    返回：
        DataFrame，包含复购特征和标签
    """

    # ---- 预处理可用数据 ----
    df_avail = df_trans.loc[df_trans['t_dat'] < date1].copy()
    df_unique = df_avail.groupby(
        ['customer_id', 'article_id', 't_dat']
    ).agg({'price': 'mean'}).reset_index()
    df_lastpurchase = df_avail.groupby(
        ['customer_id', 'article_id']
    ).agg({'t_dat': 'max'}).reset_index()
    df_baseline = df_avail.groupby(
        ['customer_id', 'article_id']
    ).agg({'t_dat': 'max'}).reset_index()

    # ---- Step 1: 标签 ----
    if generate_test:
        df_test = (
            df_trans.loc[
                (df_trans['t_dat'] >= date1) & (df_trans['t_dat'] <= date2),
                ['customer_id', 'article_id']
            ]
            .copy()
            .drop_duplicates()
        )
        df_test['Response'] = 1
        df_baseline = pd.merge(df_baseline, df_test, how='left', on=['customer_id', 'article_id']).fillna(0)

    # ---- Step 2: 距离上次购买天数 ----
    df_baseline['thres'] = pd.to_datetime(date1)
    df_baseline['DaysSinceLastPurchased'] = (df_baseline['thres'] - df_baseline['t_dat']).dt.days
    del df_baseline['thres']

    # ---- Step 3: 购买次数 ----
    df_num_times = df_avail.groupby(
        ['customer_id', 'article_id']
    ).size().reset_index().rename(columns={0: 'NumTimesCustPurchasedArt'})
    df_baseline = pd.merge(df_baseline, df_num_times, how='left', on=['customer_id', 'article_id']).fillna(0)
    del df_num_times

    # ---- Step 4: 客户复购率 ----
    df_returns = df_unique.groupby('customer_id').agg(
        {'article_id': ['count', 'nunique']}
    ).reset_index()
    df_returns.columns = ['customer_id', 'num_articles', 'num_unique']
    df_returns['RepurchaseFactor_cust'] = df_returns['num_articles'] / df_returns['num_unique']
    df_baseline = pd.merge(
        df_baseline, df_returns[['customer_id', 'RepurchaseFactor_cust']],
        how='left', on='customer_id'
    ).fillna(1)

    # ---- Step 5: 商品销售天数 ----
    df_sold = df_avail.groupby('article_id').agg({'t_dat': ['min', 'max']}).reset_index()
    df_sold.columns = ['article_id', 'FirstSold', 'LastSold']
    df_sold['DaysSinceFirstSold'] = (
        dt.datetime.strptime(date1, '%Y-%m-%d') - df_sold['FirstSold']
    ).dt.days
    df_sold['DaysSinceLastSold'] = (
        dt.datetime.strptime(date1, '%Y-%m-%d') - df_sold['LastSold']
    ).dt.days
    df_baseline = pd.merge(
        df_baseline, df_sold[['article_id', 'DaysSinceFirstSold', 'DaysSinceLastSold']],
        how='left', on='article_id'
    ).fillna(0)
    del df_sold

    # ---- Step 6: 商品复购率 ----
    df_art_rep = df_unique.groupby('article_id').agg(
        {'customer_id': ['count', 'nunique']}
    ).reset_index()
    df_art_rep.columns = ['article_id', 'num_cust', 'num_unique']
    df_art_rep['RepurchaseFactor_art'] = df_art_rep['num_cust'] / df_art_rep['num_unique']
    df_baseline = pd.merge(
        df_baseline, df_art_rep[['article_id', 'RepurchaseFactor_art']],
        how='left', on='article_id'
    ).fillna(1)

    # ---- Step 7: 年龄 + 商品购买者中位年龄 ----
    df_baseline = pd.merge(df_baseline, df_cust[['customer_id', 'age']], how='left', on='customer_id')
    df_baseline['age'] = df_baseline['age'].fillna(32)

    df_lastpurchase = pd.merge(df_lastpurchase, df_cust[['customer_id', 'age']], how='left', on='customer_id').fillna(32)
    df_midage = df_lastpurchase.groupby('article_id').agg({'age': 'median'}).reset_index().rename(columns={'age': 'MedianAge'})
    df_baseline = pd.merge(df_baseline, df_midage, how='left', on='article_id').fillna(32)
    df_baseline['YearsFromMedianAge'] = df_baseline['age'] - df_baseline['MedianAge']
    del df_midage
    del df_lastpurchase

    # ---- Step 8: 距商品销售峰值周数 ----
    test_week = dt.datetime.strptime(date1, '%Y-%m-%d').isocalendar()[1]
    df_avail['weekNum'] = df_avail['t_dat'].dt.isocalendar().week
    df_week_count = df_avail.groupby(['article_id', 'weekNum']).size().reset_index()
    df_week_count['rank'] = df_week_count.groupby('article_id')[0].rank('first', ascending=False)
    df_week_count = df_week_count.loc[df_week_count['rank'] == 1, ['article_id', 'weekNum']]
    df_baseline = pd.merge(df_baseline, df_week_count, how='left', on='article_id')
    df_baseline['TestWeekNum'] = test_week
    df_baseline['Try1'] = (df_baseline['weekNum'] - df_baseline['TestWeekNum']).abs()
    df_baseline['Try2'] = (52 + df_baseline['weekNum'] - df_baseline['TestWeekNum']).abs()
    df_baseline['WeeksFromPeak'] = df_baseline[['Try1', 'Try2']].min(axis=1)
    del df_baseline['weekNum']
    del df_baseline['TestWeekNum']
    del df_baseline['Try1']
    del df_baseline['Try2']

    # ---- Step 9: 购物车大小 ----
    df_cart_size = df_avail.groupby(
        ['customer_id', 'article_id', 't_dat']
    ).size().reset_index().rename(columns={0: 'CartSize'})
    df_baseline = pd.merge(df_baseline, df_cart_size, how='left', on=['customer_id', 'article_id', 't_dat'])
    del df_cart_size

    # ---- Step 10: 最近购买价格 ----
    df_baseline = pd.merge(df_baseline, df_unique, how='left', on=['customer_id', 'article_id', 't_dat'])

    # ---- Step 11: 折扣特征 ----
    week_before_start = dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=7)
    week_before_end = dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=1)
    df_mean_price = df_avail.loc[df_avail['t_dat'] <= week_before_end].groupby('article_id').agg({'price': 'mean'})
    train_purchases = df_avail.loc[
        (df_avail['t_dat'] <= week_before_end) & (df_avail['t_dat'] >= week_before_start)
    ].groupby('article_id').agg({'price': 'mean'})
    train_purchases = pd.merge(train_purchases, df_mean_price, left_index=True, right_index=True)
    train_purchases['priceScaler'] = train_purchases['price_x'] / train_purchases['price_y']
    train_purchases = train_purchases[['priceScaler']].copy().reset_index()
    df_baseline = pd.merge(df_baseline, train_purchases, how='left', on='article_id').fillna(1)
    del df_mean_price
    del train_purchases

    # ---- Step 12: PCA 向量（FAST_MODE 跳过；pca_df 从外部预加载）----
    if not FAST_MODE:
        pca = pca_df
        if pca is None:
            pca_path = f'{PROCESSED_DIR}/PCA_Vectorizer.csv'
            if os.path.exists(pca_path):
                pca = pd.read_csv(pca_path)
                pca['article_id'] = pca['article_id'].astype(str).str.zfill(10)
        if pca is not None:
            df_baseline = pd.merge(
                df_baseline,
                pca[['article_id', 'PCA1', 'PCA2', 'PCA3', 'PCA4', 'PCA5']],
                on='article_id'
            )

    # ---- Step 13: 商品元数据相似度（FAST_MODE 跳过；article_dummies 从外部预加载）----
    if not FAST_MODE:
        df_dummies = article_dummies
        if df_dummies is None:
            df_dummies = pd.get_dummies(
                df_art[['product_group_name', 'perceived_colour_value_name', 'color', 'index_code', 'garment_group_name']]
            )
            df_dummies.index = df_art['article_id']
            df_dummies = df_dummies[[
                i for i in df_dummies.columns
                if 'Unknown' not in i and 'Undefined' not in i and 'undefined' not in i
            ]]
            df_dummies = df_dummies.loc[:, df_dummies.sum() > 500].reset_index()

        df_trans_dummy = pd.merge(
            df_avail[['customer_id', 'article_id']].drop_duplicates(),
            df_dummies, on='article_id'
        )

        df_groups = df_trans_dummy.groupby('customer_id').sum(numeric_only=True).reset_index()
        df_num_purchases = pd.DataFrame(
            df_trans_dummy.groupby('customer_id').size()
        ).rename(columns={0: 'num_purchases'}).reset_index()
        df_groups = pd.merge(df_groups, df_num_purchases, on='customer_id')
        del df_num_purchases

        for col in [i for i in df_groups.columns if i not in ['customer_id', 'num_purchases']]:
            df_groups[col] = df_groups[col] / df_groups['num_purchases']
        del df_groups['num_purchases']

        df_trans_full = pd.merge(df_trans_dummy, df_groups, on='customer_id', suffixes=('', '_cust'))
        df_trans_join = df_trans_full[['customer_id', 'article_id']].copy()
        del df_trans_dummy
        del df_groups

        for col_type in ['product_group_name', 'perceived_colour_value_name', 'color', 'index_code', 'garment_group_name']:
            df_trans_join[col_type + '_similarity'] = 0
            for col in [j for j in df_trans_full.columns
                        if j[:len(col_type)] == col_type and j[-5:] != '_cust']:
                df_trans_join[col_type + '_similarity'] += (
                    df_trans_full[col] * df_trans_full[col + '_cust']
                )
        df_trans_join['overall_metadata_similarity'] = df_trans_join.iloc[:, 2:].sum(axis=1)
        del df_trans_full
        df_baseline = pd.merge(df_baseline, df_trans_join, how='left', on=['customer_id', 'article_id']).fillna(0)
        del df_trans_join

    # ---- Step 14: 热度系数 ----
    df_pop = pd.DataFrame(get_general_pred(df_avail)).reset_index()
    df_pop.columns = ['article_id', 'popularity_quotient']
    df_baseline = pd.merge(df_baseline, df_pop, how='left', on='article_id').fillna(0)
    del df_pop

    # ---- Step 15: 周/月销量比 ----
    df_avail['year'] = df_avail['t_dat'].dt.year
    df_avail['week'] = df_avail['t_dat'].dt.isocalendar().week
    num_weeks = (dt.datetime.strptime(date1, '%Y-%m-%d') - dt.datetime(2018, 9, 23)).days / 7

    df_weekly = df_avail.groupby(['article_id', 'year', 'week']).size().reset_index().rename(columns={0: 'count'})
    del df_avail['week']
    del df_avail['year']

    df_avg = df_weekly.groupby('article_id').agg({'count': 'sum'}).reset_index()
    df_avg.columns = ['article_id', 'PurchaseRatePerWeek']
    df_avg['PurchaseRatePerWeek'] = df_avg['PurchaseRatePerWeek'] / num_weeks
    df_baseline = pd.merge(df_baseline, df_avg, how='left', on='article_id').fillna(0)
    del df_weekly
    del df_avg

    df_avail_last_week = df_avail.loc[
        df_avail['t_dat'] >= (dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=7))
    ].groupby('article_id').size().reset_index().rename(columns={0: 'PurchaseRateLastWeek'})
    df_baseline = pd.merge(df_baseline, df_avail_last_week, on='article_id', how='left').fillna(0)
    df_baseline['LastWeekPopularity'] = np.where(
        df_baseline['PurchaseRatePerWeek'] == 0, 0,
        df_baseline['PurchaseRateLastWeek'] / df_baseline['PurchaseRatePerWeek']
    )
    del df_avail_last_week

    df_avail_last_month = df_avail.loc[
        df_avail['t_dat'] >= (dt.datetime.strptime(date1, '%Y-%m-%d') - dt.timedelta(days=28))
    ].groupby('article_id').size().reset_index().rename(columns={0: 'PurchaseRateLastMonth'})
    df_avail_last_month['PurchaseRateLastMonth'] = df_avail_last_month['PurchaseRateLastMonth'] / 4
    df_baseline = pd.merge(df_baseline, df_avail_last_month, on='article_id', how='left').fillna(0)
    df_baseline['LastMonthPopularity'] = np.where(
        df_baseline['PurchaseRatePerWeek'] == 0, 0,
        df_baseline['PurchaseRateLastMonth'] / df_baseline['PurchaseRatePerWeek']
    )
    del df_avail_last_month

    return df_baseline


# ===================== 主流程 =====================


def main():
    """运行完整的复购数据集构建流程，生成所有周的数据"""
    print("Loading data ...")
    _, df_cust, df_trans = load_data()

    # 复购模型的周列表（来自 config）
    full_train_months = repurchase_weeks

    # 加载商品数据（用于 Step 12-13）
    df_art = pd.read_csv(f'{PROCESSED_DIR}/articles.csv')
    df_art['article_id'] = df_art['article_id'].astype(str).str.zfill(10)

    # 预加载静态数据（循环外只算一次，避免每周重复）
    pca_df = None
    article_dummies = None
    if not FAST_MODE:
        pca_path = f'{PROCESSED_DIR}/PCA_Vectorizer.csv'
        if os.path.exists(pca_path):
            pca_df = pd.read_csv(pca_path)
            pca_df['article_id'] = pca_df['article_id'].astype(str).str.zfill(10)
            print(f"  PCA preloaded: {len(pca_df)} articles")

        article_dummies = pd.get_dummies(
            df_art[['product_group_name', 'perceived_colour_value_name', 'color', 'index_code', 'garment_group_name']]
        )
        article_dummies.index = df_art['article_id']
        article_dummies = article_dummies[[
            i for i in article_dummies.columns
            if 'Unknown' not in i and 'Undefined' not in i and 'undefined' not in i
        ]]
        article_dummies = article_dummies.loc[:, article_dummies.sum() > 500].reset_index()
        print(f"  Article dummies preloaded: {len(article_dummies.columns)-1} features")
    else:
        print("  FAST_MODE=True: skipping PCA and metadata similarity features")

    start = dt.datetime.now()
    print(f"Start: {start}")

    output_dir = f'{PROCESSED_DIR}/Repeat'
    os.makedirs(output_dir, exist_ok=True)

    for dates in full_train_months:
        gt = dates[0] != '2020-09-23'
        date_range = (
            'FULL' if dates[0] == '2020-09-23'
            else dates[0][-5:-3] + dates[0][-2:] + '_' + dates[1][-5:-3] + dates[1][-2:]
        )
        print(f"{dates} ({date_range}) {dt.datetime.now() - start}")

        df_train_set = build_dataset(
            df_trans, df_cust, df_art, dates[0], dates[1],
            generate_test=gt,
            pca_df=pca_df,
            article_dummies=article_dummies
        )
        df_train_set.to_feather(f'{output_dir}/Repurchase_{date_range}.feather')

    print(f"\nDone! Files saved to {output_dir}")


if __name__ == '__main__':
    main()
