"""
关联分析独立脚本

基于最近 2 周有销售的商品，计算商品间共购关系
生成 association_v2.csv，供 ranker.py 的候选生成使用

用法：
    python build_association.py

耗时：约 1 小时（15000 商品 × 倒排索引）
建议：离线单独执行，无需每次重跑
"""

import os

import pandas as pd
from tqdm import tqdm

from config import PROCESSED_DIR

# ===================== 关联分析核心 =====================


def run_association_analysis(df_trans, top_n=15000, assoc_per_art=12):
    """
    关联分析：对每个热销商品，找出买了它的用户还常购买的其他商品

    参数：
        df_trans: transactions DataFrame（需含 customer_id, article_id, t_dat）
        top_n: 只分析最近 2 周销量 top N 的商品
        assoc_per_art: 每个商品保留的关联商品数
    """
    # 限定最近 2 周有销售的商品
    sold_last_week = df_trans.loc[df_trans['t_dat'] >= '2020-09-07', 'article_id'].unique()
    df_trans_train2 = df_trans.loc[df_trans['article_id'].isin(sold_last_week)]

    top_articles = df_trans_train2['article_id'].value_counts()[:top_n]

    # ---- 预建倒排索引：article_id -> customer 集合 ----
    article_customers = (
        df_trans_train2.groupby('article_id')['customer_id']
        .apply(set)
        .to_dict()
    )

    # ---- 预建 customer -> [article_ids]（保留交易次数，与原 notebook 一致）----
    customer_articles = (
        df_trans_train2.groupby('customer_id')['article_id']
        .apply(list)
        .to_dict()
    )

    art_dict = {}
    top_ids = top_articles.index.tolist()

    for art_id in tqdm(top_ids, desc='Association analysis'):
        buyers = article_customers.get(art_id, set())
        if not buyers:
            art_dict[art_id] = []
            continue

        # 统计 co-purchase 频次（每个客户的每次购买都计入，与原 notebook 一致）
        counter = {}
        for cust in buyers:
            for art in customer_articles.get(cust, []):
                if art != art_id:
                    counter[art] = counter.get(art, 0) + 1

        # 取 top assoc_per_art
        top_co = sorted(counter.items(), key=lambda x: -x[1])[:assoc_per_art]
        art_dict[art_id] = [art for art, _ in top_co]

    # 转为 DataFrame
    df_artdict = pd.DataFrame(
        list(art_dict.items()),
        columns=['article_id', 'associated']
    )
    # associated 列是 list，转成宽表（每个关联位置一列）
    assoc_df = pd.DataFrame(df_artdict['associated'].tolist())
    assoc_df.columns = [f'assoc_{i+1}' for i in assoc_df.columns]
    df_artdict = pd.concat([df_artdict[['article_id']], assoc_df], axis=1)

    return df_artdict


# ===================== 主流程 =====================


def main():
    print("=" * 50)
    print("Association Analysis (standalone)")
    print("=" * 50)

    # 读取 transactions（parquet 优先）
    parquet_path = f'{PROCESSED_DIR}/transactions.parquet'
    csv_path = f'{PROCESSED_DIR}/transactions.csv'

    if os.path.exists(parquet_path):
        print(f"\nLoading transactions from parquet ...")
        df_trans = pd.read_parquet(parquet_path)
    else:
        print(f"\nLoading transactions from csv ...")
        df_trans = pd.read_csv(csv_path)
        df_trans['article_id'] = df_trans['article_id'].astype(str).str.zfill(10)

    print(f"  transactions: {len(df_trans):,}")

    print("\nRunning association analysis (top 15000 articles) ...")
    print("  WARNING: This takes ~1 hour.")

    df_artdict = run_association_analysis(df_trans, top_n=15000, assoc_per_art=12)

    # 规范化 article_id 为 10 位字符串（避免 CSV 读取时 float 推断）
    for col in df_artdict.columns:
        df_artdict[col] = df_artdict[col].apply(
            lambda v: str(v).replace('.0', '').zfill(10) if pd.notna(v) else v
        )

    # 保存为 parquet（类型安全，优先使用）
    parquet_path = f'{PROCESSED_DIR}/association_v2.parquet'
    df_artdict.to_parquet(parquet_path, index=False)
    print(f"\n  Saved: {parquet_path} ({len(df_artdict):,} articles)")

    # 同时保留 CSV 兼容性
    csv_path = f'{PROCESSED_DIR}/association_v2.csv'
    df_artdict.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path} ({len(df_artdict):,} articles)")

    print("\n" + "=" * 50)
    print("Done!")


if __name__ == '__main__':
    main()