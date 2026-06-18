"""
数据预处理模块

从原始 H&M CSV 生成：
- 更新后的商品表（性别分类、年龄分类等）
- TF-IDF PCA 向量
- 采样数据集（有效客户 5% / 10%）
- 商品关联分析结果
"""

import datetime as dt
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as PCA_impl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import text
from tqdm import tqdm

from config import DATA_DIR, PROCESSED_DIR

# 兼容性别别名
DATASETS_DIR = PROCESSED_DIR

# 辅助函数


def fix_article_ids(df_art, df_trans):
    """统一 article_id 为 10 位字符串（前补 0）"""
    df_art['article_id'] = df_art['article_id'].astype(str).str.zfill(10)
    df_art['detail_desc'] = df_art['detail_desc'].astype(str)
    df_trans['article_id'] = df_trans['article_id'].astype(str).str.zfill(10)
    return df_art, df_trans


def build_age_brackets(df_cust):
    """客户年龄分组"""
    df_cust['Age_Bracket'] = pd.cut(
        df_cust['age'], [1, 19, 29, 39, 49, 59, 150],
        labels=[1, 2, 3, 4, 5, 6]
    ).fillna(2)
    return df_cust


def remap_color(df_art):
    """将细分颜色归类到 Blue / Green / Brown / Grey 四大类"""
    color_map = {
        'Blue': ['Blue', 'Turquoise', 'Bluish Green'],
        'Green': ['Green', 'Yellowish Green', 'Khaki green'],
        'Brown': ['Brown', 'Beige', 'Mole'],
        'Grey': ['Grey', 'Metal'],
    }
    conditions = [
        df_art['perceived_colour_master_name'].isin(color_map['Blue']),
        df_art['perceived_colour_master_name'].isin(color_map['Green']),
        df_art['perceived_colour_master_name'].isin(color_map['Brown']),
        df_art['perceived_colour_master_name'].isin(color_map['Grey']),
    ]
    choices = ['Blue', 'Green', 'Brown', 'Grey']
    df_art['color'] = np.select(conditions, choices, default=df_art['perceived_colour_master_name'])
    return df_art


def build_article_age_category(df_art):
    """根据 index_group_name 划分类别年龄"""
    df_art['Age_Category'] = np.where(
        df_art['index_group_name'] == 'Baby/Children', 'Kids',
        np.where(df_art['index_group_name'] == 'Divided', 'YA', 'Adult')
    )
    return df_art


def build_article_gender_category(df_art):
    """
    逐层推断商品性别：F（女）/ M（男）/ U（未知）
    优先级：index_name > garment_group > product_type > department > section > detail_desc > 颜色
    """
    femaleproducts = [
        'Dress', 'Leggings/Tights', 'Bag', 'Skirt', 'Bra', 'Hair/alice band', 'Blouse',
        'Earring', 'Bikini top', 'Hair string', 'Necklace', 'Bodysuit', 'Ballerinas',
        'Pumps', 'Underwear Tights', 'Bracelet', 'Ring', 'Wedge'
    ]
    fDepts = ['Ladies', 'Girls']
    mDepts = ['Men', 'Boys']

    female_depts = [i for i in df_art['department_name'].unique() if any(x in i for x in fDepts)]
    male_depts = [i for i in df_art['department_name'].unique() if any(x in i for x in mDepts)]
    female_sect = [i for i in df_art['section_name'].unique() if any(x in i for x in fDepts)]
    male_sect = [i for i in df_art['section_name'].unique() if any(x in i for x in mDepts)]

    female_desc = [
        i for i in df_art['detail_desc'].unique()
        if any(' ' + x.lower() + ' ' in i for x in fDepts) or
           any(' ' + x.lower() + ' ' in i for x in femaleproducts)
    ]

    # 层级 1：index_name
    df_art['Gender_Category'] = np.where(
        df_art['index_name'].isin(['Ladieswear', 'Ladies Accessories', 'Lingeries/Tights']), 'F',
        np.where(df_art['index_name'].isin(['Menswear']), 'M', 'U')
    )

    # 层级 2：garment_group
    df_art['Gender_Category'] = np.where(
        df_art['Gender_Category'] != 'U', df_art['Gender_Category'],
        np.where(df_art['garment_group_name'].isin(['Dresses Ladies', 'Blouses', 'Skirts']), 'F', 'U')
    )

    # 层级 3：product_type
    df_art['Gender_Category'] = np.where(
        df_art['Gender_Category'] != 'U', df_art['Gender_Category'],
        np.where(df_art['product_type_name'].isin(femaleproducts), 'F', 'U')
    )

    # 层级 4：department
    df_art['Gender_Category'] = np.where(
        df_art['Gender_Category'] != 'U', df_art['Gender_Category'],
        np.where(df_art['department_name'].isin(male_depts), 'M',
                 np.where(df_art['department_name'].isin(female_depts), 'F', 'U'))
    )

    # 层级 5：section
    df_art['Gender_Category'] = np.where(
        df_art['Gender_Category'] != 'U', df_art['Gender_Category'],
        np.where(df_art['section_name'].isin(male_sect), 'M',
                 np.where(df_art['section_name'].isin(female_sect), 'F', 'U'))
    )

    # 层级 6：detail_desc
    df_art['Gender_Category'] = np.where(
        df_art['Gender_Category'] != 'U', df_art['Gender_Category'],
        np.where(df_art['detail_desc'].isin(female_desc), 'F', 'U')
    )

    # 层级 7：颜色（Baby/Children 专用）
    df_art['Gender_Category'] = np.where(
        df_art['Gender_Category'] != 'U', df_art['Gender_Category'],
        np.where(
            df_art['index_group_name'] != 'Baby/Children', 'U',
            np.where(df_art['color'] == 'Blue', 'M',
                     np.where(df_art['color'] == 'Pink', 'F', 'U'))
        )
    )
    return df_art


def compute_pca_vectors(df_art):
    """
    对商品 detail_desc 做 TF-IDF + PCA 降维，输出 10 维向量
    与原始 notebook 一致：使用 sklearn.decomposition.PCA
    """
    corpus = df_art['detail_desc']

    # TF-IDF（第一遍：获取特征名，识别含数字的词）
    vectorizer = TfidfVectorizer(stop_words='english')
    vectors = vectorizer.fit_transform(corpus)
    feature_names = vectorizer.get_feature_names_out()

    # 过滤含数字的特征名，重新 fit
    bad_words = [f for f in feature_names if any(c.isdigit() for c in f)]
    all_stop_words = list(text.ENGLISH_STOP_WORDS) + bad_words
    vectorizer = TfidfVectorizer(stop_words=all_stop_words)
    vectors = vectorizer.fit_transform(corpus)
    feature_names = vectorizer.get_feature_names_out()

    # 稀疏矩阵直接按列求和，过滤出现 >500 次的词
    col_sums = np.asarray(vectors.sum(axis=0)).flatten()
    valid_mask = col_sums > 500
    valid_indices = np.where(valid_mask)[0]
    vectors_filtered = vectors[:, valid_indices]  # 保持稀疏，不转 dense

    # PCA 降维到 10（需要转 dense，与原始 notebook 一致）
    n_components = 10
    pca = PCA_impl(n_components=n_components, random_state=0)
    df_pca = pd.DataFrame(
        pca.fit_transform(vectors_filtered.toarray()),
        columns=[f'PCA{i}' for i in range(1, n_components + 1)],
        index=df_art['article_id']
    ).reset_index()

    return df_pca


def build_sample_datasets(df_art, df_cust, df_trans, percentage=10):
    """
    构建采样数据集：
    - 筛选"最近一年有购买且购买数 >=5"的有效客户
    - 按 percentage 采样后，写回 CSV
    """
    # 筛选有效客户
    df_num_purchases = df_trans.groupby('customer_id').agg(
        {'t_dat': ['nunique', 'max'], 'article_id': 'count'}
    ).reset_index()
    df_num_purchases.columns = ['customer_id', 'NumShoppingDays', 'LastShoppingDay', 'NumPurchases']

    valid_customers = df_num_purchases.loc[
        (df_num_purchases['LastShoppingDay'] >= '2019-09-22') &
        (df_num_purchases['NumPurchases'] >= 5),
        ['customer_id']
    ]

    # 采样
    df_cust_sample = valid_customers.sample(
        int(len(df_cust) * (percentage / 100)), replace=False
    )
    df_trans_sample = df_trans.loc[df_trans['customer_id'].isin(df_cust_sample['customer_id'])]
    df_cust_final = df_cust.loc[df_cust['customer_id'].isin(df_cust_sample['customer_id'])]
    df_art_sample = df_art.loc[df_art['article_id'].isin(df_trans_sample['article_id'])]

    return df_art_sample, df_cust_final, df_trans_sample


def run_association_analysis(df_trans, top_n=15000, assoc_per_art=12):
    """
    关联分析：对每个热销商品，找出买了它的用户还常购买的其他商品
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

    # ---- 预建 customer -> [article_ids]，保留重复交易次数，与原 notebook 一致 ----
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

        # 统计 co-purchase 频次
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


def build_general_predictions(df_trans, df_cust, top_n=12):
    """
    为每个年龄组构建通用推荐列表（用于冷启动客户兜底）

    对每个 Age_Bracket，取最近一周热销的 top-N 商品作为通用推荐。
    与原始 notebook 逻辑一致：按年龄组分组后取热门商品。

    参数：
        df_trans: 交易数据
        df_cust: 客户数据（含 Age_Bracket）
        top_n: 每个年龄组保留的商品数（默认 12）

    返回：
        DataFrame，含 Age_Bracket, prediction（article_id 列表）
    """
    # 最近一周有销售的商品（与原 notebook 一致，使用 2020-09-08 之后）
    recent = df_trans[df_trans['t_dat'] >= '2020-09-08'].copy()
    recent = recent.merge(
        df_cust[['customer_id', 'Age_Bracket']],
        on='customer_id',
        how='left'
    )
    recent['Age_Bracket'] = recent['Age_Bracket'].cat.add_categories([0]).fillna(2)

    # 全局热门（所有年龄组共享，作为补充）
    global_top = (
        recent['article_id']
        .value_counts()
        .head(top_n)
        .index.tolist()
    )

    rows = []
    for age_br in sorted(recent['Age_Bracket'].unique()):
        age_df = recent[recent['Age_Bracket'] == age_br]
        top = age_df['article_id'].value_counts().head(top_n).index.tolist()
        # 不足 top_n 时用全局热门补充
        top = top + [a for a in global_top if a not in top]
        rows.append({
            'Age_Bracket': int(age_br) if age_br != 0 else 2,
            'prediction': top[:top_n],
        })

    df_result = pd.DataFrame(rows)
    print(f"  Built general predictions for {len(df_result)} age brackets")
    return df_result


# ===================== 主流程 =====================


def main():
    print("H&M Data Preprocessing")

    # 确保输出目录存在
    os.makedirs(DATASETS_DIR, exist_ok=True)

    # ---- 1. 加载数据 ----
    sample = ''
    print("\n[1/7] Loading data ...")
    df_art = pd.read_csv(f'{DATA_DIR}/articles.csv')
    df_cust = pd.read_csv(f'{DATA_DIR}/customers.csv')
    df_trans = pd.read_csv(f'{DATA_DIR}/transactions_train.csv')
    print(f"  articles: {len(df_art):,}, customers: {len(df_cust):,}, transactions: {len(df_trans):,}")

    # ---- 2. 修复格式 ----
    print("\n[2/7] Fixing article_id & datetime format ...")
    df_art, df_trans = fix_article_ids(df_art, df_trans)
    df_trans['t_dat'] = pd.to_datetime(df_trans['t_dat'])
    df_cust = build_age_brackets(df_cust)
    df_art = remap_color(df_art)

    # ---- 3. 商品年龄/性别分类 ----
    print("\n[3/7] Building article age & gender categories ...")
    df_art = build_article_age_category(df_art)
    df_art = build_article_gender_category(df_art)

    # 保存更新后的商品表（parquet + csv）
    df_art.to_parquet(f'{DATASETS_DIR}/articles.parquet', index=False)
    df_art.to_csv(f'{DATASETS_DIR}/articles.csv', index=False)
    print(f"  Saved: articles.parquet, articles.csv")

    # ---- 4. TF-IDF PCA ----
    print("\n[4/7] Computing TF-IDF PCA vectors ...")
    df_pca = compute_pca_vectors(df_art)
    os.makedirs(DATASETS_DIR, exist_ok=True)
    df_pca.to_csv(f'{DATASETS_DIR}/PCA_Vectorizer.csv', index=False)
    print(f"  Saved: {DATASETS_DIR}/PCA_Vectorizer.csv ({len(df_pca):,} articles)")

    # ---- 5. 保存全量数据 + 采样数据集 ----
    print("\n[5/7] Saving full + sample datasets ...")
    # 全量：parquet（主格式，速度快）
    df_cust.to_parquet(f'{DATASETS_DIR}/customers.parquet', index=False)
    df_trans.to_parquet(f'{DATASETS_DIR}/transactions.parquet', index=False)
    print(f"  Saved full: customers.parquet, transactions.parquet")
    # 保留 CSV 兼容性（部分旧模块仍用 CSV）
    df_cust.to_csv(f'{DATASETS_DIR}/customers.csv', index=False)
    df_trans.to_csv(f'{DATASETS_DIR}/transactions.csv', index=False)
    print(f"  Saved full (csv): customers.csv, transactions.csv")

    # 采样
    for pct in [5, 10]:
        df_art_s, df_cust_s, df_trans_s = build_sample_datasets(
            df_art, df_cust, df_trans, percentage=pct
        )
        df_art_s.to_parquet(f'{DATASETS_DIR}/articles_{pct}.parquet', index=False)
        df_trans_s.to_parquet(f'{DATASETS_DIR}/transactions_train_{pct}.parquet', index=False)
        df_cust_s.to_parquet(f'{DATASETS_DIR}/customers_{pct}.parquet', index=False)
        df_art_s.to_csv(f'{DATASETS_DIR}/articles_{pct}.csv', index=False)
        df_trans_s.to_csv(f'{DATASETS_DIR}/transactions_train_{pct}.csv', index=False)
        df_cust_s.to_csv(f'{DATASETS_DIR}/customers_{pct}.csv', index=False)
        print(f"  Saved {pct}% sample (parquet+csv): articles_{pct}, customers_{pct}, transactions_train_{pct}")

    # ---- 6. 通用推荐（按年龄组）----
    print("\n[6/7] Building general predictions by age bracket ...")
    gen_pred = build_general_predictions(df_trans, df_cust, top_n=12)
    gen_pred.to_feather(f'{PROCESSED_DIR}/gen_pred_dict.feather')
    print(f"  Saved: {PROCESSED_DIR}/gen_pred_dict.feather")

    # ---- 7. 关联分析（已移至独立脚本 build_association.py）----
    # 如需运行：python build_association.py
    # 耗时约 1 小时，建议离线单独执行
    print("\n[7/7] Association analysis skipped (run separately: python build_association.py)")

    print("\n" + "=" * 50)
    print("Done!")


if __name__ == '__main__':
    main()
