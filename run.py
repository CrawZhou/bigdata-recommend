"""
H&M 推荐系统全流程脚本

执行顺序：
    1. data.py          - 数据预处理（商品/客户/交易格式化、PCA、通用推荐）
    2. build_association.py - 关联分析（耗时约 1 小时，可单独离线跑）
    3. datasets.py      - 复购数据集构建
    4. repurchase_model.py - 复购模型训练
    5. ranker.py        - Ranker 候选与特征构建
    6. ranker_model.py  - Ranker 模型训练 + 最终提交

用法：
    python run.py [step]

示例：
    python run.py          # 运行全部步骤
    python run.py 3        # 从第 3 步开始运行（跳过已完成的步骤）
    python run.py 1 5      # 只运行第 1-5 步
"""

import os
import sys
import subprocess
import datetime as dt

# ===================== 配置 =====================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STEP_NAMES = {
    1: "Data Preprocessing",
    2: "Association Analysis",
    3: "Repurchase Dataset",
    4: "Repurchase Model",
    5: "Ranker Candidates & Features",
    6: "Ranker Model + Submission",
}

# 各步骤对应的脚本和说明
STEPS = [
    {
        "name": "Data Preprocessing",
        "script": "data.py",
        "info": "articles.parquet, customers.parquet, transactions.parquet, PCA_Vectorizer.csv, gen_pred_dict.feather",
    },
    {
        "name": "Association Analysis",
        "script": "build_association.py",
        "info": "association_v2.parquet (耗时约 1 小时，建议离线单独跑)",
        "warning": True,
    },
    {
        "name": "Repurchase Dataset",
        "script": "datasets.py",
        "info": "Repeat/Repurchase_*.feather (20 周)",
    },
    {
        "name": "Repurchase Model",
        "script": "repurchase_model.py",
        "info": "Outputs/RepeatFULL_*.feather",
    },
    {
        "name": "Ranker Candidates & Features",
        "script": "ranker.py",
        "info": "Full_Test/Repurchase_*_yes.feather (16 周)",
    },
    {
        "name": "Ranker Model + Submission",
        "script": "ranker_model.py",
        "info": "submission_ranker.csv",
    },
]

# ===================== 工具函数 =====================


def print_step(step_num, info=""):
    """打印步骤分隔"""
    bar = "=" * 60
    print(f"\n{bar}")
    print(f"  Step {step_num}: {STEP_NAMES[step_num]}")
    if info:
        print(f"  {info}")
    print(bar)


def run_step(step_num, dry_run=False):
    """执行单个步骤"""
    step = STEPS[step_num - 1]
    script = step["script"]

    print_step(step_num, f"Running: python {script}")
    if step.get("warning"):
        print(f"  ⚠️  WARNING: {step['info']}")

    if dry_run:
        print("  [DRY RUN] Skipping actual execution")
        return True

    start = dt.datetime.now()
    result = subprocess.run(
        [sys.executable, script],
        cwd=BASE_DIR,
    )
    elapsed = dt.datetime.now() - start

    if result.returncode == 0:
        print(f"\n  ✓ Step {step_num} completed in {elapsed}")
        return True
    else:
        print(f"\n  ✗ Step {step_num} FAILED after {elapsed}")
        print(f"    Exit code: {result.returncode}")
        return False


def main():
    # ---- 解析命令行参数 ----
    args = sys.argv[1:]

    # 确定要运行的步骤范围
    if len(args) == 0:
        step_start = 1
        step_end = len(STEPS)
    elif len(args) == 1:
        step_start = int(args[0])
        step_end = step_start
    elif len(args) == 2:
        step_start = int(args[0])
        step_end = int(args[1])
    else:
        print(f"Usage: python {sys.argv[0]} [start_step [end_step]]")
        print(f"  Run all: python {sys.argv[0]}")
        print(f"  Run step N: python {sys.argv[0]} N")
        print(f"  Run steps N-M: python {sys.argv[0]} N M")
        sys.exit(1)

    # 合法性检查
    if not (1 <= step_start <= step_end <= len(STEPS)):
        print(f"Step must be between 1 and {len(STEPS)}")
        sys.exit(1)

    # ---- 打印执行计划 ----
    print("\n" + "=" * 60)
    print("  H&M 推荐系统全流程")
    print("=" * 60)
    print(f"  Base directory: {BASE_DIR}")
    print(f"  Steps: {step_start} → {step_end}")
    print(f"  Total time (without step 2): ~30-60 min")
    print(f"  Step 2 (Association) alone: ~60 min")
    print("=" * 60)

    if step_start <= 2 <= step_end:
        print("\n  ⚠️  Step 2 (Association Analysis) takes ~1 hour.")
        print("     Consider running it separately in background:")
        print("     screen -S assoc; python build_association.py; exit")
        print()

    # ---- 确认执行 ----
    if step_start == 1 and step_end == len(STEPS):
        # 全流程执行时先确认
        confirm = input("  Continue? [y/N]: ").strip().lower()
        if confirm not in ('y', 'yes'):
            print("Aborted.")
            sys.exit(0)

    # ---- 依次执行步骤 ----
    failed = False
    for step_num in range(step_start, step_end + 1):
        ok = run_step(step_num)
        if not ok:
            print(f"\n  ✗ Pipeline stopped at step {step_num}")
            print(f"  Fix the error and re-run: python {sys.argv[0]} {step_num}")
            failed = True
            break

    # ---- 完成 ----
    if not failed:
        print("\n" + "=" * 60)
        print("  ✓ Pipeline completed successfully!")
        print("=" * 60)
        if step_end == len(STEPS):
            print("\n  Final output: submissions/submission_ranker.csv")
        else:
            print(f"\n  Completed steps {step_start}-{step_end}.")
            if step_end < len(STEPS):
                print(f"  To continue: python {sys.argv[0]} {step_end + 1}")
    else:
        sys.exit(1)


if __name__ == '__main__':
    main()