# 大作业

大数据分析推荐系统大作业第十四组，组员周子祺、吴瑜康

## 运行流程

推荐按以下顺序执行：

1. 数据预处理
   
2. 关联分析
   
3. 复购数据集构建
   
4. 复购模型训练
   
5. 排序候选与特征构建
   
6. 排序模型训练与最终输出

直接运行全流程：

```powershell
python run.py
```

运行单个步骤：

```powershell
python run.py 4
```

运行一段步骤：

```powershell
python run.py 3 6
```

## Baseline 与消融实验

运行 baseline：

```powershell
python baseline_ranker.py
```

运行单特征消融：

```powershell
python feature_ablation.py --feature DaysSinceCustLastPurchasedArt --baseline-map 0.02312
```

也可以直接运行单独脚本，例如：

```powershell
python ablate_last_week_popularity.py
```
## 说明

- 本项目采用两阶段推荐架构：先召回候选，再进行排序。
- `MAP@12` 是主要评估指标。
- 对算力配置有一定要求

