# Titanic 生存预测

Kaggle 入门赛 [Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic) 的个人完整实现。
项目包含**两条独立的技术路线**（PyTorch 神经网络 / sklearn 树模型集成），以及一套从"算法学习 → 原理验证 → 实战提交"的完整过程记录。

> 背景：作者入门深度学习时先学的 CNN，对表格数据的建模范式较陌生，因此本项目以 PyTorch MLP 入手，
> 再逐步过渡到 sklearn 随机森林与集成学习，两条路线使用同一数据集便于对照。

## 环境

- Python 3.12.14（conda 环境）
- 依赖库：`torch`、`sklearn`、`pandas`、`numpy`、`matplotlib`
- 数据：Kaggle 官方 `train.csv` / `test.csv`（已随仓库提供，置于项目根目录）

## 项目结构

### 路线一：PyTorch 浅层 MLP（三个文件串联执行）

| 文件 | 职责 |
|---|---|
| `data_read.py` | 读取数据、设置随机种子与 device |
| `features_draft.py` | 特征工程（Title 提取、FamilySize、Deck、Fare 对数、Age 分组填充）+ one-hot 编码，产出 `X_all / X_test / y` |
| `train_model.py` | 主训练脚本：划分+标准化 → `TensorDataset`/`DataLoader` → 定义 `TitanicMLP`（64→32→2，ReLU+Dropout）→ Adam 训练五件套 → 早停保存最优权重 → 测试集推理生成 `submission.csv` |

**运行方式**：直接运行 `train_model.py` 即可（它通过 `from features_draft import *`、
`features_draft` 再 `from data_read import ...` 自动串联整条流水线）。

MLP 细节要点：
- 标准化只在训练集上 `fit`，验证/测试只 `transform`（防泄露习惯）
- 早停（patience=20）+ 保存最佳 epoch 权重，应对小数据快速过拟合
- `model.train()` / `model.eval()` 区分 Dropout 开关，评估用 `torch.no_grad()`

### 路线二：sklearn 随机森林与集成学习

**入门验证（鸢尾花数据集）：**

| 文件 | 职责 |
|---|---|
| `Random_Forest.py` | RandomForestClassifier 基础分类 + 基尼不纯度特征重要性 |
| `perm_importance.py` | 置换重要性（permutation importance）完整验证脚本：单列打乱、**相关特征组集体打乱对照实验**、与不纯度重要性对比、误差棒可视化 |

鸢尾花上的核心结论：花瓣尺寸特征贡献约 85% 重要性；高度相关的 petal length/width
存在"单打被顶替低估、合打暴露真实贡献"现象——这是理解特征重要性方法局限性的关键一课。

**Titanic 实战：**

| 文件 | 职责 |
|---|---|
| `Titanic_NoPytorch.py` | 完整流水线：特征工程 → 折内目标编码 → 5 种模型多 seeds CV → 生成提交 |

`Titanic_NoPytorch.py` 的技术亮点：
- **特征工程**：Title、FamilySize/IsAlone、Deck（Cabin 首字母）、FareLog、FarePP（人均票价）、IsMother、IsChild
- **同票团体特征 GroupRate（目标编码）**：按 Ticket 分组统计组内生还率，
  并做了两层防泄露设计：
  1. **Leave-one-out**——训练样本的特征值剔除自身标签；
  2. **折内重算**——CV 每一轮只允许本折训练部分的标签参与统计，验证折标签全程保密（`fold_group_rate`）
- **5 种模型对照**：RandomForest / ExtraTrees / GradientBoosting / 软投票 Voting / Stacking（逻辑回归元学习器）
- **多 seeds CV**：3 个随机种子各跑一轮 5 折，报告跨 seed 均值与极差，避免"运气第一"的模型选择
- 其余：OOB 袋外评分、特征重要性 Top15 可视化

**运行方式**：直接运行 `Titanic_NoPytorch.py`。
注意脚本开头数据路径当前指向本地绝对路径，在自己机器上运行前建议改为相对路径 `find_file("train.csv")`。

## 结果

| 路线 | 数据集 | 指标 |
|---|---|---|
| `Random_Forest.py` | iris | 测试集准确率 1.00（教学基准，验证流程正确性） |
| `Titanic_NoPytorch.py` | Titanic | Kaggle Public LB **0.77751**（注入团体特征前为 0.76555） |

## 总结（一些调参心得）

- 树模型不需要特征标准化；神经网络需要（MLP 流水线中 `StandardScaler` 即为证据）
- 调分类阈值不能替代信息增量：判错的样本概率本身在 0.5 附近"蒙"，挪阈值无收益
- 不纯度重要性对高基数特征有偏、相关特征会互相分摊功劳；置换重要性面向泛化、模型无关，两者矛盾时以后者为准
- `plt.show()` 在脚本模式下阻塞执行：先写提交文件，再画图
- 891 行的小数据上，单次 5 折 CV 均值波动约 ±0.02，模型间差距小于此值时应视为打平

仅用于学习用途。 代码注释写的很详细了，题源来自kaggle入门赛的Titanic生存预测，与Pytorch不同的点主要是对表格数据进行特征提取，转化成特征标签以及类别标签，使用随机森林算法代替resnet模型进行训练，其中有很多共通之处，找到相同点进行对照能更好的理解代码。 新人小白第一次在GitHub上进行项目开源部署，如果对你有帮助的话还请多多支持，点一个免费的star。
